"""Real FFmpeg input checks and mocked SIWC HTTP protocol checks.

No account token, paid request, or claim of real-model editing accuracy is used.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import subprocess

import httpx
import pytest
from PIL import Image
from pydantic import BaseModel, ConfigDict, ValidationError

from openreel.studio import analysis, chatgpt_backend, frames
from openreel.studio.chatgpt_backend import ChatGPTBackend, plan_frame_batches
from openreel.studio.frames import FrameSample, FrameSequence, extract_frames
from openreel.studio.models import Candidate, MediaInfo, StudioSettings

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
requires_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="FFmpeg required")
TOKEN = "dummy-unit-test-bearer-do-not-log"


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str


def event(value: dict) -> bytes:
    return ("data: " + json.dumps(value, ensure_ascii=False) + "\n\n").encode("utf-8")


def completed(value: dict) -> bytes:
    return event(
        {
            "type": "response.completed",
            "response": {
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {"type": "output_text", "text": json.dumps(value, ensure_ascii=False)},
                        ],
                    }
                ],
            },
        }
    )


def sse_response(content: bytes) -> httpx.Response:
    return httpx.Response(200, content=content, headers={"Content-Type": "text/event-stream"})


@pytest.fixture
async def make_backend(tmp_path):
    clients = []

    def create(handler, *, token_callback=None, model="account-visible-model"):
        async def token():
            return TOKEN

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        clients.append(client)
        return ChatGPTBackend(
            model=model,
            get_access_token=token_callback or token,
            work_dir=tmp_path / "analysis",
            client=client,
        )

    yield create
    for client in clients:
        await client.aclose()


def ffmpeg(*args: str) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-y", "-threads", "2", "-filter_threads", "2", *args],
        check=True,
        capture_output=True,
        timeout=30,
    )


@pytest.fixture(scope="module")
def visual_sources(tmp_path_factory):
    if not HAS_FFMPEG:
        pytest.skip("FFmpeg required")
    directory = tmp_path_factory.mktemp("日本語 (画像の試験)")
    silent = directory / "動きの時間だけ.mp4"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=c=red:s=160x90:r=10:d=2.3,drawbox=x=0:y=0:w=iw:h=ih:color=blue:t=fill:enable='gte(t,1)'",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(silent),
    )
    sound = directory / "同じ映像に音声あり.mp4"
    ffmpeg(
        "-i",
        str(silent),
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=2.3",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-shortest",
        str(sound),
    )
    rotated = directory / "回転した縦動画.mp4"
    ffmpeg("-display_rotation", "90", "-i", str(silent), "-c", "copy", str(rotated))
    return {"silent": silent, "sound": sound, "rotated": rotated}


@requires_ffmpeg
async def test_real_samples_keep_times_tail_and_silent_japanese_path(visual_sources, tmp_path):
    source = visual_sources["silent"]
    fingerprint = hashlib.sha256(source.read_bytes()).hexdigest()
    sequence = await extract_frames(source, tmp_path / "画像 (全区間)", 2, lambda: False)
    assert [frame.time for frame in sequence.samples] == [0, 0.5, 1, 1.5, 2]
    assert sequence.samples[-1].time < sequence.duration
    assert sequence.duration == pytest.approx(2.3)
    assert not sequence.source_has_audio and not sequence.metadata()["audio_sent"]
    assert (sequence.width, sequence.height) == (160, 90)
    colors = [Image.open(frame.path).convert("RGB").getpixel((80, 45)) for frame in sequence.samples]
    assert all(pixel[0] > 200 and pixel[2] < 50 for pixel in colors[:2])
    assert all(pixel[2] > 200 and pixel[0] < 50 for pixel in colors[2:])
    assert hashlib.sha256(source.read_bytes()).hexdigest() == fingerprint


@requires_ffmpeg
async def test_real_samples_honor_rotation_and_source_frame_rate(visual_sources, tmp_path):
    sequence = await extract_frames(visual_sources["rotated"], tmp_path / "回転", 24, lambda: False)
    assert sequence.requested_fps == 24 and sequence.effective_fps == 10
    assert len(sequence.samples) == 23
    assert (sequence.width, sequence.height) == (90, 160)
    assert Image.open(sequence.samples[0].path).size == (90, 160)
    assert sequence.samples[-1].time == pytest.approx(2.2)


@requires_ffmpeg
async def test_real_source_audio_is_explicitly_not_sent(visual_sources, tmp_path):
    sequence = await extract_frames(visual_sources["sound"], tmp_path / "音なし画像", 1, lambda: False)
    assert sequence.source_has_audio and not sequence.metadata()["audio_sent"]
    assert len(sequence.samples) == 3
    assert all(frame.path.suffix == ".jpg" for frame in sequence.samples)


@requires_ffmpeg
async def test_frame_limit_fails_before_extracting_without_dropping_frames(visual_sources, tmp_path):
    directory = tmp_path / "上限"
    with pytest.raises(frames.FrameError, match="23枚"):
        await extract_frames(visual_sources["silent"], directory, 10, lambda: False, max_frames=20)
    assert not directory.exists()


@requires_ffmpeg
async def test_real_extraction_cancellation_stops_ffmpeg(visual_sources, tmp_path, monkeypatch):
    original_spawn = asyncio.create_subprocess_exec
    started = asyncio.get_running_loop().create_future()

    async def capture(*args, **kwargs):
        process = await original_spawn(*args, **kwargs)
        if "-q:v" in args and not started.done():
            started.set_result(process)
        return process

    original_ffmpeg = frames._ffmpeg
    monkeypatch.setattr(frames, "_ffmpeg", lambda: original_ffmpeg() + ["-re"])
    monkeypatch.setattr(asyncio, "create_subprocess_exec", capture)
    flag = False
    task = asyncio.create_task(extract_frames(visual_sources["silent"], tmp_path / "cancel", 8, lambda: flag))
    process = await asyncio.wait_for(started, 5)
    flag = True
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 5)
    assert process.returncode is not None


async def test_public_siwc_request_uses_only_supported_fields_and_strict_schema(make_backend):
    requests = []

    def handler(request):
        requests.append(request)
        return sse_response(completed({"text": "準備と結果"}))

    backend = make_backend(handler)
    reserved = []
    answer = await backend.generate(Answer, "日本語の指示", None, 1, lambda: reserved.append(1), lambda: False)
    assert answer.text == "準備と結果" and reserved == [1]
    request = requests[0]
    assert str(request.url) == "https://api.openai.com/v1/responses"
    assert request.headers["authorization"] == "Bearer " + TOKEN
    body = json.loads(request.content)
    assert set(body) == {"model", "instructions", "input", "store", "stream", "text"}
    assert body["store"] is False and body["stream"] is True
    assert body["input"][0]["role"] == "user"
    assert body["text"]["format"]["strict"] is True
    assert body["text"]["format"]["schema"]["additionalProperties"] is False
    assert "音声と動画ファイルは受け取っていません" in body["instructions"]
    assert TOKEN not in request.content.decode()


@requires_ffmpeg
async def test_real_frames_become_timestamped_image_parts_and_temp_files_are_removed(
    make_backend,
    visual_sources,
):
    captured = []

    def handler(request):
        captured.append(json.loads(request.content))
        return sse_response(completed({"text": "色が変わった"}))

    backend = make_backend(handler)
    result = await backend.generate(Answer, "確認", visual_sources["sound"], 2, lambda: None, lambda: False)
    assert result.text == "色が変わった"
    content = captured[0]["input"][0]["content"]
    image_parts = [part for part in content if part["type"] == "input_image"]
    labels = [part["text"] for part in content if part["type"] == "input_text"][1:]
    assert len(image_parts) == 5
    assert all(part["image_url"].startswith("data:image/jpeg;base64,") for part in image_parts)
    assert all(part["detail"] == "high" for part in image_parts)
    assert "0.000000 秒" in labels[0] and "2.000000 秒" in labels[-1]
    assert backend.last_input_metadata["frame_count"] == 5
    assert backend.last_input_metadata["audio_sent"] is False
    assert not list(backend.work_dir.glob("frames-*"))


@pytest.mark.parametrize(
    "tail,match",
    [
        (b"", "完了通知"),
        (b"data: [DONE]\n\n", "完了通知"),
        (event({"type": "response.incomplete", "response": {"status": "incomplete"}}), "途中"),
        (
            event(
                {
                    "type": "response.failed",
                    "response": {"error": {"code": "subscription_sharing_usage_limit_exceeded"}},
                }
            ),
            "利用上限",
        ),
        (event({"type": "error", "error": {"code": "subscription_sharing_usage_unavailable"}}), "契約利用"),
        (event({"type": "response.refusal.delta", "delta": "refused"}), "断りました"),
        (b"data: {broken}\n\n", "応答形式"),
        (b'data: {"type":"response.completed"}', "途中"),
    ],
)
async def test_partial_answer_or_failure_never_succeeds(make_backend, tail, match):
    partial = event({"type": "response.output_text.delta", "delta": '{"text":"partial"}'})
    backend = make_backend(lambda request: sse_response(partial + tail))
    reserved = []
    with pytest.raises(analysis.StudioAnalysisError, match=match):
        await backend.generate(Answer, "確認", None, 1, lambda: reserved.append(1), lambda: False)
    assert reserved == [1]


async def test_final_refusal_is_not_accepted_even_with_completed_event(make_backend):
    stream = event(
        {
            "type": "response.completed",
            "response": {
                "status": "completed",
                "output": [{"type": "message", "content": [{"type": "refusal", "refusal": TOKEN}]}],
            },
        }
    )
    backend = make_backend(lambda request: sse_response(stream))
    with pytest.raises(analysis.StudioAnalysisError, match="断りました") as error:
        await backend.generate(Answer, "確認", None, 1, lambda: None, lambda: False)
    assert TOKEN not in str(error.value)


@pytest.mark.parametrize(
    "status,code,match",
    [
        (401, "invalid_token", "ログイン"),
        (403, "subscription_sharing_usage_unavailable", "許可"),
        (429, "rate_limit_exceeded", "利用上限"),
        (400, "context_length_exceeded", "モデルの入力上限"),
        (404, "model_not_found", "画像に対応"),
        (500, "server_error", "通信に失敗"),
    ],
)
async def test_http_errors_are_actionable_and_never_echo_secrets(make_backend, status, code, match):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(status, json={"error": {"code": code, "message": TOKEN}})

    backend = make_backend(handler)
    with pytest.raises(analysis.StudioAnalysisError, match=match) as error:
        await backend.generate(Answer, "確認", None, 1, lambda: None, lambda: False)
    assert TOKEN not in str(error.value) and calls == [1]


async def test_token_failure_happens_before_reserving_or_sending(make_backend):
    async def bad_token():
        raise RuntimeError(TOKEN)

    called = []
    backend = make_backend(lambda request: called.append(1), token_callback=bad_token)
    with pytest.raises(analysis.StudioAnalysisError, match="認証") as error:
        await backend.generate(Answer, "確認", None, 1, lambda: called.append(2), lambda: False)
    assert called == [] and TOKEN not in str(error.value)


async def test_schema_failure_does_not_expose_provider_answer(make_backend):
    backend = make_backend(lambda request: sse_response(completed({"unexpected": TOKEN})))
    with pytest.raises(analysis.StudioAnalysisError, match="解析形式") as error:
        await backend.generate(Answer, "確認", None, 1, lambda: None, lambda: False)
    assert TOKEN not in str(error.value) and error.value.__suppress_context__


class WaitingStream(httpx.AsyncByteStream):
    def __init__(self):
        self.started = asyncio.Event()
        self.closed = False

    async def __aiter__(self):
        self.started.set()
        yield event({"type": "response.created", "response": {"status": "in_progress"}})
        await asyncio.Event().wait()

    async def aclose(self):
        self.closed = True


async def test_cancelling_stream_closes_connection_without_success_cache(make_backend):
    stream = WaitingStream()
    backend = make_backend(
        lambda request: httpx.Response(
            200,
            stream=stream,
            headers={"Content-Type": "text/event-stream"},
        )
    )
    task = asyncio.create_task(backend.generate(Answer, "確認", None, 1, lambda: None, lambda: False))
    await asyncio.wait_for(stream.started.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert stream.closed
    assert not list(backend.work_dir.rglob("*.json"))


def test_batch_planning_keeps_all_frames_and_overlaps_without_lowering_density(tmp_path):
    image = tmp_path / "frame.jpg"
    image.write_bytes(b"jpeg fixture")
    samples = [FrameSample(index, index / 8, image) for index in range(1760)]
    batches = plan_frame_batches(samples, 8)
    assert len(batches) == 22
    assert all(len(batch) <= 96 for batch in batches)
    assert {frame.index for batch in batches for frame in batch} == set(range(1760))
    assert batches[0][-1].index >= batches[1][0].index
    assert samples[-1].time == 219.875  # 180-second story plus 40 seconds of context at 8 FPS.
    tiny_batches = plan_frame_batches(samples[:10], 8, max_images=3, target_bytes=1)
    assert len(tiny_batches) == 10


def test_standard_scan_and_detail_are_split_without_losing_any_images(tmp_path):
    image = tmp_path / "frame.jpg"
    image.write_bytes(b"jpeg fixture")
    for duration, fps, expected_batches in ((180, 1, 2), (60, 8, 6), (100, 8, 10)):
        samples = [FrameSample(index, index / fps, image) for index in range(duration * fps)]
        batches = plan_frame_batches(samples, fps)
        assert len(batches) == expected_batches
        assert max(map(len, batches)) <= 96
        assert {frame.index for batch in batches for frame in batch} == set(range(duration * fps))


def test_batched_review_cannot_pass_without_recorded_setup_action_and_result():
    response = analysis._ReviewResponse(
        status="passed",
        reason="つながっています",
        warnings=[],
        setup_visible=True,
        action_visible=True,
        result_visible=True,
        framing_ok=True,
        continuity_ok=True,
    )
    checked = chatgpt_backend._mark_unobserved_review(response, {"setup", "action"})
    assert checked.status == "needs_review" and not checked.result_visible
    assert checked.setup_visible and checked.action_visible
    assert "結末" in checked.warnings[0]
    assert response.status == "passed" and response.result_visible
    assert chatgpt_backend._mark_unobserved_review(response, {"setup", "action", "result"}) is response
    failed = response.model_copy(update={"status": "failed"})
    assert chatgpt_backend._mark_unobserved_review(failed, set()).status == "failed"


async def test_payload_limit_fails_before_token_and_request(make_backend, monkeypatch):
    called = []

    async def token():
        called.append("token")
        return TOKEN

    backend = make_backend(lambda request: called.append("request"), token_callback=token)
    monkeypatch.setattr(chatgpt_backend, "MAX_API_PAYLOAD_BYTES", 10)
    with pytest.raises(analysis.StudioAnalysisError, match="送信上限"):
        await backend.generate(Answer, "指示", None, 1, lambda: called.append("reserve"), lambda: False)
    assert not called


async def test_split_observations_resume_without_resending_completed_batches(make_backend, tmp_path, monkeypatch):
    video = tmp_path / "source.mp4"
    video.write_bytes(b"source fingerprint fixture")

    async def fake_extract(source, directory, fps, cancelled):
        sample_list = []
        for index in range(6):
            path = directory / f"{index}.jpg"
            path.write_bytes(b"test image")
            sample_list.append(FrameSample(index, index / 2, path))
        return FrameSequence(3, fps, 2, 160, 90, False, tuple(sample_list))

    original_plan = plan_frame_batches
    monkeypatch.setattr(chatgpt_backend, "extract_frames", fake_extract)
    monkeypatch.setattr(
        chatgpt_backend,
        "plan_frame_batches",
        lambda samples, fps, prompt_bytes: original_plan(
            samples,
            fps,
            prompt_bytes,
            max_images=3,
        ),
    )
    calls = []
    fail_final = True

    def handler(request):
        nonlocal fail_final
        body = json.loads(request.content)
        content = body["input"][0]["content"]
        images = [part for part in content if part["type"] == "input_image"]
        calls.append(len(images))
        if images:
            label = next(
                part["text"] for part in content if part["type"] == "input_text" and "フレーム" in part["text"]
            )
            timestamp = float(label.split("から ")[1].split(" 秒")[0])
            return sse_response(
                completed(
                    {
                        "summary": "状態を観察",
                        "beginning_state": "準備",
                        "ending_state": "結果",
                        "observations": [{"time": timestamp, "description": "見える状態", "phase": "setup"}],
                        "uncertainties": [],
                    }
                )
            )
        if fail_final:
            fail_final = False
            return httpx.Response(429, json={"error": {"code": "rate_limit_exceeded"}})
        assert "全バッチの観察記録" in content[0]["text"]
        assert "2個" in content[0]["text"]
        return sse_response(completed({"text": "両区間を統合"}))

    backend = make_backend(handler)
    reserved = []
    with pytest.raises(analysis.StudioAnalysisError, match="利用上限"):
        await backend.generate(Answer, "最終編集判断", video, 2, lambda: reserved.append(1), lambda: False)
    assert calls == [3, 3, 0]
    result = await backend.generate(Answer, "最終編集判断", video, 2, lambda: reserved.append(1), lambda: False)
    assert result.text == "両区間を統合"
    assert calls == [3, 3, 0, 0] and len(reserved) == 4
    assert backend.last_input_metadata["frame_count"] == 6
    assert backend.last_input_metadata["batches"] == 2
    assert len(list(backend.work_dir.rglob("batch-*.json"))) == 2
    assert not list(backend.work_dir.glob("frames-*"))


def test_provider_defaults_and_unsupported_audio_mode_are_explicit():
    assert StudioSettings().provider == "gemini"
    assert StudioSettings(provider="manual", review_export=False).provider == "manual"
    with pytest.raises(ValidationError, match="オフ"):
        StudioSettings(provider="manual")
    for mode in ("speech", "mixed"):
        with pytest.raises(ValidationError, match="音声は受け取りません"):
            StudioSettings(provider="chatgpt", mode=mode)
    settings = StudioSettings(provider="chatgpt", model="account-visible-model")
    assert analysis._analysis_settings(settings)["provider"] == "chatgpt"
    assert analysis._analysis_settings(settings)["model"] == "account-visible-model"


async def test_v021_gemini_cache_reuses_analysis_and_export_without_new_requests(tmp_path, monkeypatch):
    """Load the old on-disk identity and payload format, without new metadata."""
    from openreel.studio import media
    from openreel.studio.prompts import PROMPT_VERSION, review_prompt, scan_prompt, synthesis_prompt

    source = tmp_path / "old-source.mp4"
    source.write_bytes(b"v0.2.1 fixture source")
    work = tmp_path / "analysis"
    settings = StudioSettings()
    fingerprint = hashlib.sha256(source.read_bytes()).hexdigest()

    async def probe(path):
        return MediaInfo(path=str(path), duration=10, width=160, height=90, fps=10, has_audio=False)

    async def progress(message, fraction):
        pass

    class NoRequests:
        cleanup_warnings = []

        async def generate(self, *args):
            pytest.fail("An unchanged v0.2.1 Gemini cache must not trigger an API request")

        async def close(self):
            pass

    def save_legacy(identity, stage, prompt, result):
        cache = work / "response-cache" / identity
        cache.mkdir(parents=True, exist_ok=True)
        (cache / f"{stage}-{analysis._digest(prompt)[:20]}.json").write_text(
            json.dumps({"prompt_version": PROMPT_VERSION, "result": result}), encoding="utf-8"
        )

    monkeypatch.setattr(media, "probe", probe)
    identity = analysis._digest(
        {
            "source": fingerprint,
            "settings": settings.model_dump(
                exclude={"provider", "max_model_calls", "layout", "aspect_ratio", "review_export",
                         "gemini_model_recovery"}
            ),
            "version": PROMPT_VERSION,
        }
    )
    scan = {"window_summary": "静かな全景", "events": [], "warnings": []}
    save_legacy(identity, "scan-00000", scan_prompt(settings, 10, 0, 1), scan)
    save_legacy(
        identity,
        "theme",
        synthesis_prompt(settings, [{"start": 0.0, "end": 10.0, "summary": "静かな全景", "events": []}]),
        {"theme": "全景", "summary": "候補なし", "priorities": [], "warnings": []},
    )
    def factory(*_):
        return NoRequests()

    report = await analysis.analyze_video(
        source, work, settings, "not-used", progress, lambda: False, backend_factory=factory
    )
    assert report.theme == "全景" and report.model_calls == 0
    assert report.coverage[0]["cached"]

    candidate = Candidate(
        id="old-clip",
        title="保存済み候補",
        reason="既存",
        segments=[{"start": 0, "end": 10}],
        main_relevance=0.9,
        complete=True,
        confidence=0.9,
        status="accepted",
    )
    identity = analysis._digest(
        {
            "export": fingerprint,
            "candidate": candidate.model_dump(),
            "settings": settings.model_dump(exclude={"provider", "max_model_calls", "gemini_model_recovery"}),
            "version": PROMPT_VERSION,
        }
    )
    save_legacy(
        identity,
        "export-review",
        review_prompt(settings, candidate, 10),
        {
            "status": "passed",
            "reason": "確認済み",
            "warnings": [],
            "setup_visible": True,
            "action_visible": True,
            "result_visible": True,
            "framing_ok": True,
            "continuity_ok": True,
        },
    )
    review = await analysis.review_export(
        source, candidate, settings, "not-used", work, progress, lambda: False, backend_factory=factory
    )
    assert review["status"] == "passed" and review["model_calls"] == 0


def test_unobserved_evidence_time_is_marked_for_review():
    detail = analysis._DetailResponse(
        title="候補",
        reason="変化",
        segments=[{"start": 0, "end": 2}],
        setup="準備",
        action="動き",
        result="結果",
        main_relevance=1,
        complete=True,
        confidence=0.9,
        evidence=[{"time": 0.25, "description": "画像間の時刻を作った", "phase": "action"}],
        missing_context=[],
        starts_before_action=True,
        ends_after_result=True,
        transitions_coherent=True,
    )
    result = chatgpt_backend._mark_unobserved_evidence(detail, [0, 0.5, 1, 1.5])
    assert not result.complete and result.missing_context
    assert detail.complete  # Preserve the original parsed response for independent checks.


@requires_ffmpeg
async def test_full_pipeline_uses_chatgpt_factory_and_offsets_times_once(make_backend, tmp_path, monkeypatch):
    source = tmp_path / "日本語の長い入力.mp4"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=160x90:r=10:d=12.3",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(source),
    )
    calls = []

    def handler(request):
        body = json.loads(request.content)
        schema = body["text"]["format"]["name"]
        text = body["input"][0]["content"][0]["text"]
        calls.append((body["model"], schema))
        if schema == "ScanResponse":
            events = []
            if "うち2番目です" in text:
                events = [
                    {
                        "local_start": 1,
                        "local_end": 3,
                        "title": "出来事",
                        "setup": "準備",
                        "action": "動作",
                        "result": "結果",
                        "confidence": 0.9,
                        "boundary_warning": "",
                    }
                ]
            return sse_response(completed({"window_summary": "観察", "events": events, "warnings": []}))
        if schema == "SynthesisResponse":
            return sse_response(
                completed(
                    {
                        "theme": "仕掛け",
                        "summary": "準備から結果",
                        "warnings": [],
                        "priorities": [
                            {
                                "event_ids": ["event-00001-000"],
                                "title": "出来事",
                                "reason": "主題",
                                "main_relevance": 0.9,
                            }
                        ],
                    }
                )
            )
        assert schema == "DetailResponse"
        return sse_response(
            completed(
                {
                    "title": "候補",
                    "reason": "準備から結果が見える",
                    "segments": [{"start": 4.5, "end": 7.5}],
                    "setup": "準備",
                    "action": "動作",
                    "result": "結果",
                    "main_relevance": 0.9,
                    "complete": True,
                    "confidence": 0.9,
                    "evidence": [
                        {"time": 4.5, "description": "準備の画面", "phase": "setup"},
                        {"time": 6, "description": "動く画面", "phase": "action"},
                        {"time": 7, "description": "結果の画面", "phase": "result"},
                    ],
                    "missing_context": [],
                    "starts_before_action": True,
                    "ends_after_result": True,
                    "transitions_coherent": True,
                }
            )
        )

    def factory(settings, cache_dir):
        backend = make_backend(handler, model=settings.model)
        backend.work_dir = cache_dir
        return backend

    def no_gemini(*args):
        raise AssertionError("ChatGPT must not fall back to Gemini")

    monkeypatch.setattr(analysis, "_GeminiBackend", no_gemini)

    async def progress(message, fraction):
        pass

    settings = StudioSettings(
        provider="chatgpt",
        model="selected-model",
        min_seconds=1,
        max_seconds=4,
        window_seconds=10,
        overlap_seconds=2,
        scan_fps=1,
        detail_fps=2,
    )
    work_dir = tmp_path / "job"
    report = await analysis.analyze_video(
        source,
        work_dir,
        settings,
        "",
        progress,
        lambda: False,
        backend_factory=factory,
    )
    assert report.model_calls == 4 and len(calls) == 4
    candidate = report.candidates[0]
    assert candidate.status == "accepted"
    assert candidate.segments[0].start == 8.5 and candidate.segments[0].end == 11.5
    assert [item.time for item in candidate.evidence] == [8.5, 10, 11]
    assert len(report.coverage) == 2 and report.coverage[-1]["end"] == pytest.approx(12.3)
    assert all(item["provider"] == "chatgpt" and item["input"]["frame_count"] > 0 for item in report.coverage)
    assert any("音声は送信していません" in warning for warning in report.warnings)
    resumed = await analysis.analyze_video(
        source,
        work_dir,
        settings,
        "",
        progress,
        lambda: False,
        backend_factory=factory,
    )
    assert resumed.model_calls == 4 and len(calls) == 4
    assert all(item["cached"] for item in resumed.coverage)
    changed = settings.model_copy(update={"model": "another-visible-model"})
    after_change = await analysis.analyze_video(
        source,
        work_dir,
        changed,
        "",
        progress,
        lambda: False,
        backend_factory=factory,
    )
    assert after_change.model_calls == 8 and len(calls) == 8
    assert all(model == "another-visible-model" for model, _ in calls[4:])


async def test_manual_or_unconnected_chatgpt_does_not_fall_back_to_gemini(tmp_path, monkeypatch):
    def unexpected(*args):
        raise AssertionError("No Gemini fallback")

    monkeypatch.setattr(analysis, "_GeminiBackend", unexpected)

    async def progress(message, fraction):
        pass

    for settings, expected in [
        (StudioSettings(provider="manual", review_export=False), "手動切り出し"),
        (StudioSettings(provider="chatgpt", model="model"), "ChatGPTへのログイン"),
    ]:
        with pytest.raises(analysis.StudioAnalysisError, match=expected):
            analysis._Session(tmp_path, settings.provider, settings, "", progress, lambda: False)


async def test_factory_and_cache_record_actual_input_and_do_not_reserve_twice(tmp_path):
    class Backend:
        cleanup_warnings = []
        last_input_metadata = {
            "input_type": "timestamped_images",
            "duration": 3,
            "effective_fps": 2,
            "frame_count": 6,
            "width": 160,
            "height": 90,
            "batches": 1,
            "audio_sent": False,
        }
        calls = 0

        async def generate(self, schema, prompt, video, fps, reserve, cancelled):
            self.calls += 1
            reserve()
            return Answer(text="確認済み")

        async def close(self):
            pass

    backend = Backend()
    received = []

    def factory(settings, cache_dir):
        received.append((settings.provider, cache_dir))
        return backend

    async def progress(message, fraction):
        pass

    settings = StudioSettings(provider="chatgpt", model="account-model")
    session = analysis._Session(tmp_path, "identity", settings, "", progress, lambda: False, factory)
    value, cached = await session.request("stage", Answer, "指示", None, 2, "確認", 0.5)
    assert not cached and value.text == "確認済み" and session.budget.count == 1
    second = analysis._Session(tmp_path, "identity", settings, "", progress, lambda: False, factory)
    _, cached = await second.request("stage", Answer, "指示", None, 2, "確認", 0.5)
    assert cached and second.last_input_metadata["frame_count"] == 6
    assert backend.calls == 1 and second.budget.count == 1
    assert received[0][0] == "chatgpt" and received[0][1] == tmp_path / "response-cache" / "identity"
    assert "実際の確認密度2fps、6枚" in analysis._image_input_note(second.last_input_metadata, 2)
