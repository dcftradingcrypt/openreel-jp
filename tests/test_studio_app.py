"""Local editor integration tests: real media, deterministic analysis responses.

No API key or paid model call is used. Semantic video accuracy is not measured.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import httpx
import pytest

from openreel.studio import __version__, analysis
from openreel.studio.app import create_app
from openreel.studio.jobs import JobManager, youtube_url
from openreel.studio.models import AnalysisReport, Candidate, Span, StudioSettings
from openreel.studio.store import JobStore

TEST_KEY = "test-only-secret-never-sent-to-a-provider"


def sample_report() -> AnalysisReport:
    return AnalysisReport(
        theme="球が動いて仕掛けが完成する",
        summary="無言の動作を前後関係ごと確認する。",
        model_calls=3,
        candidates=[
            Candidate(
                id="scene-1",
                title="準備から結果まで",
                reason="一連の出来事がまとまっている",
                segments=[Span(start=0.5, end=2.5)],
                setup="球を置く",
                action="球が動く",
                result="扉が開く",
                main_relevance=0.9,
                confidence=0.9,
                complete=True,
                status="accepted",
                selected=True,
            )
        ],
    )


async def fake_analysis(**kwargs) -> AnalysisReport:
    await kwargs["progress"]("テスト用の解析応答", 0.5)
    return sample_report()


@pytest.fixture(scope="module")
def silent_video(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("日本語の入力")
    path = folder / "音声のない動作.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x90:rate=8:duration=3",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
        timeout=30,
    )
    return path


@pytest.fixture
async def editor(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(analysis, "analyze_video", fake_analysis)
    app = create_app(tmp_path / "data")
    manager = app.state.manager
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        yield client, manager
    await app.state.connection_check.close()
    await manager.shutdown()


async def create_ready(client, manager, source, **settings):
    response = await client.post("/api/connection", json={"api_key": TEST_KEY})
    assert response.status_code == 200 and response.json()["verified"] is False
    response = await client.post(
        "/api/jobs",
        json={
            "input_path": str(source),
            "settings": {"min_seconds": 0.5, "max_seconds": 3, **settings},
        },
    )
    assert response.status_code == 201, response.text
    job_id = response.json()["id"]
    await manager.tasks[job_id]
    job = manager.store.get(job_id)
    assert job["status"] == "ready", job
    return job


async def test_starts_without_key_and_explains_missing_key(editor, silent_video):
    client, manager = editor
    assert (await client.get("/")).status_code == 200
    system = (await client.get("/api/system")).json()
    assert system["api_key_configured"] is False
    response = await client.post("/api/jobs", json={"input_path": str(silent_video)})
    assert response.status_code == 400 and "APIキー" in response.json()["detail"]
    assert manager.store.all() == []


async def test_upload_keeps_japanese_name_and_rejects_broken_video(editor, silent_video):
    client, manager = editor
    broken = await client.post("/api/uploads", files={"file": ("壊れた動画.mp4", b"not a video", "video/mp4")})
    assert broken.status_code == 400, broken.text
    assert not list(manager.store.uploads_root.iterdir())
    upload = await client.post(
        "/api/uploads",
        files={
            "file": ("C:\\Users\\user\\動きだけ.mp4", silent_video.read_bytes(), "video/mp4"),
        },
    )
    assert upload.status_code == 200, upload.text
    assert upload.json()["name"] == "動きだけ.mp4"
    assert upload.json()["media"]["has_audio"] is False
    await client.post("/api/connection", json={"api_key": TEST_KEY})
    job = await client.post(
        "/api/jobs",
        json={
            "source_id": upload.json()["source_id"],
            "settings": {"min_seconds": 0.5, "max_seconds": 3},
        },
    )
    assert job.status_code == 201
    await manager.tasks[job.json()["id"]]
    assert manager.store.get(job.json()["id"])["status"] == "ready"


async def test_real_export_failed_content_review_and_download_are_distinct(editor, silent_video, monkeypatch):
    client, manager = editor

    async def review(**kwargs):
        assert kwargs["video"].is_file()
        return {"status": "failed", "reason": "結果が見えない", "warnings": [], "total_model_calls": 4}

    monkeypatch.setattr(analysis, "review_export", review)
    job = await create_ready(client, manager, silent_video)
    job_id = job["id"]
    render = await client.post(f"/api/jobs/{job_id}/render", json={"candidate_ids": ["scene-1"]})
    assert render.status_code == 200
    await manager.tasks[job_id]
    assert job["status"] == "completed", job
    output = job["exports"]["scene-1"]
    assert output["qc"]["ok"] and output["qc"]["full_decode"]
    assert output["qc"]["has_audio"] is False
    assert (output["qc"]["width"], output["qc"]["height"]) == (1080, 1920)
    assert output["review"]["status"] == "failed"
    assert "未合格" in job["stage"] and job["report"]["model_calls"] == 4
    download = await client.get(output["url"] + "?download=true")
    assert download.status_code == 200 and download.headers["content-type"] == "video/mp4"
    assert len(download.content) > 1000
    source_range = await client.get(f"/api/jobs/{job_id}/source", headers={"Range": "bytes=0-99"})
    assert source_range.status_code == 206 and len(source_range.content) == 100
    report = await client.get(f"/api/jobs/{job_id}/report")
    assert report.json()["exports"]["scene-1"]["review"]["status"] == "failed"
    assert TEST_KEY not in report.text
    for file in manager.store.root.rglob("*.json"):
        assert TEST_KEY not in file.read_text(encoding="utf-8")
    before = job["stage"]
    await client.post(f"/api/jobs/{job_id}/cancel")
    assert job["status"] == "completed" and job["stage"] == before


async def test_edit_invalidates_previous_export_and_rejects_outside_times(editor, silent_video):
    client, manager = editor
    job = await create_ready(client, manager, silent_video, review_export=False)
    job_id = job["id"]
    manager.render(job_id, ["scene-1"])
    await manager.tasks[job_id]
    assert job["exports"]["scene-1"]["review"]["status"] == "not_run"
    response = await client.patch(
        f"/api/jobs/{job_id}/candidates/scene-1",
        json={
            "segments": [{"start": 1, "end": 4}],
        },
    )
    assert response.status_code == 400
    response = await client.patch(
        f"/api/jobs/{job_id}/candidates/scene-1",
        json={
            "segments": [{"start": 0, "end": 2}],
            "selected": True,
        },
    )
    assert response.status_code == 200
    candidate = job["report"]["candidates"][0]
    assert candidate["status"] == "needs_review" and not candidate["complete"] and not candidate["selected"]
    assert not job["exports"]
    assert (await client.get(f"/api/jobs/{job_id}/clips/scene-1")).status_code == 404


async def test_changed_original_cannot_silently_render_stale_timestamps(editor, silent_video, tmp_path):
    client, manager = editor
    copy = tmp_path / "input.mp4"
    copy.write_bytes(silent_video.read_bytes())
    job = await create_ready(client, manager, copy, review_export=False)
    with copy.open("ab") as stream:
        stream.write(b"changed-after-analysis")
    manager.render(job["id"], ["scene-1"])
    await manager.tasks[job["id"]]
    assert job["status"] == "failed" and "変わっています" in job["error"]
    assert not job["exports"]


async def test_server_restart_requires_key_but_preserves_job_and_resume_budget(editor, silent_video, monkeypatch):
    client, manager = editor
    entered = asyncio.Event()

    async def blocking_analysis(**kwargs):
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(analysis, "analyze_video", blocking_analysis)
    await client.post("/api/connection", json={"api_key": TEST_KEY})
    job = manager.create(
        StudioSettings(model="gemini-2.5-flash", min_seconds=0.5, max_seconds=3), source=str(silent_video)
    )
    await asyncio.wait_for(entered.wait(), 10)
    assert (await client.delete("/api/connection")).status_code == 400
    await manager.shutdown()
    assert job["status"] == "interrupted"
    restarted = JobManager(manager.store.root)
    assert restarted.store.get(job["id"])["status"] == "interrupted"
    assert restarted.api_key == ""
    with pytest.raises(ValueError, match="APIキー"):
        restarted.resume(job["id"])
    restarted.api_key = TEST_KEY
    monkeypatch.setattr(analysis, "analyze_video", fake_analysis)
    restarted.resume(job["id"], max_model_calls=100)
    await restarted.tasks[job["id"]]
    assert restarted.store.get(job["id"])["status"] == "ready"
    assert restarted.store.get(job["id"])["settings"]["max_model_calls"] == 100
    await restarted.shutdown()


async def test_cancel_stops_pending_work_and_resume_can_increase_budget(editor, silent_video, monkeypatch):
    client, manager = editor
    entered = asyncio.Event()

    async def blocking_analysis(**kwargs):
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(analysis, "analyze_video", blocking_analysis)
    await client.post("/api/connection", json={"api_key": TEST_KEY})
    job = manager.create(StudioSettings(min_seconds=0.5, max_seconds=3), source=str(silent_video))
    await asyncio.wait_for(entered.wait(), 10)
    queued = manager.create(StudioSettings(min_seconds=0.5, max_seconds=3), source=str(silent_video))
    response = await client.post(f"/api/jobs/{queued['id']}/cancel")
    assert response.status_code == 200 and queued["status"] == "cancelled"
    assert not manager.active(queued["id"])
    await manager.cancel(job["id"])
    monkeypatch.setattr(analysis, "analyze_video", fake_analysis)
    response = await client.post(f"/api/jobs/{job['id']}/resume", json={"max_model_calls": 120})
    assert response.status_code == 200
    await manager.tasks[job["id"]]
    assert job["status"] == "ready" and job["settings"]["max_model_calls"] == 120


async def test_errors_are_redacted_and_invalid_external_requests_blocked(editor, silent_video, monkeypatch):
    client, manager = editor
    response = await client.post(
        "/api/connection", json={"api_key": TEST_KEY}, headers={"Origin": "https://example.org"}
    )
    assert response.status_code == 403 and not manager.api_key
    response = await client.post("/api/connection", json={"api_key": TEST_KEY * 30})
    assert response.status_code == 422 and TEST_KEY not in response.text
    await client.post("/api/connection", json={"api_key": TEST_KEY})

    async def failed_analysis(**kwargs):
        raise RuntimeError("Provider failed: " + TEST_KEY)

    monkeypatch.setattr(analysis, "analyze_video", failed_analysis)
    job = manager.create(StudioSettings(), source=str(silent_video))
    await manager.tasks[job["id"]]
    assert job["status"] == "failed" and TEST_KEY not in job["error"]
    assert job["report"] is None
    assert TEST_KEY not in (manager.store.job_dir(job["id"]) / "job.json").read_text(encoding="utf-8")


async def test_gemini_failure_keeps_stage_and_safe_details_then_clears_on_resume(
    editor, silent_video, monkeypatch,
):
    client, manager = editor
    await client.post("/api/connection", json={"api_key": TEST_KEY})
    stage = "全体確認 2/10（2:40〜5:40）"

    async def failed_analysis(**kwargs):
        await kwargs["progress"](stage, 0.25)
        raise analysis.StudioAnalysisError(
            "Geminiがアプリからの送信内容を受け付けませんでした（HTTP 400）。",
            diagnostic={
                "provider": "gemini", "operation": "generate", "operation_label": "AIによる内容の確認",
                "code": "GEMINI_REQUEST_INVALID", "http_status": 400, "exception_type": "ClientError",
                "model": "gemini-2.5-flash", "sdk_version": "3.7.0", "retryable": False,
                "provider_status": "INVALID_ARGUMENT",
                "raw_response": {"key": TEST_KEY, "prompt": "private video description"},
                "request_url": "https://example.invalid/?key=" + TEST_KEY,
                "stage": "must not overwrite the application's stage",
            },
        )

    monkeypatch.setattr(analysis, "analyze_video", failed_analysis)
    job = manager.create(
        StudioSettings(model="gemini-2.5-flash", min_seconds=0.5, max_seconds=3), source=str(silent_video)
    )
    await manager.tasks[job["id"]]
    assert job["status"] == "failed" and job["stage"] == stage
    assert job["progress"] == 0.25 and job["report"] is None
    details = job["error_details"]
    assert details["operation"] == "generate" and details["http_status"] == 400
    assert details["stage"] == stage and details["provider_status"] == "INVALID_ARGUMENT"
    assert details["app_version"] == __version__
    assert "raw_response" not in details and "request_url" not in details
    persisted = (manager.store.job_dir(job["id"]) / "job.json").read_text(encoding="utf-8")
    assert TEST_KEY not in persisted and "private video description" not in persisted
    reloaded = JobStore(manager.store.root).get(job["id"])
    assert reloaded["stage"] == stage and reloaded["error_details"] == details
    assert (await client.get(f"/api/jobs/{job['id']}")).json()["error_details"] == details

    monkeypatch.setattr(analysis, "analyze_video", fake_analysis)
    resumed = await client.post(f"/api/jobs/{job['id']}/resume", json={})
    assert resumed.status_code == 200
    assert resumed.json()["error"] is None and resumed.json()["error_details"] is None
    await manager.tasks[job["id"]]
    assert job["status"] == "ready" and job["error_details"] is None
    assert job["settings"]["model"] == "gemini-2.5-flash"


async def test_diagnostic_allowlist_rejects_unknown_fields_and_redacts_known_values(editor):
    _, manager = editor
    manager.api_key = TEST_KEY
    details = manager.safe_error_details({
        "provider": "gemini", "model": TEST_KEY, "operation": ["invalid"],
        "exception_type": "x" * 1000, "http_status": True, "retryable": "yes",
        "raw_response": TEST_KEY,
    })
    assert details == {"provider": "gemini", "model": "[非表示]", "exception_type": "x" * 200}
    assert manager.safe_error_details(None) is None


async def test_legacy_failed_job_preserves_original_message_and_unknown_error_version(editor):
    client, manager = editor
    message = (
        "選択したGeminiモデル、または送信済み動画が見つかりません。"
        "再開しても同じ場合は、接続設定で利用できるモデルを選び、"
        "新しい作業として動画を読み込んでください。"
    )
    job = {
        "id": "a" * 32, "status": "failed", "error": message,
        "settings": {"provider": "gemini", "model": "gemini-2.5-flash"},
        "error_details": {"code": "GEMINI_RESOURCE_NOT_FOUND", "http_status": 404},
    }
    manager.store.save(job)
    response = await client.get(f"/api/jobs/{job['id']}")
    assert response.status_code == 200
    assert response.json()["error"] == message
    assert "app_version" not in response.json()["error_details"]
    reloaded = JobStore(manager.store.root).get(job["id"])
    assert reloaded["error"] == message
    assert "app_version" not in reloaded["error_details"]


async def test_gemini_model_listing_failure_returns_safe_specific_message(editor, monkeypatch):
    from google import genai
    from google.genai.errors import ClientError

    client, _ = editor
    await client.post("/api/connection", json={"api_key": TEST_KEY})

    def unavailable_client(**kwargs):
        raise ClientError(400, {"error": {
            "status": "INVALID_ARGUMENT", "message": "API key not valid: " + TEST_KEY,
            "details": [{"reason": "API_KEY_INVALID", "private": TEST_KEY}],
        }})

    monkeypatch.setattr(genai, "Client", unavailable_client)
    response = await client.get("/api/models?provider=gemini")
    assert response.status_code == 502
    assert "APIキーを受け付けませんでした" in response.json()["detail"]
    assert TEST_KEY not in response.text and "private" not in response.text


async def test_resume_changes_model_only_when_requested_and_keeps_job_data(editor, silent_video, monkeypatch):
    client, manager = editor
    await client.post("/api/connection", json={"api_key": TEST_KEY})

    async def failed_analysis(**kwargs):
        raise analysis.StudioAnalysisError("このモデルは利用できません。")

    monkeypatch.setattr(analysis, "analyze_video", failed_analysis)
    job = manager.create(StudioSettings(model="gemini-2.5-flash"), source=str(silent_video))
    await manager.tasks[job["id"]]
    work = manager.store.job_dir(job["id"]) / "analysis"
    old_cache = work / "response-cache" / "old-model" / "saved.json"
    old_cache.parent.mkdir(parents=True)
    old_cache.write_text('{"result":"kept"}')
    budget = work / "model-usage.json"
    budget.write_text('{"model_calls":7}')
    source = job["source"]
    monkeypatch.setattr(analysis, "analyze_video", fake_analysis)
    response = await client.post(
        f"/api/jobs/{job['id']}/resume", json={"model": "gemini-3.8-flash", "max_model_calls": 100},
    )
    assert response.status_code == 200
    await manager.tasks[job["id"]]
    assert job["status"] == "ready" and job["source"] == source
    assert len(manager.store.all()) == 1
    assert job["settings"]["model"] == "gemini-3.8-flash"
    assert job["analysis_model"] == "gemini-3.8-flash"
    assert job["model_history"][0]["from_model"] == "gemini-2.5-flash"
    assert job["model_history"][0]["to_model"] == "gemini-3.8-flash"
    assert job["model_history"][0]["action"] == "analyze"
    assert old_cache.read_text() == '{"result":"kept"}'
    assert json.loads(budget.read_text())["model_calls"] == 7


@pytest.mark.parametrize("tamper", [False, True])
async def test_review_resume_preserves_candidates_and_reuses_only_unchanged_render(
    editor, silent_video, monkeypatch, tamper,
):
    from openreel.studio import media

    client, manager = editor
    render_calls = []
    original_render = media.render_candidate

    async def count_render(*args, **kwargs):
        render_calls.append(1)
        return await original_render(*args, **kwargs)

    async def failed_review(**kwargs):
        raise analysis.StudioAnalysisError("完成動画の確認で一時的に停止しました。")

    monkeypatch.setattr(media, "render_candidate", count_render)
    monkeypatch.setattr(analysis, "review_export", failed_review)
    job = await create_ready(client, manager, silent_video, model="gemini-2.5-flash")
    original_candidates = json.dumps(job["report"]["candidates"], sort_keys=True)
    await client.post(f"/api/jobs/{job['id']}/render", json={"candidate_ids": ["scene-1"]})
    await manager.tasks[job["id"]]
    assert job["status"] == "failed" and job["resume_action"] == "render"
    saved = job["exports"]["scene-1"]
    assert saved["status"] == "rendered" and saved["render_fingerprint"]
    if tamper:
        Path(saved["path"]).write_bytes(b"changed-after-failure")

    async def passed_review(**kwargs):
        assert kwargs["settings"].model == "gemini-3.8-flash"
        assert kwargs["video"].stat().st_size > 1000
        return {"status": "passed", "reason": "確認済み", "total_model_calls": 4}

    monkeypatch.setattr(analysis, "review_export", passed_review)
    response = await client.post(f"/api/jobs/{job['id']}/resume", json={"model": "gemini-3.8-flash"})
    assert response.status_code == 200
    await manager.tasks[job["id"]]
    assert job["status"] == "completed"
    assert len(render_calls) == (2 if tamper else 1)
    assert json.dumps(job["report"]["candidates"], sort_keys=True) == original_candidates
    assert job["analysis_model"] == "gemini-2.5-flash"
    assert job["model_history"][0]["action"] == "render"
    assert job["exports"]["scene-1"]["review"]["model"] == "gemini-3.8-flash"
    assert job["exports"]["scene-1"]["review"]["api_version"] == "v1"


async def test_live_check_is_explicit_scoped_and_blocks_overlapping_gemini_jobs(editor, silent_video, monkeypatch):
    from openreel.studio import connection_check as checks

    client, manager = editor
    checker = client._transport.app.state.connection_check
    entered, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def sample(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"sample")

    class Backend:
        cleanup_warnings = []
        operation = "generate"

        def __init__(self, api_key, model, **kwargs):
            assert api_key == TEST_KEY
            calls.append(model)

        async def prepare(self):
            pass

        async def generate(self, schema, prompt, video, fps, reserve, cancelled):
            reserve()
            entered.set()
            await release.wait()
            return schema(window_summary="色の図形が動く", events=[], warnings=[])

        async def close(self):
            pass

    monkeypatch.setattr(checks, "create_sample", sample)
    monkeypatch.setattr(checks, "_GeminiBackend", Backend)
    await client.post("/api/connection", json={"api_key": TEST_KEY})
    status = await client.get("/api/connection/check", params={"model": "gemini-3.8-flash"})
    assert status.json()["status"] == "idle" and calls == []
    start = await client.post("/api/connection/check", json={"model": "gemini-3.8-flash"})
    assert start.status_code == 200 and start.json()["active"] is True
    await asyncio.wait_for(entered.wait(), 5)
    duplicate = await client.post("/api/connection/check", json={"model": "gemini-3.8-flash"})
    assert duplicate.status_code == 400 and calls == ["gemini-3.8-flash"]
    blocked = await client.post("/api/jobs", json={"input_path": str(silent_video)})
    assert blocked.status_code == 400 and "接続確認" in blocked.text
    other = (await client.get("/api/connection/check", params={"model": "gemini-3.6-flash"})).json()
    assert other["status"] == "idle" and other["active"] is True
    assert other["active_model"] == "gemini-3.8-flash"
    release.set()
    await checker.task
    result = (await client.get("/api/connection/check", params={"model": "gemini-3.8-flash"})).json()
    assert result["status"] == "passed" and result["model_calls"] == 1
    assert result["scope"] == "sample_video" and result["full_job_verified"] is False
    assert TEST_KEY not in json.dumps(result)
    await client.post("/api/connection", json={"api_key": "different-test-key"})
    changed = await client.get("/api/connection/check", params={"model": "gemini-3.8-flash"})
    assert changed.json()["status"] == "idle"
    assert manager.store.all() == []


async def test_key_change_rechecks_running_jobs_after_waiting_for_check_cleanup(editor, silent_video, monkeypatch):
    client, manager = editor
    checker = client._transport.app.state.connection_check
    await client.post("/api/connection", json={"api_key": TEST_KEY})
    cancelling, allow_cancel, analyzing = asyncio.Event(), asyncio.Event(), asyncio.Event()
    original_cancel = checker.cancel

    async def delayed_cancel():
        cancelling.set()
        await allow_cancel.wait()
        return await original_cancel()

    async def blocking_analysis(**kwargs):
        analyzing.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(checker, "cancel", delayed_cancel)
    monkeypatch.setattr(analysis, "analyze_video", blocking_analysis)
    change = asyncio.create_task(client.post("/api/connection", json={"api_key": "new-key"}))
    await asyncio.wait_for(cancelling.wait(), 5)
    created = await client.post("/api/jobs", json={"input_path": str(silent_video)})
    assert created.status_code == 201
    await asyncio.wait_for(analyzing.wait(), 5)
    allow_cancel.set()
    response = await change
    assert response.status_code == 400
    assert manager.api_key == TEST_KEY
    await manager.cancel(created.json()["id"])


def test_only_single_youtube_video_urls_are_allowed():
    assert youtube_url("https://youtu.be/abcdefghijk?t=8") == "https://www.youtube.com/watch?v=abcdefghijk"
    for url in [
        "http://youtu.be/abcdefghijk",
        "https://example.org/video",
        "https://youtube.com/playlist?list=x",
        "https://youtube.com.evil.org/watch?v=abcdefghijk",
        "file:///tmp/video.mp4",
    ]:
        with pytest.raises(ValueError):
            youtube_url(url)


def test_crashed_and_corrupt_records_do_not_appear_completed(tmp_path):
    store = JobStore(tmp_path)
    store.save({"id": "a" * 32, "status": "rendering", "stage": "処理中"})
    bad = store.job_dir("b" * 32)
    bad.mkdir()
    (bad / "job.json").write_text("{incomplete", encoding="utf-8")
    reloaded = JobStore(tmp_path)
    assert reloaded.get("a" * 32)["status"] == "interrupted"
    assert len(reloaded.warnings) == 1
    assert json.loads((store.job_dir("a" * 32) / "job.json").read_text())["status"] == "interrupted"
