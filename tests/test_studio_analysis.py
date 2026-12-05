"""Tests of time integrity, completeness gates, restart and failure behavior.

These tests use deterministic model responses, not paid Gemini calls. They do
not measure model accuracy on real Japanese video.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from openreel.studio import analysis, media
from openreel.studio.models import MediaInfo, Span, StudioSettings


def detail(**changes):
    payload = {
        "title": "仕掛けが動いて結果が出る",
        "reason": "準備から結果まで見える",
        "segments": [{"start": 1, "end": 11}],
        "setup": "ボールを台に置く",
        "action": "ボールが落ちてレバーが動く",
        "result": "扉が開く",
        "main_relevance": 0.9,
        "complete": True,
        "confidence": 0.9,
        "evidence": [
            {"time": 1.5, "description": "台とボールが見える", "phase": "setup"},
            {"time": 5, "description": "レバーが動く", "phase": "action"},
            {"time": 10, "description": "開いた扉が見える", "phase": "result"},
        ],
        "missing_context": [],
        "starts_before_action": True,
        "ends_after_result": True,
        "transitions_coherent": True,
    }
    payload.update(changes)
    return analysis._DetailResponse.model_validate(payload)


def test_window_coverage_includes_tail_and_overlap():
    windows = analysis.plan_windows(30, 10, 2)
    assert [(w.start, w.end) for w in windows] == [(0, 10), (8, 18), (16, 26), (24, 30)]
    assert windows[0].start == 0 and windows[-1].end == 30
    assert all(right.start <= left.end for left, right in zip(windows, windows[1:]))


@pytest.mark.parametrize("duration,window,overlap", [(30, 10, 10), (0, 10, 2), (30, 10, -1)])
def test_invalid_windows_do_not_loop(duration, window, overlap):
    with pytest.raises(ValueError):
        analysis.plan_windows(duration, window, overlap)


def test_settings_and_candidate_paths_are_validated():
    with pytest.raises(ValidationError):
        StudioSettings(min_seconds=80, max_seconds=20)
    with pytest.raises(ValidationError):
        StudioSettings(detail_fps=25)
    candidate = analysis.gate_candidate(detail(), Span(start=100, end=120), 200, StudioSettings(), "safe-id")
    payload = candidate.model_dump()
    payload["id"] = "../../outside"
    with pytest.raises(ValidationError):
        type(candidate).model_validate(payload)


def test_local_timestamps_are_converted_exactly_once():
    candidate = analysis.gate_candidate(detail(), Span(start=100, end=120), 200, StudioSettings(), "clip-1")
    assert candidate.status == "accepted"
    assert candidate.complete
    assert candidate.segments == [Span(start=101, end=111)]
    assert [item.time for item in candidate.evidence] == [101.5, 105, 110]


def test_outside_timestamp_is_rejected_without_clamping():
    response = detail(segments=[{"start": 1, "end": 21}])
    candidate = analysis.gate_candidate(response, Span(start=100, end=120), 200, StudioSettings(), "clip-1")
    assert candidate.status == "rejected"
    assert candidate.segments == []
    assert not candidate.selected


@pytest.mark.parametrize(
    "changes",
    [
        {"ends_after_result": False},
        {"evidence": [{"time": 5, "description": "動く", "phase": "action"}]},
        {"result": ""},
        {"complete": False},
        {"transitions_coherent": False},
        {"confidence": 0.5},
        {"main_relevance": 0.2},
    ],
)
def test_incomplete_or_unproven_story_is_never_accepted(changes):
    candidate = analysis.gate_candidate(detail(**changes), Span(start=100, end=120), 200, StudioSettings(), "clip-1")
    assert candidate.status == "needs_review"
    assert not candidate.complete and not candidate.selected
    assert candidate.warnings


def test_overlength_story_is_not_silently_cut():
    candidate = analysis.gate_candidate(
        detail(segments=[{"start": 1, "end": 19}]),
        Span(start=100, end=120),
        200,
        StudioSettings(min_seconds=8, max_seconds=12),
        "clip-1",
    )
    assert candidate.status == "needs_review"
    assert candidate.segments[0].end == 119


def test_result_at_excluded_end_frame_is_not_evidence():
    response = detail()
    response.evidence[-1].time = 11
    candidate = analysis.gate_candidate(response, Span(start=100, end=120), 200, StudioSettings(), "clip-1")
    assert candidate.status == "needs_review"
    assert not any(item.phase == "result" for item in candidate.evidence)


def test_context_start_without_earlier_view_is_not_auto_accepted():
    response = detail(segments=[{"start": 0, "end": 11}])
    candidate = analysis.gate_candidate(response, Span(start=100, end=120), 200, StudioSettings(), "clip-1")
    assert candidate.status == "needs_review"
    assert any("冒頭" in warning for warning in candidate.warnings)


def test_model_cannot_return_more_segments_than_renderer_supports():
    with pytest.raises(ValidationError):
        detail(segments=[{"start": number * 3, "end": number * 3 + 2} for number in range(4)])


def test_subsecond_scan_events_survive_candidate_discovery():
    raw = analysis._ScanResponse.model_validate(
        {
            "window_summary": "ボールが素早く動く",
            "warnings": [],
            "events": [
                {
                    "local_start": 1,
                    "local_end": 1.2,
                    "title": "ボールの動き",
                    "setup": "",
                    "action": "一瞬ボールが跳ねる",
                    "result": "",
                    "confidence": 0.8,
                    "boundary_warning": "前後の確認が必要",
                }
            ],
        }
    )
    converted, warnings = analysis._convert_scan(raw, Span(start=20, end=30), 2)
    assert not warnings
    assert converted["events"][0]["start"] == 21
    assert converted["events"][0]["end"] == 21.2


def test_duplicates_prefer_the_complete_story():
    first = analysis.gate_candidate(detail(), Span(start=100, end=120), 200, StudioSettings(), "clip-1")
    second = analysis.gate_candidate(
        detail(ends_after_result=False), Span(start=100, end=120), 200, StudioSettings(), "clip-2"
    )
    results = analysis.rank_candidates([second, first], 1)
    assert results[0].id == "clip-1" and results[0].selected
    assert results[1].id == "clip-2" and results[1].status == "rejected"


class FakeBackend:
    calls: list[str] = []
    fail_theme = False
    duplicate_proposal = False

    def __init__(self, api_key, model):
        self.cleanup_warnings = []

    async def close(self):
        pass

    async def generate(self, schema, prompt, video, fps, reserve, cancelled):
        reserve()
        self.calls.append(schema.__name__)
        if schema is analysis._ScanResponse:
            return schema.model_validate(
                {
                    "window_summary": "準備してボールが跳ねる",
                    "warnings": [],
                    "events": [
                        {
                            "local_start": 1,
                            "local_end": 4,
                            "title": "仕掛け",
                            "setup": "ボールを置く",
                            "action": "跳ねる",
                            "result": "扉が開く",
                            "confidence": 0.9,
                            "boundary_warning": "",
                        }
                    ],
                }
            )
        if schema is analysis._SynthesisResponse:
            if self.fail_theme:
                type(self).fail_theme = False
                raise analysis.StudioAnalysisError("テスト用の通信失敗")
            response = schema.model_validate(
                {
                    "theme": "ボールで動く仕掛け",
                    "summary": "準備と仕掛けの作動",
                    "warnings": [],
                    "priorities": [
                        {
                            "event_ids": ["event-00002-000"],
                            "title": "仕掛け",
                            "reason": "主題の結果が見える",
                            "main_relevance": 0.9,
                        }
                    ],
                }
            )
            if self.duplicate_proposal:
                response.priorities.append(response.priorities[0].model_copy(deep=True))
            return response
        if schema is analysis._DetailResponse:
            return detail()
        if schema is analysis._ReviewResponse:
            return schema.model_validate(
                {
                    "status": "passed",
                    "reason": "全体と結果が見える",
                    "warnings": [],
                    "setup_visible": True,
                    "action_visible": True,
                    "result_visible": True,
                    "framing_ok": True,
                    "continuity_ok": True,
                }
            )
        raise AssertionError("Unknown schema")


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"fixture-source-not-a-real-video")
    work = tmp_path / "analysis"
    encoded = []

    async def fake_probe(path):
        return MediaInfo(path=str(path), duration=30, width=1280, height=720, fps=30, has_audio=False)

    async def fake_clip(source, out, start, end, fps):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"fixture-clip")
        encoded.append((start, end, fps))
        return out

    async def progress(message, fraction):
        assert 0 <= fraction <= 1

    monkeypatch.setattr(media, "probe", fake_probe)
    monkeypatch.setattr(media, "make_analysis_clip", fake_clip)
    monkeypatch.setattr(analysis, "_GeminiBackend", FakeBackend)
    FakeBackend.calls = []
    FakeBackend.fail_theme = False
    FakeBackend.duplicate_proposal = False
    settings = StudioSettings(window_seconds=10, overlap_seconds=2, min_seconds=8, max_seconds=12, max_clips=1)
    return source, work, settings, progress, encoded


@pytest.mark.asyncio
async def test_pipeline_covers_full_source_and_resume_reuses_every_response(pipeline):
    source, work, settings, progress, encoded = pipeline
    report = await analysis.analyze_video(source, work, settings, "SECRET-FIXTURE", progress, lambda: False)
    assert report.model_calls == 6
    assert report.candidates[0].status == "accepted"
    # Third scan event is at 17..20; detail context starts at 12, not zero.
    assert report.candidates[0].segments == [Span(start=13, end=23)]
    assert len(report.coverage) == 4
    assert report.coverage[-1]["end"] == 30
    first_encode_count = len(encoded)
    resumed = await analysis.analyze_video(source, work, settings, "SECRET-FIXTURE", progress, lambda: False)
    assert resumed.model_calls == 6 and len(FakeBackend.calls) == 6
    assert len(encoded) == first_encode_count
    assert all(window["cached"] for window in resumed.coverage)
    for path in work.rglob("*.json"):
        assert "SECRET-FIXTURE" not in path.read_text()


@pytest.mark.asyncio
async def test_failed_api_is_not_success_with_no_candidates_and_can_resume(pipeline):
    source, work, settings, progress, encoded = pipeline
    FakeBackend.fail_theme = True
    with pytest.raises(analysis.StudioAnalysisError):
        await analysis.analyze_video(source, work, settings, "secret", progress, lambda: False)
    assert not (work / "analysis-report.json").exists()
    report = await analysis.analyze_video(source, work, settings, "secret", progress, lambda: False)
    assert report.model_calls == 7
    assert len([call for call in FakeBackend.calls if call == "_ScanResponse"]) == 4
    assert report.candidates


@pytest.mark.asyncio
async def test_budget_stops_before_extra_model_calls_and_can_increase_without_restarting(pipeline):
    source, work, settings, progress, encoded = pipeline
    limited = settings.model_copy(update={"max_model_calls": 4})
    with pytest.raises(analysis.StudioAnalysisError, match="上限"):
        await analysis.analyze_video(source, work, limited, "secret", progress, lambda: False)
    assert len(FakeBackend.calls) == 4
    report = await analysis.analyze_video(source, work, settings, "secret", progress, lambda: False)
    assert report.model_calls == 6
    assert all(window["cached"] for window in report.coverage)


@pytest.mark.asyncio
async def test_source_change_invalidates_cache_but_keeps_job_budget(pipeline):
    source, work, settings, progress, encoded = pipeline
    await analysis.analyze_video(source, work, settings, "secret", progress, lambda: False)
    source.write_bytes(b"different-original-video")
    report = await analysis.analyze_video(source, work, settings, "secret", progress, lambda: False)
    assert report.model_calls == 12
    assert not any(window["cached"] for window in report.coverage)


@pytest.mark.asyncio
async def test_duplicate_proposals_never_create_duplicate_candidate_ids(pipeline):
    source, work, settings, progress, encoded = pipeline
    FakeBackend.duplicate_proposal = True
    report = await analysis.analyze_video(source, work, settings, "secret", progress, lambda: False)
    assert len(report.candidates) == 1
    assert FakeBackend.calls.count("_DetailResponse") == 1


@pytest.mark.asyncio
async def test_review_counts_actual_calls_and_preserves_cache(pipeline):
    source, work, settings, progress, encoded = pipeline
    report = await analysis.analyze_video(source, work, settings, "secret", progress, lambda: False)
    review = await analysis.review_export(
        source, report.candidates[0], settings, "secret", work, progress, lambda: False
    )
    assert review["status"] == "passed" and review["model_calls"] == 1
    assert review["total_model_calls"] == 7
    cached = await analysis.review_export(
        source, report.candidates[0], settings, "secret", work, progress, lambda: False
    )
    assert cached["model_calls"] == 0 and cached["total_model_calls"] == 7


@pytest.mark.asyncio
async def test_cancelled_job_does_not_call_model(pipeline):
    source, work, settings, progress, encoded = pipeline
    with pytest.raises(asyncio.CancelledError):
        await analysis.analyze_video(source, work, settings, "secret", progress, lambda: True)
    assert not FakeBackend.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["processing", "rate_limit", "cancel"])
async def test_real_backend_cleans_uploaded_file_on_failure(tmp_path, failure):
    from google.genai import types

    video = tmp_path / "video.mp4"
    video.write_bytes(b"fixture")
    deleted = []
    reserved = []

    async def upload(**kwargs):
        return SimpleNamespace(
            name="files/example", uri="fixture-uri", state="FAILED" if failure == "processing" else "ACTIVE"
        )

    async def delete(**kwargs):
        deleted.append(kwargs["name"])

    async def generate_content(**kwargs):
        assert kwargs["contents"][0].video_metadata.fps == 8
        if failure == "cancel":
            raise asyncio.CancelledError()
        error = RuntimeError("SECRET MUST NOT LEAK")
        error.code = 429
        raise error

    async def get_model(**kwargs):
        return SimpleNamespace(supported_actions=["generateContent"])

    backend = object.__new__(analysis._GeminiBackend)
    backend.types = types
    backend.model = "fixture-model"
    backend._prepared = False
    backend._prepare_lock = asyncio.Lock()
    backend.max_output_tokens = None
    backend.thinking_level = None
    backend.cleanup_warnings = []
    backend.client = SimpleNamespace(
        aio=SimpleNamespace(
            files=SimpleNamespace(upload=upload, delete=delete),
            models=SimpleNamespace(generate_content=generate_content, get=get_model),
        )
    )
    expected = asyncio.CancelledError if failure == "cancel" else analysis.StudioAnalysisError
    with pytest.raises(expected) as error:
        await backend.generate(analysis._ScanResponse, "fixture", video, 8, lambda: reserved.append(1), lambda: False)
    assert "SECRET" not in str(error.value)
    assert deleted == ["files/example"]
    assert len(reserved) == (0 if failure == "processing" else 1)
