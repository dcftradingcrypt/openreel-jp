"""Exercise the installed Gemini SDK at its HTTP boundary, without API charges.

These tests deliberately keep SDK serialization and file upload code real. A
fake high-level generate_content method would hide incompatible request fields
and the non-ASCII filename header regression that this suite covers.
"""

from __future__ import annotations

import asyncio
import importlib
import json
from contextlib import asynccontextmanager

import pytest
from google import genai

from openreel.studio import analysis

_SCHEMA_RESPONSES = [
    (
        analysis._ScanResponse,
        {"window_summary": "動作と結果を確認", "events": [], "warnings": []},
    ),
    (
        analysis._SynthesisResponse,
        {"theme": "ボールの仕掛け", "summary": "準備から結果まで", "priorities": [], "warnings": []},
    ),
    (
        analysis._DetailResponse,
        {
            "title": "仕掛けの完成",
            "reason": "結果まで確認できる",
            "segments": [{"start": 1, "end": 9}],
            "setup": "ボールを置く",
            "action": "ボールが転がる",
            "result": "扉が開く",
            "main_relevance": 0.9,
            "complete": True,
            "confidence": 0.9,
            "evidence": [{"time": 8, "description": "扉が開く", "phase": "result"}],
            "missing_context": [],
            "starts_before_action": True,
            "ends_after_result": True,
            "transitions_coherent": True,
        },
    ),
    (
        analysis._ReviewResponse,
        {
            "status": "passed",
            "reason": "準備と結果が見える",
            "warnings": [],
            "setup_visible": True,
            "action_visible": True,
            "result_visible": True,
            "framing_ok": True,
            "continuity_ok": True,
        },
    ),
]


def _model_response(payload):
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return {
        "candidates": [
            {"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": "STOP"}
        ]
    }


@asynccontextmanager
async def _backend(monkeypatch, handler, http_module="httpx", **backend_options):
    """Keep the production constructor and actual SDK, replace only HTTP I/O."""
    http = importlib.import_module(http_module)
    transport_client = http.AsyncClient(transport=http.MockTransport(handler), trust_env=False)
    original_client = genai.Client

    def create_client(**kwargs):
        kwargs["http_options"].httpx_async_client = transport_client
        return original_client(**kwargs)

    monkeypatch.setattr(genai, "Client", create_client)
    # These existing cases exercise Files API serialization and explicit-model
    # errors. Keep that path selected now that small inputs can travel inline.
    monkeypatch.setattr(analysis._GeminiBackend, "_INLINE_VIDEO_MAX_BYTES", 0)
    backend_options.setdefault("model_recovery", False)
    backend = analysis._GeminiBackend("fixture-key-do-not-use", "gemini-2.5-flash", **backend_options)
    try:
        yield backend
    finally:
        await backend.close()
        backend.client.close()
        await transport_client.aclose()


def _model_metadata(http):
    return http.Response(200, json={
        "name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"],
    })


@pytest.mark.parametrize("http_module", ["httpx", "httpx2"])
@pytest.mark.parametrize(("schema", "payload"), _SCHEMA_RESPONSES, ids=lambda value: getattr(value, "__name__", None))
async def test_real_sdk_sends_all_strict_schemas_as_json_schema(monkeypatch, http_module, schema, payload):
    http = importlib.import_module(http_module)
    requests = []
    reserved = []

    def handle(request):
        requests.append(request)
        if request.method == "GET":
            assert request.url.path == "/v1/models/gemini-2.5-flash"
            return _model_metadata(http)
        assert request.url.path.endswith(":generateContent")
        body = json.loads(request.content)
        config = body["generationConfig"]
        assert config["responseMimeType"] == "application/json"
        assert config["responseJsonSchema"] == schema.model_json_schema()
        assert "responseSchema" not in config
        assert "temperature" not in config
        assert "maxOutputTokens" not in config
        assert "thinkingConfig" not in config
        assert config["responseJsonSchema"]["additionalProperties"] is False
        return http.Response(200, json=_model_response(payload))

    async with _backend(monkeypatch, handle, http_module) as backend:
        result = await backend.generate(schema, "動画の内容を確認", None, 1, lambda: reserved.append(1), lambda: False)
        assert result == schema.model_validate(payload)
        assert backend.operation == "response"
    assert [request.method for request in requests] == ["GET", "POST"]
    assert reserved == [1]


@pytest.mark.parametrize("http_module", ["httpx", "httpx2"])
async def test_real_sdk_uploads_japanese_filename_then_processes_and_deletes(monkeypatch, tmp_path, http_module):
    http = importlib.import_module(http_module)
    video = tmp_path / "動画の見どころ 日本語.mp4"
    video.write_bytes(b"video-fixture")
    requests = []
    reserved = []
    file = {
        "name": "files/fixture",
        "uri": "https://generativelanguage.googleapis.com/v1/files/fixture",
        "mimeType": "video/mp4",
    }

    def handle(request):
        requests.append(request)
        path = request.url.path
        if request.method == "GET" and path == "/v1/models/gemini-2.5-flash":
            return _model_metadata(http)
        if "/upload/" in path and path.endswith("/files"):
            assert "x-goog-upload-file-name" not in request.headers
            assert request.headers["x-goog-upload-header-content-type"] == "video/mp4"
            assert int(request.headers["x-goog-upload-header-content-length"]) == video.stat().st_size
            return http.Response(200, json={}, headers={
                "x-goog-upload-url": "https://generativelanguage.googleapis.com/upload-fixture"
            })
        if path == "/upload-fixture":
            assert request.content == video.read_bytes()
            return http.Response(200, json={"file": {**file, "state": "PROCESSING"}}, headers={
                "x-goog-upload-status": "final"
            })
        if request.method == "GET":
            assert path.endswith("/files/fixture")
            return http.Response(200, json={**file, "state": "ACTIVE"})
        if request.method == "DELETE":
            assert path.endswith("/files/fixture")
            return http.Response(200, json={})
        assert path.endswith(":generateContent")
        body = json.loads(request.content)
        video_part = body["contents"][0]["parts"][0]
        # The SDK uses protobuf's accepted snake_case field spelling here.
        assert video_part["fileData"] == {"file_uri": file["uri"], "mime_type": "video/mp4"}
        assert video_part["videoMetadata"]["fps"] == 8
        assert video_part["mediaProcessing"] == "STATIC"
        return http.Response(200, json=_model_response(_SCHEMA_RESPONSES[0][1]))

    async with _backend(monkeypatch, handle, http_module) as backend:
        result = await backend.generate(
            analysis._ScanResponse, "映像を確認", video, 8, lambda: reserved.append(1), lambda: False
        )
        assert result.window_summary == "動作と結果を確認"
        assert not backend.cleanup_warnings
    assert [request.method for request in requests] == ["GET", "POST", "POST", "GET", "POST", "DELETE"]
    assert reserved == [1]
    # The SDK receives an open stream; the application must close it afterwards.
    video.rename(tmp_path / "uploaded.mp4")


@pytest.mark.parametrize("failure", ["invalid_json", "extra_field", "request_rejected", "cancel"])
async def test_real_sdk_failed_generation_keeps_validation_and_deletes_upload(monkeypatch, tmp_path, failure):
    import httpx

    video = tmp_path / "切り出し.mp4"
    video.write_bytes(b"video-fixture")
    requests = []
    reserved = []
    file = {
        "name": "files/fixture",
        "uri": "https://generativelanguage.googleapis.com/v1/files/fixture",
        "mimeType": "video/mp4",
        "state": "ACTIVE",
    }

    def handle(request):
        requests.append(request)
        path = request.url.path
        if request.method == "GET" and path == "/v1/models/gemini-2.5-flash":
            return _model_metadata(httpx)
        if "/upload/" in path and path.endswith("/files"):
            return httpx.Response(200, json={}, headers={
                "x-goog-upload-url": "https://generativelanguage.googleapis.com/upload-fixture"
            })
        if path == "/upload-fixture":
            return httpx.Response(200, json={"file": file}, headers={"x-goog-upload-status": "final"})
        if request.method == "DELETE":
            return httpx.Response(200, json={})
        assert path.endswith(":generateContent")
        if failure == "cancel":
            raise asyncio.CancelledError()
        if failure == "request_rejected":
            return httpx.Response(400, json={"error": {
                "code": 400, "status": "INVALID_ARGUMENT", "message": "SECRET REQUEST MUST NOT LEAK"
            }})
        payload = "invalid-json" if failure == "invalid_json" else {**_SCHEMA_RESPONSES[0][1], "unexpected": True}
        return httpx.Response(200, json=_model_response(payload))

    async with _backend(monkeypatch, handle) as backend:
        expected = asyncio.CancelledError if failure == "cancel" else analysis.StudioAnalysisError
        with pytest.raises(expected) as caught:
            await backend.generate(
                analysis._ScanResponse, "映像を確認", video, 1, lambda: reserved.append(1), lambda: False
            )
        assert "SECRET" not in str(caught.value)
        if failure in ("invalid_json", "extra_field"):
            assert "回答形式" in str(caught.value)
        if failure == "request_rejected":
            assert caught.value.diagnostic["operation"] == "generate"
            assert "SECRET" not in json.dumps(caught.value.diagnostic)
        assert not backend.cleanup_warnings
    assert [request.method for request in requests] == ["GET", "POST", "POST", "POST", "DELETE"]
    assert reserved == [1]
    video.rename(tmp_path / "closed.mp4")


@pytest.mark.parametrize("failure", ["missing", "unsupported", "timeout"])
async def test_model_preparation_fails_before_video_work_and_reserving_budget(monkeypatch, tmp_path, failure):
    import httpx

    from openreel.studio.models import StudioSettings

    requests = []
    video_work = []

    async def handle(request):
        requests.append(request)
        assert request.method == "GET" and request.url.path == "/v1/models/gemini-2.5-flash"
        if failure == "timeout":
            await asyncio.Event().wait()
        if failure == "missing":
            return httpx.Response(404, json={"error": {"code": 404, "status": "NOT_FOUND", "message": "private"}})
        return httpx.Response(200, json={
            "name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["embedContent"],
        })

    async def progress(*args):
        pass

    async def video_factory():
        video_work.append(True)
        raise AssertionError("video must not be prepared for an unavailable model")

    monkeypatch.setattr(analysis, "_GEMINI_MODEL_TIMEOUT", 0.01 if failure == "timeout" else 30)
    async with _backend(monkeypatch, handle) as backend:
        session = analysis._Session(
            tmp_path, "metadata-first", StudioSettings(), "fixture", progress, lambda: False,
            backend_factory=lambda settings, directory: backend,
        )
        with pytest.raises(analysis.StudioAnalysisError) as caught:
            await session.request("scan", analysis._ScanResponse, "fixture", video_factory, 1, "確認中", 0)
        assert caught.value.diagnostic["operation"] == "model_check"
        expected = {"missing": "GEMINI_MODEL_LOOKUP_FAILED", "unsupported": "GEMINI_MODEL_UNSUPPORTED",
                    "timeout": "GEMINI_TIMEOUT"}[failure]
        assert caught.value.diagnostic["code"] == expected
        assert session.budget.count == 0
    assert not video_work and len(requests) == 1


async def test_cached_analysis_does_not_recheck_model_or_upload_video(monkeypatch, tmp_path):
    import httpx

    from openreel.studio.models import StudioSettings

    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(404, json={"error": {"status": "NOT_FOUND"}})

    async def progress(*args):
        pass

    async def video_factory():
        raise AssertionError("cached result must not prepare a video")

    async with _backend(monkeypatch, handle) as backend:
        session = analysis._Session(
            tmp_path, "same-model", StudioSettings(), "fixture", progress, lambda: False,
            backend_factory=lambda settings, directory: backend,
        )
        cache = session.cache_dir / f"scan-{analysis._digest('fixture')[:20]}.json"
        cache.write_text(json.dumps({"result": _SCHEMA_RESPONSES[0][1]}))
        response, reused = await session.request(
            "scan", analysis._ScanResponse, "fixture", video_factory, 1, "確認中", 0,
        )
        assert reused and response.window_summary == "動作と結果を確認"
        assert session.budget.count == 0
    assert not requests


async def test_prepare_is_idempotent_pins_api_and_does_not_override_normal_output_budget(monkeypatch):
    import httpx

    requests = []
    reserved = []
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.setenv("GOOGLE_GENAI_API_VERSION", "v1beta")

    def handle(request):
        requests.append(request)
        assert request.url.host == "generativelanguage.googleapis.com"
        assert request.url.path.startswith("/v1/")
        if request.method == "GET":
            return _model_metadata(httpx)
        config = json.loads(request.content)["generationConfig"]
        assert "maxOutputTokens" not in config
        assert "thinkingConfig" not in config
        return httpx.Response(200, json=_model_response(_SCHEMA_RESPONSES[0][1]))

    async with _backend(monkeypatch, handle) as backend:
        await asyncio.gather(backend.prepare(), backend.prepare())
        await backend.generate(analysis._ScanResponse, "fixture", None, 1, lambda: reserved.append(1), lambda: False)
        await backend.generate(analysis._ScanResponse, "fixture", None, 1, lambda: reserved.append(1), lambda: False)
    assert [request.method for request in requests] == ["GET", "POST", "POST"]
    assert reserved == [1, 1]


@pytest.mark.parametrize("probe", ["file_missing", "model_missing", "both_available", "reads_fail", "reads_timeout"])
async def test_generation_404_checks_metadata_before_cleanup_with_bounded_file_retry(monkeypatch, tmp_path, probe):
    import httpx

    video = tmp_path / "動画.mp4"
    video.write_bytes(b"video-fixture")
    requests = []
    reserved = []
    generated = False
    file = {"name": "files/fixture", "uri": "https://generativelanguage.googleapis.com/v1/files/fixture",
            "mimeType": "video/mp4", "state": "ACTIVE"}
    private = "private-api-key-and-video-info"

    async def handle(request):
        nonlocal generated
        requests.append(request)
        path = request.url.path
        if generated and request.method == "GET":
            if probe == "reads_timeout":
                await asyncio.Event().wait()
            if probe == "reads_fail":
                raise httpx.ConnectError(private)
            missing = (probe == "file_missing" and "/files/" in path) or (
                probe == "model_missing" and "/models/" in path
            )
            if missing:
                return httpx.Response(404, json={"error": {"code": 404, "status": "NOT_FOUND", "message": private}})
        if request.method == "GET" and "/models/" in path:
            return _model_metadata(httpx)
        if request.method == "GET" and "/files/" in path:
            return httpx.Response(200, json=file)
        if "/upload/" in path:
            return httpx.Response(200, json={}, headers={"x-goog-upload-url": "https://generativelanguage.googleapis.com/upload-fixture"})
        if path == "/upload-fixture":
            return httpx.Response(200, json={"file": file}, headers={"x-goog-upload-status": "final"})
        if request.method == "DELETE":
            return httpx.Response(200, json={})
        assert path.endswith(":generateContent")
        generated = True
        return httpx.Response(404, json={"error": {
            "code": 404, "status": "NOT_FOUND", "message": "Requested entity was not found. " + private,
        }})

    monkeypatch.setattr(analysis, "_GEMINI_PROBE_TIMEOUT", 0.01 if probe == "reads_timeout" else 10)
    async with _backend(monkeypatch, handle) as backend:
        with pytest.raises(analysis.StudioAnalysisError) as caught:
            await backend.generate(
                analysis._ScanResponse, "fixture", video, 1, lambda: reserved.append(1), lambda: False,
            )
        diagnostic = caught.value.diagnostic
        assert diagnostic["http_status"] == 404 and diagnostic["operation"] == "generate"
        assert private not in str(caught.value) + json.dumps(diagnostic)
        # Separate metadata reads do not prove the target of the original 404.
        assert diagnostic["resource_kind"] == "unknown"
        if probe == "file_missing":
            assert diagnostic["file_check"] == "not_found" and diagnostic["model_check"] == "available"
        if probe == "model_missing":
            assert diagnostic["model_check"] == "not_found" and diagnostic["file_check"] == "available"
        if probe == "both_available":
            assert diagnostic["model_check"] == diagnostic["file_check"] == "available"
            assert "特定できていません" in str(caught.value)
        if probe.startswith("reads_"):
            assert diagnostic["model_check"] == diagnostic["file_check"] == "failed"
        assert not backend.cleanup_warnings and backend._prepared is False
    assert requests[-1].method == "DELETE"
    attempts = 2 if probe == "file_missing" else 1
    assert sum(request.url.path.endswith(":generateContent") for request in requests) == attempts
    assert sum(request.method == "GET" for request in requests) == 3 * attempts
    assert reserved == [1] * attempts


@pytest.mark.parametrize("has_json", [False, True])
@pytest.mark.parametrize("finish_reason", ["MAX_TOKENS", "CONTINUATION"])
async def test_incomplete_response_is_never_accepted_or_automatically_continued(monkeypatch, has_json, finish_reason):
    import httpx

    reserved = []
    requests = []

    def handle(request):
        requests.append(request)
        if request.method == "GET":
            return _model_metadata(httpx)
        assert sum(item.method == "POST" for item in requests) == 1
        response = _model_response(_SCHEMA_RESPONSES[0][1] if has_json else "")
        response["candidates"][0]["finishReason"] = finish_reason
        if finish_reason == "CONTINUATION":
            response["continuationToken"] = "must-not-follow-without-new-reservation"
        return httpx.Response(200, json=response)

    async with _backend(monkeypatch, handle) as backend:
        with pytest.raises(analysis.StudioAnalysisError) as caught:
            await backend.generate(
                analysis._ScanResponse, "fixture", None, 1, lambda: reserved.append(1), lambda: False,
            )
        expected = "GEMINI_OUTPUT_LIMIT" if finish_reason == "MAX_TOKENS" else "GEMINI_RESPONSE_INCOMPLETE"
        assert caught.value.diagnostic["code"] == expected
        assert caught.value.diagnostic["finish_reason"] == finish_reason
        assert caught.value.diagnostic["operation"] == "response"
        assert "解析結果を確定できません" in str(caught.value)
    assert reserved == [1]
    assert [request.method for request in requests] == ["GET", "POST"]
