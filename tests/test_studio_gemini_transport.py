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
async def _backend(monkeypatch, handler, http_module="httpx"):
    """Keep the production constructor and actual SDK, replace only HTTP I/O."""
    http = importlib.import_module(http_module)
    transport_client = http.AsyncClient(transport=http.MockTransport(handler), trust_env=False)
    original_client = genai.Client

    def create_client(**kwargs):
        kwargs["http_options"].httpx_async_client = transport_client
        return original_client(**kwargs)

    monkeypatch.setattr(genai, "Client", create_client)
    backend = analysis._GeminiBackend("fixture-key-do-not-use", "gemini-2.5-flash")
    try:
        yield backend
    finally:
        await backend.close()
        backend.client.close()
        await transport_client.aclose()


@pytest.mark.parametrize("http_module", ["httpx", "httpx2"])
@pytest.mark.parametrize(("schema", "payload"), _SCHEMA_RESPONSES, ids=lambda value: getattr(value, "__name__", None))
async def test_real_sdk_sends_all_strict_schemas_as_json_schema(monkeypatch, http_module, schema, payload):
    http = importlib.import_module(http_module)
    requests = []
    reserved = []

    def handle(request):
        requests.append(request)
        assert request.url.path.endswith(":generateContent")
        body = json.loads(request.content)
        config = body["generationConfig"]
        assert config["responseMimeType"] == "application/json"
        assert config["responseJsonSchema"] == schema.model_json_schema()
        assert "responseSchema" not in config
        assert "temperature" not in config
        assert config["responseJsonSchema"]["additionalProperties"] is False
        return http.Response(200, json=_model_response(payload))

    async with _backend(monkeypatch, handle, http_module) as backend:
        result = await backend.generate(schema, "動画の内容を確認", None, 1, lambda: reserved.append(1), lambda: False)
        assert result == schema.model_validate(payload)
        assert backend.operation == "response"
    assert len(requests) == 1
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
        return http.Response(200, json=_model_response(_SCHEMA_RESPONSES[0][1]))

    async with _backend(monkeypatch, handle, http_module) as backend:
        result = await backend.generate(
            analysis._ScanResponse, "映像を確認", video, 8, lambda: reserved.append(1), lambda: False
        )
        assert result.window_summary == "動作と結果を確認"
        assert not backend.cleanup_warnings
    assert [request.method for request in requests] == ["POST", "POST", "GET", "POST", "DELETE"]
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
    assert [request.method for request in requests] == ["POST", "POST", "POST", "DELETE"]
    assert reserved == [1]
    video.rename(tmp_path / "closed.mp4")
