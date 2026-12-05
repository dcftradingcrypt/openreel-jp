"""Real sample media and SDK requests; transport replies are deterministic.

These tests do not claim a real Gemini account or the user's full job passed.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from google import genai

from openreel.studio import connection_check, media
from openreel.studio.connection_check import GeminiConnectionCheck
from openreel.studio.gemini_catalog import DEFAULT_GEMINI_MODEL

KEY = "fixture-private-key-never-send"


def install_transport(monkeypatch, handler):
    real_client = genai.Client
    clients = []

    def client(**kwargs):
        transport = httpx.AsyncClient(transport=httpx.MockTransport(handler), trust_env=False)
        kwargs["http_options"].httpx_async_client = transport
        result = real_client(**kwargs)
        clients.append((result, transport))
        return result

    monkeypatch.setattr(genai, "Client", client)
    return clients


async def close_clients(clients):
    for client, transport in clients:
        await client.aio.aclose()
        client.close()
        await transport.aclose()


async def test_real_sample_is_two_seconds_silent_and_playable(tmp_path):
    sample = tmp_path / "sample.mp4"
    await connection_check.create_sample(sample)
    info = await media.probe(sample)
    assert info.duration == pytest.approx(2, abs=0.03)
    assert (info.width, info.height, info.has_audio) == (320, 180, False)


@pytest.mark.parametrize("model", [DEFAULT_GEMINI_MODEL, "gemini-2.5-flash", "gemini-unknown-saved-model"])
async def test_short_video_check_uses_real_sdk_once_binds_key_model_and_does_not_claim_full_job(
    monkeypatch, tmp_path, model,
):
    requests = []
    uploaded = bytearray()

    def respond(request):
        requests.append(request)
        path = request.url.path
        if request.method == "GET" and "/models/" in path:
            return httpx.Response(200, json={
                "name": "models/" + model,
                "supportedGenerationMethods": ["generateContent"],
            })
        if "/upload/" in path and path.endswith("/files"):
            return httpx.Response(200, json={}, headers={
                "x-goog-upload-url": "https://generativelanguage.googleapis.com/upload-sample",
            })
        if path == "/upload-sample":
            uploaded.extend(request.content)
            return httpx.Response(200, json={"file": {
                "name": "files/check", "uri": "https://generativelanguage.googleapis.com/v1/files/check",
                "state": "ACTIVE", "mimeType": "video/mp4",
            }}, headers={"x-goog-upload-status": "final"})
        if request.method == "DELETE":
            return httpx.Response(200, json={})
        assert path.endswith(":generateContent")
        body = json.loads(request.content)
        assert body["generationConfig"]["maxOutputTokens"] == 4096
        if model == DEFAULT_GEMINI_MODEL:
            thinking = body["generationConfig"]["thinkingConfig"]
            assert thinking.get("thinkingLevel", thinking.get("thinking_level")) == "LOW"
        else:
            # Legacy 2.5 rejects thinkingLevel; unknown IDs have no proven support.
            assert "thinkingConfig" not in body["generationConfig"]
        assert "responseJsonSchema" in body["generationConfig"]
        assert body["contents"][0]["parts"][0]["videoMetadata"]["fps"] == 1
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{
            "text": json.dumps({"window_summary": "色と図形が動く", "events": [], "warnings": []}),
        }]}, "finishReason": "STOP"}]})

    clients = install_transport(monkeypatch, respond)
    checker = GeminiConnectionCheck(tmp_path)
    try:
        started = checker.start(KEY, model)
        assert started["status"] == "running" and started["model_calls"] == 0
        assert KEY not in json.dumps(started)
        with pytest.raises(ValueError, match="実行中"):
            checker.start(KEY, model)
        await checker.task
        result = checker.status(KEY, model)
        assert result["status"] == "passed", result
        assert result["model_calls"] == 1 and result["max_model_calls"] == 1
        assert result["scope"] == "sample_video" and result["full_job_verified"] is False
        assert result["checked_at"] and result["finished_at"]
        assert result["checks"]["video_request"] and result["checks"]["structured_response"]
        assert not result["active"]
        assert checker.status("different-key", model)["status"] == "idle"
        assert checker.status(KEY, "gemini-3.5-flash-lite")["status"] == "idle"
        assert KEY not in json.dumps(result, ensure_ascii=False)
        assert not list(tmp_path.rglob("*.json")) and not list(tmp_path.rglob("*.mp4"))
        assert bytes(uploaded)[4:8] == b"ftyp"
        assert sum(request.url.path.endswith(":generateContent") for request in requests) == 1
        assert sum(request.method == "DELETE" for request in requests) == 1
        await checker.cancel()
        assert checker.status(KEY, model)["status"] == "idle"
    finally:
        await checker.close()
        await close_clients(clients)


async def test_invalid_model_fails_before_any_sample_creation_or_upload(monkeypatch, tmp_path):
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(404, json={"error": {
            "code": 404, "status": "NOT_FOUND", "message": "models/test not found " + KEY,
        }})

    async def forbidden_sample(path):
        pytest.fail("An unavailable model should fail before creating a video")

    clients = install_transport(monkeypatch, respond)
    monkeypatch.setattr(connection_check, "create_sample", forbidden_sample)
    checker = GeminiConnectionCheck(tmp_path)
    try:
        checker.start(KEY, DEFAULT_GEMINI_MODEL)
        await checker.task
        result = checker.status(KEY, DEFAULT_GEMINI_MODEL)
        assert result["status"] == "failed"
        assert result["model_calls"] == 0
        assert result["error_details"]["operation"] == "model_check"
        assert KEY not in json.dumps(result)
        assert len(requests) == 1 and requests[0].method == "GET"
    finally:
        await checker.close()
        await close_clients(clients)


async def test_cancel_before_task_first_turn_does_not_remain_running(monkeypatch, tmp_path):
    def forbidden_backend(*args, **kwargs):
        pytest.fail("A cancelled, not-yet-started check must not create a client")

    monkeypatch.setattr(connection_check, "_GeminiBackend", forbidden_backend)
    checker = GeminiConnectionCheck(tmp_path)
    checker.start(KEY, DEFAULT_GEMINI_MODEL)
    result = await checker.cancel()
    assert result["status"] == "cancelled" and not result["active"]
    assert checker.status(KEY, DEFAULT_GEMINI_MODEL)["status"] == "cancelled"


async def test_cancel_during_generation_preserves_count_and_runs_cleanup(monkeypatch, tmp_path):
    entered = asyncio.Event()
    closed = asyncio.Event()

    class WaitingBackend:
        operation = "generate"
        cleanup_warnings = []

        def __init__(self, *args, **kwargs):
            pass

        async def prepare(self):
            pass

        async def generate(self, schema, prompt, video, fps, reserve, cancelled):
            reserve()
            entered.set()
            await asyncio.Event().wait()

        async def close(self):
            closed.set()

    async def sample(path: Path):
        path.parent.mkdir(parents=True)
        path.write_bytes(b"fixture")

    monkeypatch.setattr(connection_check, "_GeminiBackend", WaitingBackend)
    monkeypatch.setattr(connection_check, "create_sample", sample)
    checker = GeminiConnectionCheck(tmp_path)
    checker.start(KEY, DEFAULT_GEMINI_MODEL)
    await entered.wait()
    other = checker.status(KEY, "gemini-3.5-flash-lite")
    assert other["status"] == "idle" and other["active"] and other["active_model"] == DEFAULT_GEMINI_MODEL
    result = await checker.cancel()
    assert result["status"] == "cancelled" and result["model_calls"] == 1
    assert closed.is_set() and not list(tmp_path.rglob("*.mp4"))


async def test_model_list_read_alone_cannot_mark_sample_check_passed(tmp_path):
    checker = GeminiConnectionCheck(tmp_path)
    assert checker.status(KEY, DEFAULT_GEMINI_MODEL)["status"] == "idle"
    assert checker.status(KEY, DEFAULT_GEMINI_MODEL)["checked_at"] is None


async def test_concurrent_cancel_requests_wait_for_cleanup_once(monkeypatch, tmp_path):
    generating = asyncio.Event()
    closing = asyncio.Event()
    allow_close = asyncio.Event()
    close_count = []

    class Backend:
        operation = "generate"
        cleanup_warnings = []

        def __init__(self, *args, **kwargs):
            pass

        async def prepare(self):
            pass

        async def generate(self, schema, prompt, video, fps, reserve, cancelled):
            reserve()
            generating.set()
            await asyncio.Event().wait()

        async def close(self):
            close_count.append(1)
            closing.set()
            await allow_close.wait()

    async def sample(path):
        path.parent.mkdir(parents=True)
        path.write_bytes(b"fixture")

    monkeypatch.setattr(connection_check, "_GeminiBackend", Backend)
    monkeypatch.setattr(connection_check, "create_sample", sample)
    checker = GeminiConnectionCheck(tmp_path)
    checker.start(KEY, DEFAULT_GEMINI_MODEL)
    await asyncio.wait_for(generating.wait(), 2)
    first = asyncio.create_task(checker.cancel())
    await asyncio.wait_for(closing.wait(), 2)
    second = asyncio.create_task(checker.cancel())
    await asyncio.sleep(0)
    allow_close.set()
    results = await asyncio.wait_for(asyncio.gather(first, second), 2)
    assert all(result["status"] == "cancelled" and not result["active"] for result in results)
    assert close_count == [1]
    assert not list(tmp_path.rglob("*.mp4"))
