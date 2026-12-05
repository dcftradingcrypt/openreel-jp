"""HTTP-to-FFmpeg-to-real-SDK regression for the reported 404 and recovery.

Only Google's HTTP replies are simulated. This is not live-account validation
and does not assess whether an AI understands the sample's actual content.
"""

from __future__ import annotations

import json
import subprocess

import httpx
import pytest
from google import genai

from openreel.studio import analysis
from openreel.studio.app import create_app
from openreel.studio.gemini_catalog import DEFAULT_GEMINI_MODEL


@pytest.mark.parametrize("failed_stage", ["_ScanResponse", "_SynthesisResponse"])
async def test_gemini_404_recovers_same_job_then_all_four_analysis_stages_and_real_export(
    tmp_path, monkeypatch, failed_stage,
):
    key = "private-fixture-key-never-send"
    source = tmp_path / "無音の動作 元動画.mp4"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
        "-i", "testsrc2=size=160x90:rate=4:duration=12", "-an", "-c:v", "libx264",
        "-threads", "1", "-pix_fmt", "yuv420p", str(source),
    ], check=True, timeout=30)
    real_client = genai.Client
    clients = []
    files = {}
    generations = []
    metadata_models = []
    uploaded = []

    def catalog_model(model):
        return {"name": "models/" + model, "displayName": model, "supportedGenerationMethods": ["generateContent"]}

    def provider(request):
        path = request.url.path
        if request.method == "GET" and path == "/v1/models":
            return httpx.Response(200, json={"models": [
                catalog_model("gemini-2.5-flash"), catalog_model("gemini-3.8-flash-tts"),
                catalog_model(DEFAULT_GEMINI_MODEL),
            ]})
        if request.method == "GET" and "/models/" in path:
            model = path.split("/models/", 1)[1]
            metadata_models.append(model)
            return httpx.Response(200, json=catalog_model(model))
        if "/upload/" in path and path.endswith("/files"):
            identifier = "fixture-" + str(len(files))
            files[identifier] = {
                "name": "files/" + identifier,
                "uri": "https://generativelanguage.googleapis.com/v1/files/" + identifier,
                "mimeType": "video/mp4", "state": "ACTIVE",
            }
            return httpx.Response(200, json={}, headers={
                "x-goog-upload-url": "https://generativelanguage.googleapis.com/test-upload/" + identifier,
            })
        if path.startswith("/test-upload/"):
            uploaded.append(request.content)
            assert request.content[4:8] == b"ftyp"
            return httpx.Response(200, json={"file": files[path.split("/")[-1]]}, headers={
                "x-goog-upload-status": "final",
            })
        if "/files/" in path:
            if request.method == "DELETE":
                return httpx.Response(200, json={})
            return httpx.Response(200, json=files[path.split("/")[-1]])
        assert path.endswith(":generateContent"), (request.method, path)
        model = path.split("/models/", 1)[1].split(":", 1)[0]
        body = json.loads(request.content)
        schema = body["generationConfig"]["responseJsonSchema"]
        title = schema["title"]
        assert "responseSchema" not in body["generationConfig"]
        generations.append((model, title))
        if model == "gemini-2.5-flash" and title == failed_stage:
            # Metadata exists, but generation is unavailable for this account.
            return httpx.Response(404, json={"error": {
                "code": 404, "status": "NOT_FOUND",
                "message": "models/gemini-2.5-flash is not found or is not supported for generateContent " + key,
            }})
        if title == "_ScanResponse":
            result = {"window_summary": "準備から動作と結果まで", "warnings": [], "events": [{
                "local_start": 1, "local_end": 10, "title": "仕掛けの完成",
                "setup": "ボールを置く", "action": "転がる", "result": "扉が開く",
                "confidence": 0.95, "boundary_warning": "",
            }]}
        elif title == "_SynthesisResponse":
            result = {"theme": "仕掛けが動く", "summary": "準備から結果まで", "warnings": [], "priorities": [{
                "event_ids": ["event-00000-000"], "title": "仕掛けの完成",
                "reason": "主題に沿って結果まで見える", "main_relevance": 0.95,
            }]}
        elif title == "_DetailResponse":
            result = {
                "title": "準備から仕掛けの完成まで", "reason": "結果までつながる",
                "segments": [{"start": 1, "end": 11}], "setup": "ボールを置く",
                "action": "転がる", "result": "扉が開く", "main_relevance": 0.95,
                "complete": True, "confidence": 0.95,
                "evidence": [
                    {"time": 1.5, "description": "準備", "phase": "setup"},
                    {"time": 5, "description": "動作", "phase": "action"},
                    {"time": 10.5, "description": "結果", "phase": "result"},
                ],
                "missing_context": [], "starts_before_action": True,
                "ends_after_result": True, "transitions_coherent": True,
            }
        elif title == "_ReviewResponse":
            result = {
                "status": "passed", "reason": "準備・動作・結果を確認", "warnings": [],
                "setup_visible": True, "action_visible": True, "result_visible": True,
                "framing_ok": True, "continuity_ok": True,
            }
        else:
            raise AssertionError(title)
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{
            "text": json.dumps(result, ensure_ascii=False),
        }]}, "finishReason": "STOP"}]})

    def build_client(**kwargs):
        transport = httpx.AsyncClient(transport=httpx.MockTransport(provider), trust_env=False)
        kwargs["http_options"].httpx_async_client = transport
        client = real_client(**kwargs)
        clients.append((client, transport))
        return client

    monkeypatch.setattr(genai, "Client", build_client)
    # This existing workflow checks explicit model replacement and the Files
    # transport. Automatic recovery and inline input are separate choices.
    monkeypatch.setattr(analysis._GeminiBackend, "_INLINE_VIDEO_MAX_BYTES", 0)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    app = create_app(tmp_path / "data")
    manager = app.state.manager
    try:
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8765",
            ) as client:
                assert (await client.post("/api/connection", json={"api_key": key})).status_code == 200
                models = (await client.get("/api/models?provider=gemini")).json()
                assert models["recommended_model"] == DEFAULT_GEMINI_MODEL
                assert [item["id"] for item in models["models"]] == [DEFAULT_GEMINI_MODEL]
                response = await client.post("/api/jobs", json={
                    "input_path": str(source), "settings": {
                        "provider": "gemini", "model": "gemini-2.5-flash", "gemini_model_recovery": False,
                        "min_seconds": 8,
                        "max_seconds": 15, "max_clips": 1, "scan_fps": 1, "detail_fps": 4,
                    },
                })
                assert response.status_code == 201, response.text
                job_id = response.json()["id"]
                await manager.tasks[job_id]
                failed = (await client.get(f"/api/jobs/{job_id}")).json()
                assert failed["status"] == "failed"
                assert failed["error_details"]["http_status"] == 404
                assert failed["error_details"]["resource_kind"] == "model"
                assert failed["error_details"]["model_check"] == "available"
                assert failed["error_details"]["file_check"] == (
                    "available" if failed_stage == "_ScanResponse" else "not_applicable"
                )
                assert key not in json.dumps(failed, ensure_ascii=False)
                resumed = await client.post(f"/api/jobs/{job_id}/resume", json={"model": DEFAULT_GEMINI_MODEL})
                assert resumed.status_code == 200, resumed.text
                assert resumed.json()["id"] == job_id and resumed.json()["source"] == str(source.resolve())
                await manager.tasks[job_id]
                ready = (await client.get(f"/api/jobs/{job_id}")).json()
                assert ready["status"] == "ready", ready
                candidate = ready["report"]["candidates"][0]
                assert candidate["status"] == "accepted" and candidate["selected"]
                rendered = await client.post(f"/api/jobs/{job_id}/render", json={"candidate_ids": [candidate["id"]]})
                assert rendered.status_code == 200, rendered.text
                await manager.tasks[job_id]
                finished = (await client.get(f"/api/jobs/{job_id}")).json()
                assert finished["status"] == "completed", finished
                result = finished["exports"][candidate["id"]]
                assert result["review"]["status"] == "passed"
                exported = await client.get(result["url"])
                assert exported.status_code == 200 and exported.content[4:8] == b"ftyp"
                usage = json.loads((manager.store.job_dir(job_id) / "analysis/model-usage.json").read_text())
                assert usage["model_calls"] == (5 if failed_stage == "_ScanResponse" else 6)
                assert len(manager.store.all()) == 1
                assert [schema for model, schema in generations if model == DEFAULT_GEMINI_MODEL] == [
                    "_ScanResponse", "_SynthesisResponse", "_DetailResponse", "_ReviewResponse",
                ]
                assert len(uploaded) == 4  # Failed old scan, new scan/detail, final exported video.
    finally:
        for client, transport in clients:
            await client.aio.aclose()
            client.close()
            await transport.aclose()
