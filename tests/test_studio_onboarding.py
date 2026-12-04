"""First-use HTTP flows, including real export without an AI account."""

from __future__ import annotations

import asyncio
import json
import subprocess
from email.header import Header

import httpx
import pytest

from openreel.studio.app import create_app
from openreel.studio.models import StudioSettings


@pytest.fixture
async def local_editor(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    app = create_app(tmp_path / "日本語の保存先")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8765"
    ) as client:
        yield app, client
    await app.state.media_setup.close()
    await app.state.manager.shutdown()


@pytest.fixture
def short_video(tmp_path):
    video = tmp_path / "初めての動画.mp4"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
        "-i", "testsrc2=size=160x90:rate=8:duration=3", "-an", "-c:v", "libx264",
        "-threads", "1", "-pix_fmt", "yuv420p", str(video),
    ], check=True, timeout=30)
    return video


async def test_manual_upload_edit_export_and_restart_without_credentials(local_editor, short_video, monkeypatch):
    app, client = local_editor
    manager = app.state.manager

    async def forbidden_ai(*args, **kwargs):
        pytest.fail("Manual editing must not call an AI provider")

    from openreel.studio import analysis

    monkeypatch.setattr(analysis, "analyze_video", forbidden_ai)
    monkeypatch.setattr(analysis, "review_export", forbidden_ai)
    state = (await client.get("/api/system")).json()
    assert state["providers"]["manual"]["available"]
    assert not state["providers"]["gemini"]["configured"]
    assert not state["providers"]["chatgpt"]["configured"]
    uploaded = await client.post("/api/uploads", files={"file": (short_video.name, short_video.read_bytes())})
    assert uploaded.status_code == 200, uploaded.text
    created = await client.post("/api/jobs", json={
        "source_id": uploaded.json()["source_id"],
        "settings": {"provider": "manual", "review_export": False, "min_seconds": 0.5, "max_seconds": 3},
        "manual_segments": [{"start": 0.2, "end": 1.2}, {"start": 1.8, "end": 2.8}],
    })
    assert created.status_code == 201, created.text
    identifier = created.json()["id"]
    await manager.tasks[identifier]
    job = manager.store.get(identifier)
    assert job["status"] == "ready", job
    assert job["report"]["model_calls"] == 0
    candidate = job["report"]["candidates"][0]
    assert candidate["status"] == "needs_review" and not candidate["complete"]
    edited = await client.patch(f"/api/jobs/{identifier}/candidates/manual-1", json={
        "segments": [{"start": 0.1, "end": 2.6}], "title": "動きの始まりから結果まで",
    })
    assert edited.status_code == 200
    result = await client.post(f"/api/jobs/{identifier}/render", json={"candidate_ids": ["manual-1"]})
    assert result.status_code == 200, result.text
    await manager.tasks[identifier]
    job = manager.store.get(identifier)
    assert job["status"] == "completed", job
    assert job["exports"]["manual-1"]["review"]["status"] == "not_run"
    downloaded = await client.get(f"/api/jobs/{identifier}/clips/manual-1?download=true")
    assert downloaded.status_code == 200 and len(downloaded.content) > 1000
    from openreel.studio.jobs import JobManager

    restarted = JobManager(manager.store.root)
    try:
        saved = restarted.store.get(identifier)
        assert saved["status"] == "completed"
        assert saved["report"]["candidates"][0]["title"] == "動きの始まりから結果まで"
        assert not restarted.api_key
    finally:
        await restarted.shutdown()


async def test_windows_http_clients_can_upload_encoded_japanese_filenames(local_editor, short_video):
    app, client = local_editor
    encoded = Header("無音の動き.mp4", "utf-8").encode()
    response = await client.post("/api/uploads", files={"file": (encoded, short_video.read_bytes())})
    assert response.status_code == 200, response.text
    assert response.json()["name"] == "無音の動き.mp4"
    assert response.json()["media"]["has_audio"] is False
    unsafe = Header("..\\..\\危険.mp4", "utf-8").encode()
    response = await client.post("/api/uploads", files={"file": (unsafe, short_video.read_bytes())})
    assert response.status_code == 200
    assert response.json()["name"] == "危険.mp4"
    assert all(path.is_relative_to(app.state.manager.store.uploads_root) for path in (
        app.state.manager.store.uploads_root.rglob("*.mp4")
    ))


@pytest.mark.parametrize("segments", [None, [], [{"start": 1, "end": 2}, {"start": 0.5, "end": 1.5}]])
async def test_manual_invalid_ranges_do_not_create_a_job(local_editor, short_video, segments):
    app, client = local_editor
    body = {"input_path": str(short_video), "settings": {
        "provider": "manual", "review_export": False, "min_seconds": 0.5, "max_seconds": 3,
    }}
    if segments is not None:
        body["manual_segments"] = segments
    result = await client.post("/api/jobs", json=body)
    assert result.status_code in {400, 422}
    assert app.state.manager.store.all() == []


async def test_manual_out_of_bounds_keeps_actionable_failure(local_editor, short_video):
    app, client = local_editor
    response = await client.post("/api/jobs", json={
        "input_path": str(short_video),
        "settings": {"provider": "manual", "review_export": False, "min_seconds": 0.5, "max_seconds": 3},
        "manual_segments": [{"start": 2, "end": 4}],
    })
    identifier = response.json()["id"]
    await app.state.manager.tasks[identifier]
    job = app.state.manager.store.get(identifier)
    assert job["status"] == "failed" and "元動画の長さ" in job["error"]


async def test_oauth_callback_rejects_cross_site_mutation_but_allows_validated_return(local_editor, monkeypatch):
    app, client = local_editor
    result = await client.post("/api/chatgpt/login", headers={"origin": "https://foreign.example"})
    assert result.status_code == 403
    result = await client.post("/api/chatgpt/login")
    assert result.status_code == 200
    assert result.json()["authorization_url"].startswith("https://auth.openai.com/")
    status = await client.get("/api/chatgpt/status")
    assert status.json()["pending"]
    assert not status.json()["configured"]
    returned = await client.get(
        "/auth/callback?code=private-code&state=wrong&client_id=test-client",
        headers={"sec-fetch-site": "cross-site"},
    )
    assert returned.status_code == 400
    assert "private-code" not in returned.text
    assert "no-store" in returned.headers["cache-control"]
    assert "接続を完了できませんでした" in returned.text
    await client.delete("/api/chatgpt/login")


@pytest.mark.parametrize("configured,error", [(False, "許可が必要です"), (True, "今回は中止しました")])
async def test_callback_never_claims_cancelled_or_identity_only_login_succeeded(
    local_editor, monkeypatch, configured, error,
):
    app, client = local_editor

    async def incomplete(**kwargs):
        return {"configured": configured, "message": error, "error": error}

    monkeypatch.setattr(app.state.manager.chatgpt_auth, "complete_callback", incomplete)
    response = await client.get("/auth/callback?state=test")
    assert response.status_code == 400
    assert "接続ができました" not in response.text


async def test_chatgpt_no_login_does_not_queue_work_or_fall_back_to_gemini(local_editor, short_video):
    app, client = local_editor
    app.state.manager.api_key = "available-but-must-not-fall-back"
    response = await client.post("/api/jobs", json={
        "input_path": str(short_video),
        "settings": {"provider": "chatgpt", "model": "gpt-test", "mode": "visual"},
    })
    assert response.status_code == 400
    assert app.state.manager.store.all() == []


async def test_manual_still_works_when_chatgpt_registration_is_damaged(local_editor):
    app, client = local_editor
    auth = app.state.manager.chatgpt_auth
    auth.directory.mkdir(parents=True, exist_ok=True)
    auth.metadata_path.write_text("broken", encoding="utf-8")
    response = await client.get("/api/system")
    assert response.status_code == 200
    assert response.json()["providers"]["manual"]["available"]
    assert response.json()["providers"]["chatgpt"]["error"]


async def test_provider_factory_passes_only_selected_provider(local_editor, monkeypatch, short_video):
    app, client = local_editor
    from openreel.studio import analysis
    from openreel.studio.models import AnalysisReport

    async def token():
        return "fixture-token"

    async def analyze(**kwargs):
        backend = kwargs["backend_factory"](kwargs["settings"], kwargs["work_dir"])
        assert type(backend).__name__ == "ChatGPTBackend"
        await backend.close()
        return AnalysisReport(theme="fixture", summary="fixture")

    monkeypatch.setattr(app.state.manager.chatgpt_auth, "get_access_token", token)
    monkeypatch.setattr(analysis, "analyze_video", analyze)
    response = await client.post("/api/jobs", json={
        "input_path": str(short_video),
        "settings": {"provider": "chatgpt", "model": "gpt-test", "mode": "visual", "review_export": False},
    })
    identifier = response.json()["id"]
    await app.state.manager.tasks[identifier]
    job = app.state.manager.store.get(identifier)
    assert job["status"] == "ready", job
    assert "fixture-token" not in json.dumps(job)
    assert app.state.manager.backend_factory(StudioSettings()) is None


async def test_shutdown_requires_managed_launcher_and_rejects_cross_origin(tmp_path):
    stopped = asyncio.Event()
    app = create_app(tmp_path, shutdown_callback=stopped.set)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8765"
        ) as client:
            assert (await client.get("/api/system")).json()["can_shutdown"]
            rejected = await client.post("/api/shutdown", headers={"sec-fetch-site": "cross-site"})
            assert rejected.status_code == 403 and not stopped.is_set()
            assert (await client.post("/api/shutdown")).status_code == 200
            await asyncio.wait_for(stopped.wait(), 2)
    finally:
        await app.state.manager.shutdown()
