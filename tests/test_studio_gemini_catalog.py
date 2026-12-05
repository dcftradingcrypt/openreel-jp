"""Reject unrelated model families and exercise real SDK catalog pagination."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from google import genai
from google.genai import types

from openreel.studio.cli import arguments, run_job
from openreel.studio.gemini_catalog import (
    DEFAULT_GEMINI_MODEL,
    GEMINI_API_VERSION,
    filter_gemini_models,
    recommend_gemini_model,
)
from openreel.studio.models import StudioSettings
from openreel.studio.store import JobStore


def model(identifier, actions=("generateContent",), label=None):
    return types.Model(name="models/" + identifier, display_name=label, supported_actions=list(actions))


def test_specialized_and_retired_models_never_displace_video_models():
    catalog = [
        model("gemini-3.8-flash-tts"),
        model("gemini-3.1-flash-image"),
        model("gemini-2.5-flash"),
        model("gemini-3.8-live"),
        model("gemini-embedding-001"),
        model("gemini-3.7-flash"),  # Alias reroutes to 3.8; use the explicit model.
        model("gemini-3.1-pro-preview-customtools"),
        model("gemini-999-flash"),  # A plausible name is not capability evidence.
        model("gemini-3.5-flash-lite", label="Gemini 3.5 Flash-Lite"),
        model("gemini-3.8-flash", label="Gemini 3.8 Flash"),
    ]
    found = filter_gemini_models(catalog)
    assert [item["id"] for item in found] == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
    assert recommend_gemini_model(found, "gemini-2.5-flash") == "gemini-3.8-flash"
    assert recommend_gemini_model(found, "gemini-3.8-flash-tts") == "gemini-3.8-flash"


@pytest.mark.parametrize("actions", [None, [], ["countTokens"], "generateContent", {"generateContent": True}])
def test_missing_or_invalid_generation_metadata_is_not_assumed_compatible(actions):
    item = SimpleNamespace(name="models/gemini-3.8-flash", display_name="Flash", supported_actions=actions)
    assert filter_gemini_models([item]) == []


def test_rest_and_sdk_catalogs_preserve_labels_and_remove_duplicates():
    found = filter_gemini_models([
        {"name": "models/gemini-3.8-flash", "displayName": " Gemini 3.8\nFlash ",
         "supportedGenerationMethods": ["generateContent"]},
        model("gemini-3.8-flash", label="duplicate"),
        model("gemini-3.6-flash"),
        model("gemini-3.1-pro-preview"),
        {"name": None, "supportedGenerationMethods": ["generateContent"]},
        {"name": "publishers/google/models/gemini-3.8-flash", "supportedGenerationMethods": ["generateContent"]},
    ])
    assert found == [
        {"id": "gemini-3.8-flash", "name": "Gemini 3.8 Flash"},
        {"id": "gemini-3.6-flash", "name": "Gemini 3.6 Flash"},
        {"id": "gemini-3.1-pro-preview", "name": "Gemini 3.1 Pro Preview"},
    ]


def test_recommendation_stays_with_explicit_supported_preference_and_account_list():
    found = filter_gemini_models([model("gemini-3.8-flash"), model("gemini-3.1-pro-preview")])
    assert recommend_gemini_model(found, "models/gemini-3.1-pro-preview") == "gemini-3.1-pro-preview"
    assert recommend_gemini_model([], DEFAULT_GEMINI_MODEL) is None
    assert recommend_gemini_model([{"id": "gemini-2.5-flash"}], "gemini-2.5-flash") is None
    assert recommend_gemini_model([{"id": "gemini-999-flash"}]) is None
    assert recommend_gemini_model(filter_gemini_models([model("gemini-3.6-flash")])) == "gemini-3.6-flash"


def test_documented_gemini4_models_are_offered_without_replacing_the_flash_default():
    found = filter_gemini_models([
        model("gemini-4-carbon"), model("gemini-4-neon"), model("gemini-4-hydrogen"),
        model("gemini-4-argon"), model("gemini-4-live"), model("gemini-3.8-flash"),
    ])
    assert [item["id"] for item in found] == [
        "gemini-3.8-flash", "gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon",
    ]
    assert recommend_gemini_model(found) == DEFAULT_GEMINI_MODEL
    assert recommend_gemini_model(found, "gemini-4-neon") == "gemini-4-neon"
    assert recommend_gemini_model(found[1:]) == "gemini-4-hydrogen"


def test_new_defaults_change_without_rewriting_saved_or_explicit_choices(monkeypatch):
    monkeypatch.delenv("OPENREEL_JP_MODEL", raising=False)
    assert StudioSettings().model == DEFAULT_GEMINI_MODEL
    assert arguments().parse_args(["run", "input.mp4"]).model == DEFAULT_GEMINI_MODEL
    saved = {"model": "gemini-2.5-flash", "max_model_calls": 120}
    assert StudioSettings.model_validate(saved).model == "gemini-2.5-flash"
    assert arguments().parse_args(["run", "input.mp4", "--model", "gemini-2.5-flash"]).model == "gemini-2.5-flash"
    monkeypatch.setenv("OPENREEL_JP_MODEL", "gemini-3.1-pro-preview")
    assert arguments().parse_args(["run", "input.mp4"]).model == "gemini-3.1-pro-preview"


async def test_cli_can_change_model_on_the_saved_job_without_erasing_work_or_call_history(tmp_path, monkeypatch):
    from openreel.studio.jobs import JobManager

    monkeypatch.setenv("GEMINI_API_KEY", "cli-fixture-key-not-used")
    identifier = "a" * 32
    source = tmp_path / "元動画.mp4"
    source.write_bytes(b"fixture-source")
    store = JobStore(tmp_path)
    store.save({
        "id": identifier, "source": str(source), "status": "failed", "resume_action": "analyze",
        "settings": StudioSettings(model="gemini-2.5-flash").model_dump(),
        "report": None, "exports": {}, "error": "old model unavailable",
    })
    work = store.job_dir(identifier) / "analysis"
    cached = work / "response-cache" / "old-model" / "scan.json"
    cached.parent.mkdir(parents=True)
    cached.write_text('{"previous":"saved-result"}')
    usage = work / "model-usage.json"
    usage.write_text('{"model_calls":4}')
    actions = []

    async def finish_without_inference(manager, job_id, action):
        actions.append((job_id, action))
        job = manager.store.get(job_id)
        job.update(status="ready", stage="test complete")
        manager.store.save(job)

    monkeypatch.setattr(JobManager, "_run", finish_without_inference)
    args = arguments().parse_args([
        "resume", identifier, "--data-dir", str(tmp_path), "--model", DEFAULT_GEMINI_MODEL,
    ])
    assert await run_job(args) == 0
    saved = JobStore(tmp_path).get(identifier)
    assert saved["source"] == str(source) and saved["id"] == identifier
    assert saved["settings"]["model"] == DEFAULT_GEMINI_MODEL
    assert saved["model_history"][-1]["from_model"] == "gemini-2.5-flash"
    assert cached.read_text() == '{"previous":"saved-result"}'
    assert json.loads(usage.read_text()) == {"model_calls": 4}
    assert actions == [(identifier, "analyze")]


async def test_models_route_filters_paginated_real_sdk_catalog_without_claiming_inference(
    tmp_path, monkeypatch,
):
    from openreel.studio.app import create_app

    requests = []

    def rest_model(identifier, actions=("generateContent",)):
        return {"name": "models/" + identifier, "displayName": identifier,
                "supportedGenerationMethods": list(actions)}

    def handle(request):
        requests.append(request)
        assert request.method == "GET" and request.url.path == f"/{GEMINI_API_VERSION}/models"
        if not request.url.params.get("pageToken"):
            return httpx.Response(200, json={
                "models": [rest_model("gemini-3.8-flash-tts"), rest_model("gemini-2.5-flash"),
                           rest_model("gemini-3.1-flash-image")],
                "nextPageToken": "next-fixture-page",
            })
        assert request.url.params["pageToken"] == "next-fixture-page"
        return httpx.Response(200, json={"models": [
            rest_model("gemini-3.5-flash-lite"), rest_model("gemini-3.8-flash"),
            rest_model("gemini-3.6-flash", actions=[]),
        ]})

    original_client = genai.Client
    clients = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle), trust_env=False) as provider_http:
        def create_client(**kwargs):
            assert kwargs["vertexai"] is False
            assert kwargs["http_options"].api_version == GEMINI_API_VERSION
            kwargs["http_options"].httpx_async_client = provider_http
            client = original_client(**kwargs)
            clients.append(client)
            return client

        monkeypatch.setattr(genai, "Client", create_client)
        app = create_app(tmp_path)
        # An existing key-scoped preference must not resurrect a deprecated ID.
        app.state.manager.default_model = "gemini-2.5-flash"
        app.state.manager.api_key = "catalog-fixture-key-never-sent-to-google"
        try:
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://testserver",
                ) as local_http:
                    response = await local_http.get("/api/models?provider=gemini")
            assert response.status_code == 200, response.text
            result = response.json()
            assert [item["id"] for item in result["models"]] == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
            assert result["recommended_model"] == "gemini-3.8-flash"
            assert result["verified"] is False
            assert len(requests) == 2
        finally:
            for client in clients:
                client.close()
