"""Documented video + structured-output capabilities, intersected with the API.

Models.list reports supported methods, not input modalities or JSON support.
Consequently ``generateContent`` alone cannot qualify a model for this editor.
This registry describes documented capabilities, NOT a successful inference or
the current account's generation permission. Those require a real request.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
GEMINI_API_VERSION = "v1"
# This editor connects to the Developer API. Unrelated SDK environment settings
# must not silently send the user's key and videos to a different API gateway.
GEMINI_API_BASE_URL = "https://generativelanguage.googleapis.com/"


@dataclass(frozen=True)
class _VideoModel:
    id: str
    label: str
    documentation: str


# Checked against primary Google model cards and the deprecations table on
# 2026-12-05. Each exact ID below documents Video/Audio input, Text output, and
# Structured outputs support. No capability is inferred from a name substring.
# https://aistudio.google.com/docs/deprecations
# https://aistudio.google.com/api-reference/api-versions
# The order is a deterministic new-job recommendation order. Automatic recovery
# uses the smaller, explicit Flash allowlist below, never an inferred family or
# a preview/Pro model. 3.1 Pro preserves its preview label. Rerouted aliases are
# not listed as new choices. Add a future model only after checking its card.
_VIDEO_MODELS = (
    _VideoModel(
        "gemini-3.8-flash", "Gemini 3.8 Flash",
        "https://aistudio.google.com/docs/models/gemini-3.8-flash",
    ),
    _VideoModel(
        "gemini-3.6-flash", "Gemini 3.6 Flash",
        "https://aistudio.google.com/docs/models/gemini-3.6-flash",
    ),
    _VideoModel(
        "gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite",
        "https://aistudio.google.com/docs/models/gemini-3.5-flash-lite",
    ),
    _VideoModel(
        "gemini-4-hydrogen", "Gemini 4 Hydrogen",
        "https://aistudio.google.com/docs/models/gemini-4-hydrogen",
    ),
    _VideoModel(
        "gemini-4-neon", "Gemini 4 Neon",
        "https://aistudio.google.com/docs/models/gemini-4-neon",
    ),
    _VideoModel(
        "gemini-4-carbon", "Gemini 4 Carbon",
        "https://aistudio.google.com/docs/models/gemini-4-carbon",
    ),
    _VideoModel(
        "gemini-3.1-pro-preview", "Gemini 3.1 Pro Preview",
        "https://aistudio.google.com/docs/models/gemini-3.1-pro-preview",
    ),
)
_BY_ID = {model.id: model for model in _VIDEO_MODELS}

# Only migrations already in effect on 2026-12-05 belong here. These exact
# endpoints now route to the replacements according to Google's table above.
# 2.5 Flash-Lite is NOT deprecated: its account-usage restriction is handled by
# bounded recovery after an actual 404, not by pretending it has an alias.
# 4 Argon's December 15 migration is not effective yet and is also excluded.
_OFFICIAL_REPLACEMENTS = {
    "gemini-2.5-pro": "gemini-3.8-flash",
    "gemini-2.5-flash": "gemini-3.5-flash-lite",
    "gemini-3.5-flash": "gemini-3.6-flash",
    "gemini-3.7-flash": "gemini-3.8-flash",
}
_RECOVERY_MODELS = ("gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite")


def canonical_gemini_model(model: str) -> str:
    """Resolve Google's already-active aliases without guessing a replacement."""
    identifier = model.strip().removeprefix("models/")
    return _OFFICIAL_REPLACEMENTS.get(identifier, identifier)


def _read(item: Any, name: str, rest_name: str | None = None) -> Any:
    if isinstance(item, Mapping):
        value = item.get(name)
        return item.get(rest_name) if value is None and rest_name else value
    return getattr(item, name, None)


def _model_id(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    identifier = value.strip().removeprefix("models/")
    return identifier if identifier in _BY_ID else None


def filter_gemini_models(items: Iterable[Any]) -> list[dict[str, str]]:
    """Select only documented models also advertising generation in this list.

    Accept SDK Model objects or their REST dictionaries. Missing method metadata
    is insufficient evidence and must not silently enable a specialized model.
    Do not preserve any arbitrary provider fields in the public response.
    """
    found: dict[str, dict[str, str]] = {}
    for item in items:
        identifier = _model_id(_read(item, "name"))
        if identifier is None or identifier in found:
            continue
        actions = _read(item, "supported_actions", "supportedGenerationMethods")
        if not isinstance(actions, (list, tuple, set, frozenset)) or "generateContent" not in actions:
            continue
        label = _read(item, "display_name", "displayName")
        if not isinstance(label, str) or not label.strip():
            label = _BY_ID[identifier].label
        else:
            label = " ".join(label.split())[:200]
        found[identifier] = {"id": identifier, "name": label}
    return [found[model.id] for model in _VIDEO_MODELS if model.id in found]


def recommend_gemini_model(found: Iterable[Mapping[str, Any]], preferred: str | None = None) -> str | None:
    """Recommend within the filtered account catalog; do not invent a fallback."""
    available = {_model_id(item.get("id")) for item in found if isinstance(item, Mapping)} - {None}
    preference = _model_id(preferred)
    if preference is not None and preference in available:
        return preference
    return next((model.id for model in _VIDEO_MODELS if model.id in available), None)


def gemini_recovery_model(
    found: Iterable[Mapping[str, Any]], *, excluded: Iterable[str] = (), preferred: str | None = None,
) -> str | None:
    """Choose one documented Flash from this account's filtered API catalog.

    Callers must bound recovery to one alternate and count each real inference
    request. This function never treats Models.list as proof of generation
    permission, nor substitutes a higher-tier or different-provider model.
    """
    available = {_model_id(item.get("id")) for item in found if isinstance(item, Mapping)} - {None}
    blocked = {canonical_gemini_model(model) for model in excluded}
    preference = canonical_gemini_model(preferred) if preferred is not None else None
    if preference in _RECOVERY_MODELS and preference in available and preference not in blocked:
        return preference
    return next((model for model in _RECOVERY_MODELS if model in available and model not in blocked), None)
