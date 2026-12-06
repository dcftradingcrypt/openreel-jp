"""Resumable video-content analysis, independent of audience engagement.

The public report always uses original-video seconds. Gemini sees small files
starting at zero; their private response times are converted exactly once here.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
import tempfile
import threading
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Literal, Protocol, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .errors import StudioAnalysisError, StudioInputTooLarge
from .gemini_catalog import (
    GEMINI_API_BASE_URL,
    GEMINI_API_VERSION,
    canonical_gemini_model,
    filter_gemini_models,
    gemini_recovery_model,
)
from .gemini_errors import (
    GEMINI_OPERATIONS,
    describe_gemini_error,
    gemini_http_status,
    gemini_input_limit_exceeded,
    gemini_resource_kind,
    gemini_result_diagnostic,
    gemini_retry_after_seconds,
)
from .models import AnalysisReport, Candidate, Evidence, Span, StudioSettings
from .prompts import (
    PROMPT_VERSION,
    detail_merge_prompt,
    detail_prompt,
    detail_window_prompt,
    review_merge_prompt,
    review_prompt,
    review_window_prompt,
    scan_prompt,
    synthesis_prompt,
)
from .video_windows import request_video_windows, video_window_seconds

Progress = Callable[[str, float], Awaitable[None]]
Cancelled = Callable[[], bool]
ResponseT = TypeVar("ResponseT", bound=BaseModel)
_BUDGET_LOCK = threading.Lock()
_GEMINI_MODEL_TIMEOUT = 30
_GEMINI_PROBE_TIMEOUT = 10


class AnalysisBackend(Protocol):
    cleanup_warnings: list[str]

    async def generate(
        self,
        schema: type[ResponseT],
        prompt: str,
        video: Path | None,
        fps: float,
        reserve: Callable[[], None],
        cancelled: Cancelled,
    ) -> ResponseT: ...

    async def close(self) -> None: ...


BackendFactory = Callable[[StudioSettings, Path], AnalysisBackend]


def _validate_provider(settings: StudioSettings) -> None:
    if settings.provider == "manual":
        raise StudioAnalysisError("手動切り出しではAI解析を呼び出せません。動画を再生して範囲を指定してください。")
    if settings.provider == "chatgpt" and settings.mode != "visual":
        raise StudioAnalysisError("ChatGPTは音声を受け取りません。映像中心のモードを選んでください。")


def _input_version(settings: StudioSettings) -> str:
    # Included in the outer response cache as well as the inner frame cache.
    return "chatgpt-timestamped-images-2" if settings.provider == "chatgpt" else "gemini-video-1"


def _image_input_note(metadata: dict, configured_fps: float) -> str | None:
    if metadata.get("input_type") != "timestamped_images":
        return None
    return (
        f"ChatGPT入力: {metadata['duration']:g}秒、設定{configured_fps:g}fps、"
        f"実際の確認密度{metadata['effective_fps']:g}fps、{metadata['frame_count']}枚、"
        f"{metadata['width']}×{metadata['height']}px、{metadata['batches']}バッチ。"
        "音声は送信していません。静止画の間の動きと読めない文字は未確認です。"
    )


class _ProviderModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class _ScanEvent(_ProviderModel):
    local_start: float
    local_end: float
    title: str
    setup: str
    action: str
    result: str
    confidence: float = Field(ge=0, le=1)
    boundary_warning: str


class _ScanResponse(_ProviderModel):
    window_summary: str
    events: list[_ScanEvent]
    warnings: list[str]


class _Proposal(_ProviderModel):
    event_ids: list[str]
    title: str
    reason: str
    main_relevance: float = Field(ge=0, le=1)


class _SynthesisResponse(_ProviderModel):
    theme: str
    summary: str
    priorities: list[_Proposal]
    warnings: list[str]


class _LocalSpan(_ProviderModel):
    start: float
    end: float


class _LocalEvidence(_ProviderModel):
    time: float
    description: str
    phase: Literal["setup", "action", "result"]


class _DetailResponse(_ProviderModel):
    title: str
    reason: str
    segments: list[_LocalSpan] = Field(max_length=3)
    setup: str
    action: str
    result: str
    main_relevance: float = Field(ge=0, le=1)
    complete: bool
    confidence: float = Field(ge=0, le=1)
    evidence: list[_LocalEvidence]
    missing_context: list[str]
    starts_before_action: bool
    ends_after_result: bool
    transitions_coherent: bool


class _ReviewResponse(_ProviderModel):
    status: Literal["passed", "needs_review", "failed"]
    reason: str
    warnings: list[str]
    setup_visible: bool
    action_visible: bool
    result_visible: bool
    framing_ok: bool
    continuity_ok: bool


class _ReviewWindowResponse(_ProviderModel):
    summary: str
    evidence: list[_LocalEvidence]
    warnings: list[str]
    framing_ok: bool
    continuity_ok: bool
    opening_clear: bool
    ending_clear: bool


def _check_cancelled(cancelled: Cancelled) -> None:
    if cancelled():
        raise asyncio.CancelledError("解析を停止しました。保存済みの区間から再開できます。")


def _digest(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _file_hash(path: Path, cancelled: Cancelled) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(4 * 1024 * 1024):
            _check_cancelled(cancelled)
            result.update(block)
    return result.hexdigest()


def _atomic_json(path: Path, value: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


class _CallBudget:
    """A job-level budget shared by analysis, retries and export review."""

    def __init__(self, work_dir: Path, limit: int):
        self.path = work_dir / "model-usage.json"
        self.limit = limit

    def _read(self) -> int:
        if not self.path.exists():
            return 0
        try:
            count = json.loads(self.path.read_text(encoding="utf-8"))["model_calls"]
            if type(count) is not int or count < 0:
                raise ValueError
            return count
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise StudioAnalysisError("呼出し回数の記録を読めません。記録を確認してから再開してください。") from error

    @property
    def count(self) -> int:
        with _BUDGET_LOCK:
            return self._read()

    def reserve(self) -> None:
        with _BUDGET_LOCK:
            count = self._read()
            if count >= self.limit:
                raise StudioAnalysisError(
                    f"AI呼出しの上限({self.limit}回)に達しました。途中結果は保存済みです。"
                    "上限を増やして再開すると、確認済みの区間を再利用します。"
                )
            # Reserve before sending: a process crash cannot silently reset spending.
            _atomic_json(self.path, {"model_calls": count + 1})


class _GeminiBackend:
    # The video guide sets a 20 MB limit for the complete inline request. Leave
    # room for base64 expansion, the prompt, its JSON Schema and JSON framing.
    _INLINE_VIDEO_MAX_BYTES = 12 * 1024**2
    _INLINE_REQUEST_MAX_BYTES = 20_000_000
    _MAX_GENERATION_HOPS = 4
    _TRANSIENT_HTTP_STATUSES = frozenset({500, 502, 503, 504})
    _TRANSIENT_RETRY_DELAYS = (5.0, 15.0, 30.0)
    _MAX_RETRY_DELAY = 120.0

    def __init__(
        self, api_key: str, model: str, *, model_recovery: bool = True, input_mode: str = "mixed",
    ):
        self.input_mode = input_mode
        self.requested_model = model.strip().removeprefix("models/")
        self.model_recovery = model_recovery
        self.model = canonical_gemini_model(model) if model_recovery else self.requested_model
        self.models_used: list[str] = []
        self.recovery_events: list[dict[str, Any]] = []
        self.last_input_metadata: dict[str, Any] = {}
        self.retry_state: dict[str, Any] | None = None
        self.last_retry_error: StudioAnalysisError | None = None
        self._generation_requests = 0
        self._transient_retries = 0
        self._model_retry_not_before = 0.0
        self._model_recovery_used = False
        self._cached_recovery_restored = False
        self._cached_model_call_count = -1
        self._live_generation_succeeded = False
        self._attempted_models: set[str] = set()
        self._input_token_limit: int | None = None
        self._supports_count_tokens = False
        if self.model != self.requested_model:
            self._record_recovery({
                "type": "official_alias", "from_model": self.requested_model, "to_model": self.model,
            })
        self.operation = "prepare"
        if not api_key.strip():
            raise self._result_error("Gemini APIキーを設定してください。", code="GEMINI_API_KEY_MISSING")
        try:
            from google import genai
            from google.genai import types
        except ImportError as error:
            _, diagnostic = describe_gemini_error(error, operation=self.operation, model=self.model)
            raise StudioAnalysisError(
                "google-genai が必要です。アプリの依存パッケージをインストールしてください。",
                diagnostic=diagnostic,
            ) from error
        self.types = types
        self._prepared = False
        self._prepare_lock = asyncio.Lock()
        try:
            self.client = genai.Client(
                api_key=api_key.strip(),
                vertexai=False,
                http_options=types.HttpOptions(
                    base_url=GEMINI_API_BASE_URL,
                    api_version=GEMINI_API_VERSION,
                    timeout=180_000,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
        except ImportError as error:
            _, diagnostic = describe_gemini_error(error, operation=self.operation, model=self.model)
            raise StudioAnalysisError(
                "Gemini接続に必要な追加パッケージが不足しています。セットアップを再実行してください。"
                "SOCKSプロキシを使う場合は socksio が必要です。",
                diagnostic=diagnostic,
            ) from error
        except Exception as error:
            message, diagnostic = describe_gemini_error(error, operation=self.operation, model=self.model)
            raise StudioAnalysisError(message, diagnostic=diagnostic) from None
        self.cleanup_warnings: list[str] = []

    @property
    def actual_model(self) -> str:
        return self.model

    @staticmethod
    def _safe_model(value: Any) -> str | None:
        if not isinstance(value, str):
            return None
        value = value.removeprefix("models/")
        if not 1 <= len(value) <= 160:
            return None
        if not all(char.isascii() and (char.isalnum() or char in "._-/") for char in value):
            return None
        return value

    def _record_recovery(self, event: Any) -> None:
        """Keep a bounded public history, including when loading a local cache."""
        if not isinstance(event, dict):
            return
        kind = event.get("type")
        if not isinstance(kind, str) or kind not in {
            "official_alias", "model_fallback", "file_reupload",
        }:
            return
        safe: dict[str, Any] = {"type": kind}
        for key in ("from_model", "to_model"):
            model = self._safe_model(event.get(key))
            if model:
                safe[key] = model
        if safe["type"] in {"official_alias", "model_fallback"} and (
            "from_model" not in safe or "to_model" not in safe
        ):
            return
        operation = event.get("operation")
        if isinstance(operation, str) and operation in GEMINI_OPERATIONS:
            safe["operation"] = operation
        status = event.get("http_status")
        if type(status) is int and status in {404, 503}:
            safe["http_status"] = status
        code = event.get("code")
        if isinstance(code, str) and 1 <= len(code) <= 80 and all(
            char in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_" for char in code
        ):
            safe["code"] = code
        if safe not in self.recovery_events:
            self.recovery_events.append(safe)
            self.recovery_events[:] = self.recovery_events[-100:]

    def restore_cached_model(self, metadata: dict) -> None:
        """Resume a successful saved replacement without retrying a retired ID."""
        if not self.model_recovery or not isinstance(metadata, dict):
            return
        requested = self._safe_model(metadata.get("requested_model"))
        effective = self._safe_model(metadata.get("effective_model"))
        if requested != self.requested_model or effective is None:
            return
        canonical = canonical_gemini_model(self.requested_model)
        if effective != canonical and gemini_recovery_model([{"id": effective}]) != effective:
            return
        events = metadata.get("recovery_events", [])
        if isinstance(events, list):
            for event in events[:100]:
                self._record_recovery(event)
        if effective not in self.models_used:
            self.models_used.append(effective)
        if self._model_recovery_used or self._live_generation_succeeded:
            return
        call_count = metadata.get("model_call_count")
        if type(call_count) is int and call_count > 0:
            if call_count <= self._cached_model_call_count:
                return
            # Cache reads follow video order, which can differ from creation
            # order after a resumed A -> B -> A recovery. The newest successful
            # generation request is the authoritative saved choice.
            self._cached_model_call_count = call_count
        elif self._cached_model_call_count >= 0:
            return
        elif self._cached_recovery_restored and effective != self.model:
            return
        # Older windows do not override the newer saved model choice.
        if self.model != effective:
            self.model = effective
            self._prepared = False
            self._input_token_limit = None
            self._supports_count_tokens = False
        # Reading old successful output does not spend this execution's
        # recovery attempt. A key or model can have changed since then.
        # Only live model requests enter _attempted_models.
        self._cached_recovery_restored = effective != canonical

    async def _recover_model(self, diagnostic: dict[str, Any]) -> bool:
        """Use one advertised Flash after a model 404 or exhausted generation 503."""
        missing_model = (
            diagnostic.get("http_status") == 404
            and diagnostic.get("operation") in {"model_check", "count_tokens", "generate"}
            and diagnostic.get("resource_kind") != "file"
            and diagnostic.get("file_check") != "not_found"
        )
        unavailable_model = (
            diagnostic.get("http_status") == 503
            and diagnostic.get("operation") == "generate"
            and diagnostic.get("retry_stop_reason") == "attempt_limit"
        )
        if (
            not self.model_recovery or self._model_recovery_used
            or not (missing_model or unavailable_model)
        ):
            return False

        async def available_models() -> list[dict[str, str]]:
            items = []
            async for item in await self.client.aio.models.list():
                items.append(item)
                if len(items) >= 1000:
                    break
            return filter_gemini_models(items)

        self.operation = "models"
        try:
            available = await asyncio.wait_for(available_models(), timeout=_GEMINI_MODEL_TIMEOUT)
        except asyncio.CancelledError:
            raise
        except Exception:
            # A failed catalog read must not replace the original real failure.
            return False
        finally:
            self.operation = str(diagnostic["operation"])
        replacement = gemini_recovery_model(
            available, excluded=self._attempted_models | {self.model},
            preferred=canonical_gemini_model(self.requested_model),
        )
        if replacement is None:
            return False
        previous = self.model
        self.model = replacement
        self._attempted_models.add(replacement)
        self._model_recovery_used = True
        self._prepared = False
        self._input_token_limit = None
        self._supports_count_tokens = False
        self._record_recovery({
            "type": "model_fallback", "from_model": previous, "to_model": replacement,
            "operation": diagnostic["operation"], "http_status": diagnostic["http_status"],
            "code": diagnostic.get("code"),
        })
        return True

    def _result_error(
        self, message: str, *, code: str, retryable: bool = False, uploaded: Any = None,
        response_issue: str | None = None, finish_reason: Any = None, block_reason: Any = None,
    ) -> StudioAnalysisError:
        return StudioAnalysisError(
            message,
            diagnostic=gemini_result_diagnostic(
                operation=self.operation, model=self.model, code=code, retryable=retryable,
                uploaded=uploaded, response_issue=response_issue,
                finish_reason=finish_reason, block_reason=block_reason,
            ),
        )

    async def prepare(self) -> None:
        """Read model metadata before video work, without claiming inference works."""
        if self._prepared:
            return
        async with self._prepare_lock:
            if self._prepared:
                return
            while True:
                self.operation = "model_check"
                try:
                    self._attempted_models.add(self.model)
                    model = await asyncio.wait_for(
                        self.client.aio.models.get(model=self.model), timeout=_GEMINI_MODEL_TIMEOUT,
                    )
                    break
                except asyncio.CancelledError:
                    raise
                except Exception as error:
                    message, diagnostic = describe_gemini_error(
                        error, operation="model_check", model=self.model,
                        model_check="not_found" if gemini_http_status(error) == 404 else "failed",
                    )
                    try:
                        recovered = await self._recover_model(diagnostic)
                    except asyncio.CancelledError:
                        # Keep the known API failure if cancellation interrupts
                        # the optional recovery catalog read.
                        recovered = False
                    if recovered:
                        continue
                    raise StudioAnalysisError(message, diagnostic=diagnostic) from None
            if "generateContent" not in (getattr(model, "supported_actions", None) or []):
                _, diagnostic = describe_gemini_error(
                    ValueError("unsupported model operation"), operation="model_check", model=self.model,
                    resource_kind="model", model_check="available",
                )
                diagnostic["code"] = "GEMINI_MODEL_UNSUPPORTED"
                raise StudioAnalysisError(
                    "このモデルが解析要求に対応していることを確認できません。"
                    "この作業の「再開に使うモデル」で動画分析用のモデルを選んでください。",
                    diagnostic=diagnostic,
                )
            limit = getattr(model, "input_token_limit", None)
            self._input_token_limit = limit if type(limit) is int and limit > 0 else None
            self._supports_count_tokens = "countTokens" in (getattr(model, "supported_actions", None) or [])
            self._prepared = True

    async def _probe_missing_resource(
        self, error: BaseException, uploaded: Any, *, operation: str = "generate",
    ) -> dict[str, str]:
        """Bounded metadata reads diagnose 404s; they never prove generation access."""
        async def inspect_resource(kind: str) -> str:
            if kind == "file" and (uploaded is None or not getattr(uploaded, "name", None)):
                return "not_applicable"
            try:
                request = (
                    self.client.aio.models.get(model=self.model)
                    if kind == "model" else self.client.aio.files.get(name=uploaded.name)
                )
                await asyncio.wait_for(request, timeout=_GEMINI_PROBE_TIMEOUT)
                return "available"
            except asyncio.CancelledError:
                raise
            except Exception as failure:
                return "not_found" if gemini_http_status(failure) == 404 else "failed"

        model_check, file_check = await asyncio.gather(inspect_resource("model"), inspect_resource("file"))
        kind = gemini_resource_kind(error, operation=operation)
        # The GET observations are useful evidence about these separate
        # operations. They do not establish what the original generation route
        # could not find; even a text-only request can fail at its endpoint.
        return {"resource_kind": kind, "model_check": model_check, "file_check": file_check}

    async def _inline_video(self, video: Path, prompt: str, schema: type[ResponseT]) -> bytes | None:
        size = video.stat().st_size
        other_bytes = len(json.dumps([prompt, schema.model_json_schema()], ensure_ascii=True).encode("ascii")) + 65536
        if (
            size > self._INLINE_VIDEO_MAX_BYTES
            or 4 * ((size + 2) // 3) + other_bytes >= self._INLINE_REQUEST_MAX_BYTES
        ):
            return None

        def read_bounded() -> bytes:
            with video.open("rb") as stream:
                return stream.read(self._INLINE_VIDEO_MAX_BYTES + 1)

        data = await asyncio.to_thread(read_bounded)
        # Recheck after reading so a file changed between stat/open cannot make
        # the request exceed the limit or read an unbounded amount of memory.
        if (
            len(data) > self._INLINE_VIDEO_MAX_BYTES
            or 4 * ((len(data) + 2) // 3) + other_bytes >= self._INLINE_REQUEST_MAX_BYTES
        ):
            return None
        return data

    async def _preflight_input(
        self, contents: list[Any], schema: type[ResponseT], *,
        has_video: bool, uploaded: Any, cancelled: Cancelled,
    ) -> None:
        if not has_video:
            self.last_input_metadata["preflight"] = "not_required_text"
            return
        if self._input_token_limit is None:
            self.last_input_metadata["preflight"] = "model_limit_unavailable"
            return
        self.last_input_metadata["input_token_limit"] = self._input_token_limit
        if not self._supports_count_tokens:
            self.last_input_metadata["preflight"] = "count_tokens_unavailable"
            return
        _check_cancelled(cancelled)
        self.operation = "count_tokens"
        try:
            count = await self.client.aio.models.count_tokens(model=self.model, contents=contents)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            status = gemini_http_status(error)
            message = getattr(error, "message", None)
            hint = message.lower()[:16000] if isinstance(message, str) else ""
            explicitly_unsupported = any(text in hint for text in (
                "counttokens is not supported", "count_tokens is not supported",
                "counttokens is not implemented", "unsupported method: counttokens",
                "method counttokens is not supported",
                "not supported for counttokens", "not supported for count_tokens",
                "counttokens is unsupported", "count_tokens is unsupported",
                "does not support counttokens", "does not support count_tokens",
            ))
            if status in {405, 501} or (status == 400 and explicitly_unsupported):
                # The analysis planner still bounds every video window. Lack
                # of this optional endpoint must not prevent real generation.
                self._supports_count_tokens = False
                self.last_input_metadata["preflight"] = "count_tokens_unavailable"
                return
            if status == 404:
                try:
                    checks = await self._probe_missing_resource(error, uploaded, operation="count_tokens")
                except (asyncio.CancelledError, Exception):
                    checks = {
                        "resource_kind": gemini_resource_kind(error, operation="count_tokens"),
                        "model_check": "failed", "file_check": "failed" if uploaded else "not_applicable",
                    }
                if checks["model_check"] == "available" and checks["file_check"] in {
                    "available", "not_applicable",
                }:
                    # Some models advertise generation while this separate
                    # utility endpoint is unavailable. Use the bounded real
                    # video request; its outcome decides generation access.
                    self._supports_count_tokens = False
                    self.last_input_metadata["preflight"] = "count_tokens_unavailable"
                    return
                self._prepared = False
                guidance, diagnostic = describe_gemini_error(
                    error, operation="count_tokens", model=self.model, **checks,
                )
                raise StudioAnalysisError(guidance, diagnostic=diagnostic) from None
            raise
        _check_cancelled(cancelled)
        total = getattr(count, "total_tokens", None)
        if type(total) is not int or total < 0:
            self.last_input_metadata["preflight"] = "count_result_unavailable"
            return
        # Developer API countTokens cannot take generation_config. Count the
        # actual media/prompt, then conservatively allow one token per ASCII
        # schema byte plus framing space, instead of claiming an exact total.
        margin = len(json.dumps(schema.model_json_schema(), ensure_ascii=True).encode("ascii")) + 4096
        self.last_input_metadata.update({
            "preflight": "checked", "counted_input_tokens": total, "schema_token_allowance": margin,
        })
        if total + margin > self._input_token_limit:
            failure = self._result_error(
                "この動画区間はモデルの入力上限を超えています。区間を分けて解析します。",
                code="GEMINI_INPUT_TOO_LARGE",
            )
            raise StudioInputTooLarge(str(failure), diagnostic=failure.diagnostic)

    async def generate(
        self,
        schema: type[ResponseT],
        prompt: str,
        video: Path | None,
        fps: float,
        reserve: Callable[[], None],
        cancelled: Cancelled,
    ) -> ResponseT:
        if (
            video is None or self.input_mode == "mixed"
            or (self.input_mode == "speech" and video.suffix.lower() == ".wav")
        ):
            return await self._generate_media(schema, prompt, video, fps, reserve, cancelled)
        from .media import select_analysis_media

        _check_cancelled(cancelled)
        self.retry_state = None
        self.last_retry_error = None
        self.operation = "prepare"
        # Prepare once, and keep the same selected input through every retry,
        # continuation and model recovery. Remove only our temporary files.
        with tempfile.TemporaryDirectory(prefix="g-", dir=video.parent) as directory:
            selected = await select_analysis_media(video, Path(directory), self.input_mode)
            _check_cancelled(cancelled)
            return await self._generate_media(schema, prompt, selected, fps, reserve, cancelled)

    async def _generate_media(
        self,
        schema: type[ResponseT],
        prompt: str,
        video: Path | None,
        fps: float,
        reserve: Callable[[], None],
        cancelled: Cancelled,
    ) -> ResponseT:
        self.retry_state = None
        self.last_retry_error = None
        self._generation_requests = 0
        self._transient_retries = 0
        self._model_retry_not_before = 0.0
        reuploaded = False
        while True:
            try:
                return await self._generate_once(schema, prompt, video, fps, reserve, cancelled)
            except StudioAnalysisError as failure:
                diagnostic = failure.diagnostic or {}
                exhausted_service = (
                    diagnostic.get("http_status") == 503
                    and diagnostic.get("operation") == "generate"
                    and diagnostic.get("retry_stop_reason") == "attempt_limit"
                )
                task = asyncio.current_task()
                if cancelled() or (task and task.cancelling()):
                    if failure is self.last_retry_error:
                        # File cleanup can preserve a known API error while a
                        # cancellation arrives. Keep that safe error for the
                        # session's history, without turning cancel into failure.
                        raise asyncio.CancelledError("解析を停止しました。途中結果は保存されています。") from None
                    raise
                if diagnostic.get("http_status") != 404 and not exhausted_service:
                    raise
                missing_file = (
                    diagnostic.get("http_status") == 404
                    and video is not None and self.last_input_metadata.get("transport") == "files"
                    and (
                        diagnostic.get("resource_kind") == "file"
                        or diagnostic.get("file_check") == "not_found"
                        or diagnostic.get("operation") == "processing"
                    )
                )
                if missing_file and not reuploaded:
                    reuploaded = True
                    self._record_recovery({
                        "type": "file_reupload", "operation": diagnostic.get("operation"),
                        "http_status": 404, "code": diagnostic.get("code"),
                    })
                    continue
                if diagnostic.get("operation") in {"count_tokens", "generate"}:
                    try:
                        if exhausted_service and self.model_recovery and not self._model_recovery_used:
                            await self._wait_for_model_recovery(cancelled)
                        recovered = await self._recover_model(diagnostic)
                    except asyncio.CancelledError:
                        if exhausted_service:
                            # The session records last_retry_error while keeping
                            # an explicit user cancellation as cancellation.
                            raise
                        recovered = False
                    if recovered:
                        continue
                raise

    def _generation_retry_error(
        self, error: BaseException, *, retry_count: int,
        stop_reason: str | None = None, message: str | None = None,
    ) -> StudioAnalysisError:
        if isinstance(error, StudioAnalysisError):
            original_message, diagnostic = str(error), dict(error.diagnostic or {})
        else:
            original_message, diagnostic = describe_gemini_error(error, operation="generate", model=self.model)
        diagnostic.update({"retry_count": retry_count, "retry_limit": len(self._TRANSIENT_RETRY_DELAYS)})
        if stop_reason:
            diagnostic["retry_stop_reason"] = stop_reason
        if message is None and stop_reason == "attempt_limit":
            message = (
                f"Geminiへの同じ依頼を{retry_count}回再送しましたが、"
                f"HTTP {diagnostic.get('http_status')}のエラーが続いたため停止しました。"
                "これまで確定した結果は保存されています。"
            )
        elif message is None and stop_reason == "delay_limit":
            message = (
                f"Geminiから自動待機の上限（{self._MAX_RETRY_DELAY:g}秒）を超える待機時間が指定されました。"
                "指定時刻より早い再送を避けて停止しました。これまで確定した結果は保存されています。"
            )
        return StudioAnalysisError(message or original_message, diagnostic=diagnostic)

    @staticmethod
    async def _wait_retry_deadline(deadline: float, cancelled: Cancelled) -> None:
        while True:
            _check_cancelled(cancelled)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            await asyncio.sleep(min(0.5, remaining))

    async def _wait_for_model_recovery(self, cancelled: Cancelled) -> None:
        """A different model must not bypass the last response's retry minimum."""
        remaining = self._model_retry_not_before - time.monotonic()
        if remaining <= 0:
            return
        self.retry_state = {
            "http_status": 503, "attempt": len(self._TRANSIENT_RETRY_DELAYS) + 1,
            "max_attempts": len(self._TRANSIENT_RETRY_DELAYS) + 1,
            "delay_seconds": remaining, "next_retry_at": self._model_retry_not_before,
            "next_action": "model_fallback",
        }
        try:
            await self._wait_retry_deadline(self._model_retry_not_before, cancelled)
        finally:
            self.retry_state = None
            self._model_retry_not_before = 0.0

    async def _generate_with_retry(
        self, contents: list[Any], config: Any,
        reserve: Callable[[], None], cancelled: Cancelled,
    ) -> Any:
        """Retry one request, retaining its continuation token and uploaded File."""
        max_attempts = len(self._TRANSIENT_RETRY_DELAYS) + 1
        try:
            for attempt in range(1, max_attempts + 1):
                _check_cancelled(cancelled)
                self.operation = "generate"
                try:
                    reserve()
                except StudioAnalysisError as budget_error:
                    if self.last_retry_error is None:
                        raise
                    # There was no new transmission. Keep the last actual HTTP
                    # failure and the number of retries already sent.
                    diagnostic = self.last_retry_error.diagnostic or {}
                    self.last_retry_error = self._generation_retry_error(
                        self.last_retry_error, retry_count=diagnostic.get("retry_count", 0),
                        stop_reason="job_budget",
                        message=(
                            f"{budget_error} GeminiのHTTP {diagnostic.get('http_status')}の後、"
                            "次の再送に必要な依頼回数が残っていないため停止しました。"
                        ),
                    )
                    raise self.last_retry_error from None
                self._generation_requests += 1
                if attempt > 1:
                    self._transient_retries += 1
                    if self.last_retry_error is not None and self.last_retry_error.diagnostic is not None:
                        self.last_retry_error.diagnostic["retry_count"] = attempt - 1
                self.last_input_metadata.update({
                    "generation_requests": self._generation_requests,
                    "transient_retries": self._transient_retries,
                })
                try:
                    response = await self.client.aio.models.generate_content(
                        model=self.model, contents=contents, config=config,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as error:
                    status = gemini_http_status(error)
                    if status not in self._TRANSIENT_HTTP_STATUSES:
                        self.last_retry_error = None
                        raise
                    self.last_retry_error = self._generation_retry_error(error, retry_count=attempt - 1)
                    _check_cancelled(cancelled)
                    retry_after = gemini_retry_after_seconds(error)
                    if retry_after is not None and retry_after > self._MAX_RETRY_DELAY:
                        self.last_retry_error = self._generation_retry_error(
                            self.last_retry_error, retry_count=attempt - 1, stop_reason="delay_limit",
                        )
                        raise self.last_retry_error from None
                    if attempt >= max_attempts:
                        if status == 503 and retry_after is not None:
                            self._model_retry_not_before = time.monotonic() + retry_after
                        self.last_retry_error = self._generation_retry_error(
                            self.last_retry_error, retry_count=attempt - 1, stop_reason="attempt_limit",
                        )
                        raise self.last_retry_error from None
                    delay = min(
                        self._MAX_RETRY_DELAY,
                        max(self._TRANSIENT_RETRY_DELAYS[attempt - 1] + random.uniform(0.1, 1.0), retry_after or 0.0),
                    )
                    deadline = time.monotonic() + delay
                    self.retry_state = {
                        "http_status": status, "attempt": attempt + 1, "max_attempts": max_attempts,
                        "delay_seconds": delay, "next_retry_at": deadline,
                    }
                    await self._wait_retry_deadline(deadline, cancelled)
                    continue
                self.last_retry_error = None
                return response
        finally:
            self.retry_state = None
        raise AssertionError("bounded retries must return or raise the actual failure")

    async def _generate_complete_response(
        self,
        contents: list[Any],
        schema: type[ResponseT],
        reserve: Callable[[], None],
        cancelled: Cancelled,
    ) -> tuple[Any, str, str]:
        config = self.types.GenerateContentConfig(
            response_mime_type="application/json",
            # Strict Pydantic schemas contain additionalProperties. Send them
            # through JSON Schema, not Gemini's legacy OpenAPI responseSchema.
            response_json_schema=schema.model_json_schema(),
            # Each continuation is issued here, with its own budget reservation.
            automatic_continuation=False,
        )
        fragments: list[str] = []
        for hop in range(self._MAX_GENERATION_HOPS):
            response = await self._generate_with_retry(contents, config, reserve, cancelled)
            self.operation = "response"
            self.last_input_metadata["generation_hops"] = hop + 1
            candidates = getattr(response, "candidates", None) or []
            reasons = [
                str(getattr(candidate.finish_reason, "value", candidate.finish_reason)).upper()
                for candidate in candidates
            ]
            finish_reasons = set(reasons)
            finish_reason = next(iter(finish_reasons)) if len(finish_reasons) == 1 else "UNKNOWN"
            block_reason = getattr(getattr(response, "prompt_feedback", None), "block_reason", None)
            block_reason = getattr(block_reason, "value", block_reason)
            if block_reason and block_reason not in {"BLOCKED_REASON_UNSPECIFIED", "BLOCK_REASON_UNSPECIFIED"}:
                raise self._result_error(
                    "Geminiが入力を受け付けなかったため、解析結果を取得できませんでした。",
                    code="GEMINI_RESPONSE_BLOCKED", response_issue="blocked", block_reason=block_reason,
                )
            if "MAX_TOKENS" in finish_reasons:
                raise self._result_error(
                    "Geminiの回答が出力量の上限で途切れたため、解析結果を確定できませんでした。"
                    "途中結果は保存されています。",
                    code="GEMINI_OUTPUT_LIMIT", response_issue="incomplete", finish_reason="MAX_TOKENS",
                )
            unsuccessful_reasons = finish_reasons - {
                "STOP", "FINISH_REASON_UNSPECIFIED", "NONE", "", "CONTINUATION",
            }
            if unsuccessful_reasons:
                raise self._result_error(
                    "Geminiの回答が正常に完了していないため、解析結果として採用できませんでした。"
                    "途中結果は保存されています。",
                    code="GEMINI_RESPONSE_INCOMPLETE", response_issue="incomplete",
                    finish_reason=sorted(unsuccessful_reasons)[0],
                )
            tokens = [getattr(candidate, "continuation_token", None) for candidate in candidates]
            needs_continuation = "CONTINUATION" in finish_reasons or any(
                token and reason != "STOP" for token, reason in zip(tokens, reasons)
            )
            fragment = response.text
            if isinstance(fragment, str):
                # The SDK merges continuation Content.parts in order and its
                # text accessor concatenates them without adding separators.
                # This also excludes thought parts from the structured output.
                fragments.append(fragment)
            if needs_continuation:
                if (
                    len(candidates) != 1 or reasons[0] not in {"CONTINUATION", "NONE"}
                    or not isinstance(tokens[0], bytes) or not tokens[0]
                ):
                    raise self._result_error(
                        "Geminiの回答が未完成で、続きの回答を取得するための情報も確認できないため、"
                        "解析結果を確定できませんでした。"
                        "途中結果は保存されています。",
                        code="GEMINI_RESPONSE_INCOMPLETE", response_issue="incomplete", finish_reason=finish_reason,
                    )
                if hop + 1 >= self._MAX_GENERATION_HOPS:
                    raise self._result_error(
                        f"この区間の回答は{self._MAX_GENERATION_HOPS}回の依頼でも完了しませんでした。"
                        "未完成の回答は採用せず停止しました。これまで確定した結果は保存されています。",
                        code="GEMINI_RESPONSE_INCOMPLETE", response_issue="incomplete", finish_reason=finish_reason,
                    )
                # Do not infer progress from an opaque token's value. The hop
                # limit and shared budget bound continuation without interpreting it.
                # It stays in memory only, never in diagnostics or saved data.
                config = config.model_copy(update={"continuation_token": tokens[0]})
                continue
            if hop > 0 and finish_reasons != {"STOP"}:
                raise self._result_error(
                    "Geminiの続きの回答が完了したことを確認できませんでした。"
                    "未完成の回答は採用せず停止しました。途中結果は保存されています。",
                    code="GEMINI_RESPONSE_INCOMPLETE", response_issue="incomplete", finish_reason=finish_reason,
                )
            text = "".join(fragments)
            if not text or not text.strip():
                raise self._result_error(
                    "AIから解析結果が返りませんでした。候補0件としては扱いません。",
                    code="GEMINI_RESPONSE_EMPTY", response_issue="empty", finish_reason=finish_reason,
                )
            return response, text, finish_reason
        raise AssertionError("generation hop limit must stop incomplete responses")

    async def _generate_once(
        self,
        schema: type[ResponseT],
        prompt: str,
        video: Path | None,
        fps: float,
        reserve: Callable[[], None],
        cancelled: Cancelled,
    ) -> ResponseT:
        uploaded = None
        uploaded_name = None
        self.operation = "prepare"
        is_audio = video is not None and video.suffix.lower() == ".wav"
        mime_type = "audio/wav" if is_audio else "video/mp4"
        self.last_input_metadata = {
            "requested_model": self.requested_model, "effective_model": self.model,
            "input_type": ("audio" if is_audio else "video") if video is not None else "text",
            "analysis_mode": self.input_mode, "transport": "text",
        }
        try:
            _check_cancelled(cancelled)
            await self.prepare()
            _check_cancelled(cancelled)
            self.last_input_metadata["effective_model"] = self.model
            contents: list[Any] = []
            if video is not None:
                self.operation = "upload"
                if video.stat().st_size >= 2 * 1024**3:
                    raise self._result_error(
                        "解析用の動画区間が大きすぎます。解析区間を短くしてください。",
                        code="GEMINI_VIDEO_TOO_LARGE",
                    )
                _check_cancelled(cancelled)
                inline = await self._inline_video(video, prompt, schema)
                if inline is not None:
                    self.last_input_metadata["transport"] = "inline"
                    # Send the actual prepared clip with the generation input.
                    # There is no separate File URI that can expire or be lost.
                    video_data = {"inline_data": self.types.Blob(data=inline, mime_type=mime_type)}
                else:
                    self.last_input_metadata["transport"] = "files"
                    # A stream keeps Japanese filenames out of ASCII upload
                    # headers and does not hold large videos in memory.
                    with video.open("rb") as stream:
                        uploaded = await self.client.aio.files.upload(
                            file=stream,
                            config=self.types.UploadFileConfig(mime_type=mime_type),
                        )
                    self.operation = "processing"
                    uploaded_name = getattr(uploaded, "name", None)
                    if not uploaded_name:
                        raise self._result_error(
                            "Geminiから送信済み動画の識別情報が返らず、読み込み状況を確認できませんでした。",
                            code="GEMINI_FILE_REFERENCE_MISSING", uploaded=uploaded,
                        )
                    deadline = time.monotonic() + 600

                    def processing_timeout() -> StudioAnalysisError:
                        return self._result_error(
                            "動画の受信処理が時間内に完了しませんでした。途中結果は保存されています。",
                            code="GEMINI_FILE_PROCESSING_TIMEOUT", retryable=True, uploaded=uploaded,
                        )

                    while True:
                        _check_cancelled(cancelled)
                        raw_state = getattr(uploaded, "state", None)
                        raw_state = getattr(raw_state, "value", raw_state)
                        state = "STATE_UNSPECIFIED" if raw_state is None else str(raw_state).upper()
                        if state == "ACTIVE":
                            break
                        if state == "FAILED":
                            raise self._result_error(
                                "Geminiが送信済み動画の読み込みに失敗しました。元動画と途中結果は保存されています。",
                                code="GEMINI_FILE_PROCESSING_FAILED", uploaded=uploaded,
                            )
                        if state not in {"PROCESSING", "STATE_UNSPECIFIED"}:
                            raise self._result_error(
                                "Geminiに送った動画が解析可能な状態になっていません。元動画と途中結果は保存されています。",
                                code="GEMINI_FILE_STATE_INVALID", uploaded=uploaded,
                            )
                        # The API can omit state before processing starts. It
                        # is still pending, not a failed upload. Keep the name
                        # from the upload response even if a later GET omits it.
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise processing_timeout()
                        await asyncio.sleep(min(2, remaining))
                        _check_cancelled(cancelled)
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise processing_timeout()
                        try:
                            uploaded = await asyncio.wait_for(
                                self.client.aio.files.get(name=uploaded_name), timeout=remaining,
                            )
                        except TimeoutError:
                            if time.monotonic() >= deadline:
                                raise processing_timeout() from None
                            raise
                    if not uploaded.uri:
                        raise self._result_error(
                            "Geminiから動画の参照先が返らず、解析を開始できませんでした。",
                            code="GEMINI_FILE_REFERENCE_MISSING", uploaded=uploaded,
                        )
                    video_data = {"file_data": self.types.FileData(file_uri=uploaded.uri, mime_type=mime_type)}
                if is_audio:
                    contents.append(self.types.Part(**video_data))
                else:
                    contents.append(self.types.Part(
                        **video_data, media_processing="STATIC",
                        video_metadata=self.types.VideoMetadata(fps=min(fps, 24.0)),
                    ))
            contents.append(prompt)
            await self._preflight_input(
                contents, schema, has_video=video is not None, uploaded=uploaded, cancelled=cancelled,
            )
            response, text, finish_reason = await self._generate_complete_response(
                contents, schema, reserve, cancelled,
            )
            try:
                value = schema.model_validate_json(text)
            except (ValidationError, ValueError) as error:
                raise self._result_error(
                    "AIの回答形式を確認できません。途中結果を残して停止しました。",
                    code="GEMINI_RESPONSE_INVALID", response_issue="invalid_json", finish_reason=finish_reason,
                ) from error
            if self.model not in self.models_used:
                self.models_used.append(self.model)
            self._live_generation_succeeded = True
            self.last_input_metadata.update({
                "effective_model": self.model,
                "model_version": self._safe_model(getattr(response, "model_version", None)),
                "recovery_events": [dict(event) for event in self.recovery_events],
            })
            return value
        except (asyncio.CancelledError, StudioAnalysisError):
            raise
        except Exception as error:
            # Only allowlisted diagnostic fields are persisted. Provider error
            # messages can contain credentials or request data and stay private.
            if self.operation in {"count_tokens", "generate"} and gemini_input_limit_exceeded(error):
                _, diagnostic = describe_gemini_error(error, operation=self.operation, model=self.model)
                diagnostic["code"] = "GEMINI_INPUT_TOO_LARGE"
                raise StudioInputTooLarge(
                    "この動画区間はモデルの入力上限を超えています。区間を分けて解析します。",
                    diagnostic=diagnostic,
                ) from None
            checks = {}
            if self.operation in {"generate", "count_tokens"} and gemini_http_status(error) == 404:
                try:
                    checks = await self._probe_missing_resource(error, uploaded, operation=self.operation)
                except (asyncio.CancelledError, Exception):
                    # A diagnostic read (including its cancellation) must not
                    # replace the API failure that already occurred.
                    checks = {
                        "resource_kind": gemini_resource_kind(error, operation=self.operation),
                        "model_check": "failed", "file_check": "failed" if uploaded else "not_applicable",
                    }
                self._prepared = False
            message, diagnostic = describe_gemini_error(
                error, operation=self.operation, model=self.model, **checks,
            )
            raise StudioAnalysisError(message, diagnostic=diagnostic) from None
        finally:
            if uploaded_name:
                try:
                    # Cleanup also runs after failed processing, parsing or cancellation.
                    await asyncio.wait_for(self.client.aio.files.delete(name=uploaded_name), timeout=20)
                except BaseException as cleanup_error:
                    if gemini_http_status(cleanup_error) != 404:
                        self.cleanup_warnings.append("Geminiへ送った一時動画の削除を確認できませんでした。")

    async def close(self) -> None:
        await self.client.aio.aclose()


class _Session:
    def __init__(
        self,
        work_dir: Path,
        identity: str,
        settings: StudioSettings,
        api_key: str,
        progress: Progress,
        cancelled: Cancelled,
        backend_factory: BackendFactory | None = None,
    ):
        self.cache_dir = work_dir / "response-cache" / identity
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.budget = _CallBudget(work_dir, settings.max_model_calls)
        _validate_provider(settings)
        if backend_factory is not None:
            self.backend = backend_factory(settings, self.cache_dir)
        elif settings.provider == "gemini":
            self.backend = _GeminiBackend(
                api_key, settings.model, model_recovery=settings.gemini_model_recovery, input_mode=settings.mode
            )
        else:
            raise StudioAnalysisError("ChatGPTへのログインと接続設定が必要です。Geminiへ自動変更はしません。")
        self.progress = progress
        self.cancelled = cancelled
        self.settings = settings
        self.last_input_metadata: dict = {}
        self.models_used: list[str] = []
        self.recovery_events: list[dict] = []

    def _record_input(self, metadata: Any, *, cached: bool) -> None:
        """Keep the model of each successful response, including resumed work.

        The cache identity describes the user's requested model. A recovery can
        use another model for an individual response, so that provenance belongs
        to the response itself and must survive a restart.
        """
        self.last_input_metadata = dict(metadata) if isinstance(metadata, dict) else {}
        actual_model = self.last_input_metadata.get("effective_model")
        if not isinstance(actual_model, str) or not actual_model.strip():
            # Old caches predate per-response provenance. Their original
            # requested model is known; a provider-side redirect is not.
            actual_model = self.settings.model
        if actual_model not in self.models_used:
            self.models_used.append(actual_model)
        events = self.last_input_metadata.get("recovery_events", [])
        if isinstance(events, list):
            for event in events:
                if isinstance(event, dict) and event not in self.recovery_events:
                    self.recovery_events.append(dict(event))
        if cached:
            restore = getattr(self.backend, "restore_cached_model", None)
            if restore is not None:
                restore(self.last_input_metadata)

    def _progress_text(self, message: str, model: str | None = None) -> str:
        if model is None:
            model = getattr(self.backend, "actual_model", None)
        if (
            self.settings.provider == "gemini" and isinstance(model, str)
            and model != self.settings.model.removeprefix("models/")
        ):
            return f"{message}（{model}を使用）"
        return message

    def _operation_progress(self, message: str) -> str:
        operation = getattr(self.backend, "operation", None)
        detail = GEMINI_OPERATIONS.get(operation, "AIの確認を待っています")
        retry = getattr(self.backend, "retry_state", None)
        if isinstance(retry, dict):
            status = retry.get("http_status")
            attempt, maximum = retry.get("attempt"), retry.get("max_attempts")
            deadline = retry.get("next_retry_at")
            if (
                type(status) is int and 100 <= status <= 599
                and type(deadline) in (int, float) and math.isfinite(deadline)
            ):
                remaining = max(0, math.ceil(deadline - time.monotonic()))
                if retry.get("next_action") == "model_fallback":
                    action = f"あと{remaining}秒で別モデルを確認します" if remaining else "別モデルを確認しています"
                    detail = f"{action}（直前のHTTP {status}）"
                elif type(attempt) is int and type(maximum) is int and 2 <= attempt <= maximum <= 200:
                    count = f"自動再送 {attempt - 1}/{maximum - 1}回"
                    if remaining:
                        detail = (
                            f"Geminiの一時エラー（HTTP {status}）。"
                            f"あと{remaining}秒で同じ依頼を再送します・{count}"
                        )
                    else:
                        detail = f"同じ依頼を再送しています・{count}・直前のHTTP {status}"
        return self._progress_text(f"{message}（{detail}）")

    async def request(
        self,
        stage: str,
        schema: type[ResponseT],
        prompt: str,
        video_factory: Callable[[], Awaitable[Path]] | None,
        fps: float,
        message: str,
        fraction: float,
    ) -> tuple[ResponseT, bool]:
        _check_cancelled(self.cancelled)
        self.last_input_metadata = {}
        # Stage IDs grow as long clips are split and reviewed. Keep them in
        # the identity, rather than in Windows filenames with a 260-char limit.
        cache_path = self.cache_dir / f"r-{_digest({'stage': stage, 'prompt': prompt})[:32]}.json"
        legacy_cache = self.cache_dir / f"{stage}-{_digest(prompt)[:20]}.json"
        for saved_path in (cache_path, legacy_cache):
            try:
                payload = json.loads(saved_path.read_text(encoding="utf-8"))
                value = schema.model_validate(payload["result"])
            except (OSError, ValueError, KeyError, TypeError):
                # Missing, invalid or overlong legacy paths are not successful
                # analysis. Preserve old files; fresh output uses the short name.
                continue
            self._record_input(payload.get("input_metadata", {}), cached=not payload.get("inherited_response", False))
            # A progress/store failure must not be mistaken for a corrupt
            # response or delete a valid result the user can resume later.
            await self.progress(self._progress_text(
                f"{message}（保存済みの結果を再利用）",
                self.last_input_metadata.get("effective_model", self.settings.model),
            ), fraction)
            return value, True
        if self.budget.count >= self.budget.limit:
            self.budget.reserve()  # raises the same actionable error without a model request
        await self.progress(self._progress_text(message), fraction)
        prepare = getattr(self.backend, "prepare", None)
        if prepare is not None:
            _check_cancelled(self.cancelled)
            await prepare()
            _check_cancelled(self.cancelled)
            if self._progress_text(message) != message:
                await self.progress(self._progress_text(message), fraction)
        video = await video_factory() if video_factory else None
        _check_cancelled(self.cancelled)
        task = asyncio.create_task(
            self.backend.generate(schema, prompt, video, fps, self.budget.reserve, self.cancelled)
        )
        last_progress_text = self._progress_text(message)
        last_progress_at = time.monotonic()
        try:
            while not task.done():
                done, _ = await asyncio.wait({task}, timeout=2)
                _check_cancelled(self.cancelled)
                if done:
                    break
                # Retry waits can be shorter than the regular heartbeat. Show
                # their changing countdown promptly while keeping this window.
                current_progress = self._operation_progress(message)
                current_time = time.monotonic()
                if current_progress != last_progress_text or current_time - last_progress_at >= 20:
                    await self.progress(current_progress, fraction)
                    last_progress_text, last_progress_at = current_progress, current_time
            value = await task
            metadata = getattr(self.backend, "last_input_metadata", {})
            metadata = dict(metadata) if isinstance(metadata, dict) else {}
            # This counter survives retries and restarts. It orders successful
            # recovery caches even when a model later changes A -> B -> A.
            metadata["model_call_count"] = self.budget.count
            self._record_input(metadata, cached=False)
            _atomic_json(
                cache_path,
                {
                    "prompt_version": PROMPT_VERSION,
                    "result": value.model_dump(),
                    "input_metadata": self.last_input_metadata,
                },
            )
            completed_progress = self._progress_text(message)
            if completed_progress != last_progress_text:
                await self.progress(completed_progress, fraction)
            return value, False
        except asyncio.CancelledError as interrupted:
            retry_error = getattr(self.backend, "last_retry_error", None)
            if isinstance(retry_error, StudioAnalysisError) and isinstance(retry_error.diagnostic, dict):
                # The user can stop a pending recovery without erasing the
                # known API failure or turning cancellation into a failed job.
                interrupted.diagnostic = {
                    **retry_error.diagnostic,
                    "retry_stop_reason": "cancelled",
                }
                interrupted.analysis_stage = self._progress_text(message)
                interrupted.retry_error_message = str(retry_error)
            raise
        finally:
            if not task.done() and not task.cancelling():
                task.cancel()
            try:
                # Settle even a completed child: cancellation can arrive after
                # its failure but before this caller retrieves the result. A
                # known production failure must survive cancellation during
                # diagnostic reads or cleanup and reach the saved job record.
                await task
            except StudioAnalysisError as failure:
                # Keep the actual window as the failed stage, not a countdown
                # that claims another request will still be sent after stopping.
                failure.analysis_stage = self._progress_text(message)
                raise
            except (asyncio.CancelledError, Exception):
                # Keep the caller's existing cancellation/error when the child
                # has no known analysis failure to report.
                pass

    async def close(self) -> None:
        try:
            await self.backend.close()
        except Exception:
            pass


def plan_windows(duration: float, window_seconds: float, overlap_seconds: float) -> list[Span]:
    """Cover the complete source, including a short last interval, with overlap."""
    if not all(math.isfinite(value) for value in (duration, window_seconds, overlap_seconds)):
        raise ValueError("時刻は有限の数で指定してください。")
    if duration <= 0 or window_seconds <= 0 or not 0 <= overlap_seconds < window_seconds:
        raise ValueError("解析区間の設定が不正です。")
    windows: list[Span] = []
    start = 0.0
    while start < duration:
        end = min(start + window_seconds, duration)
        windows.append(Span(start=start, end=end))
        if end >= duration:
            break
        start = end - overlap_seconds
    return windows


def _convert_scan(
    response: _ScanResponse, window: Span, index: int, *, event_prefix: str | None = None,
) -> tuple[dict, list[str]]:
    events = []
    warnings = list(response.warnings)
    duration = window.end - window.start
    for number, event in enumerate(response.events):
        if not 0 <= event.local_start < event.local_end <= duration:
            warnings.append(f"区間{index + 1}の候補{number + 1}は時刻が範囲外のため採用しませんでした。")
            continue
        data = event.model_dump(exclude={"local_start", "local_end"})
        data.update(
            event_id=f"{event_prefix or f'event-{index:05d}'}-{number:03d}",
            start=window.start + event.local_start,
            end=window.start + event.local_end,
        )
        events.append(data)
    return {"start": window.start, "end": window.end, "summary": response.window_summary, "events": events}, warnings


def _candidate_id(source_hash: str, seed_ids: list[str]) -> str:
    return "clip-" + _digest({"source": source_hash, "events": sorted(seed_ids)})[:16]


def gate_candidate(
    detail: _DetailResponse,
    context: Span,
    source_duration: float,
    settings: StudioSettings,
    candidate_id: str,
) -> Candidate:
    """Convert local times once; reject impossible cuts and surface missing context.

    This checks evidence consistency. It does not claim to replace human judgment
    or prove that the model's visual interpretation is correct.
    """
    warnings = list(detail.missing_context)
    segments: list[Span] = []
    evidence: list[Evidence] = []
    invalid = False
    previous_end = -1.0
    for span in detail.segments:
        if not 0 <= span.start < span.end <= context.end - context.start or span.start < previous_end:
            invalid = True
            break
        absolute = Span(start=context.start + span.start, end=context.start + span.end)
        if absolute.end > source_duration:
            invalid = True
            break
        segments.append(absolute)
        previous_end = span.end
    if invalid or not segments:
        segments = []
        warnings.append("切り出し時刻が範囲外・逆順・重複、または区間が空のため書き出せません。")
    for item in detail.evidence:
        absolute_time = context.start + item.time
        if not 0 <= item.time <= context.end - context.start:
            warnings.append("根拠の時刻が確認した動画区間の外にあります。")
            continue
        # FFmpeg trim excludes the frame at end; evidence on that boundary is
        # not part of the exported video and must not prove its ending.
        if not any(span.start <= absolute_time < span.end for span in segments):
            warnings.append("根拠の場面が切り出し範囲に含まれていません。")
            continue
        if not item.description.strip():
            continue
        evidence.append(Evidence(time=absolute_time, description=item.description, phase=item.phase))
    phases = {phase: [item.time for item in evidence if item.phase == phase] for phase in ("setup", "action", "result")}
    intro_only = settings.structure == "intro_conclusion"
    if intro_only:
        if len(segments) != 2 or not any(
            segments[0].start <= opening < segments[0].end
            and segments[1].start <= ending < segments[1].end
            for opening in phases["setup"] for ending in phases["result"]
        ):
            warnings.append("導入と最終結論の2区間に、それぞれの根拠が必要です。")
    elif not all(phases.values()):
        warnings.append("準備・主な動作・結果の3つすべてを確かめる根拠が揃っていません。")
    elif not any(
        setup <= action <= result and setup < result
        for setup in phases["setup"]
        for action in phases["action"]
        for result in phases["result"]
    ):
        warnings.append("準備→動作→結果の時間順を確かめられません。")
    required_text = (detail.setup, detail.result) if intro_only else (detail.setup, detail.action, detail.result)
    if not detail.complete or not all(text.strip() for text in required_text):
        warnings.append("この短編だけで意味が通じる前提と結果を確認できていません。")
    if not detail.starts_before_action:
        warnings.append("動作が始まる前の準備が足りない可能性があります。")
    if not detail.ends_after_result:
        warnings.append("結果が十分に見える前に終わる可能性があります。")
    if not detail.transitions_coherent:
        warnings.append("区間のつなぎ目で話や動作が飛ぶ可能性があります。")
    length = sum(span.end - span.start for span in segments)
    if segments and not settings.min_seconds <= length <= settings.max_seconds:
        warnings.append(
            f"必要な内容を残すと{length:.1f}秒です。指定の{settings.min_seconds:g}〜"
            f"{settings.max_seconds:g}秒に収まりません。途中で自動切断はしていません。"
        )
    if detail.confidence < 0.65:
        warnings.append("映像の読み取りに十分な確かさがありません。")
    if detail.main_relevance < 0.5:
        warnings.append("動画全体の主題との関係が弱い候補です。")
    if segments and context.start > 0 and segments[0].start <= context.start + 0.25:
        warnings.append("確認区間の冒頭に達しています。さらに前に必要な準備がないか確認が必要です。")
    if segments and context.end < source_duration and segments[-1].end >= context.end - 0.25:
        warnings.append("確認区間の末尾に達しています。後続の結果が残っていないか確認が必要です。")
    warnings = list(dict.fromkeys(warnings))
    status: Literal["accepted", "needs_review", "rejected"] = "accepted"
    if not segments:
        status = "rejected"
    elif warnings:
        status = "needs_review"
    return Candidate(
        id=candidate_id,
        title=detail.title,
        reason=detail.reason,
        segments=segments,
        setup=detail.setup,
        action=detail.action,
        result=detail.result,
        main_relevance=detail.main_relevance,
        complete=detail.complete and status == "accepted",
        confidence=detail.confidence,
        evidence=evidence,
        warnings=warnings,
        status=status,
        selected=False,
    )


def _overlap_ratio(left: Candidate, right: Candidate) -> float:
    intersection = sum(
        max(0.0, min(a.end, b.end) - max(a.start, b.start)) for a in left.segments for b in right.segments
    )
    shortest = min(
        sum(span.end - span.start for span in left.segments),
        sum(span.end - span.start for span in right.segments),
    )
    return intersection / shortest if shortest > 0 else 0.0


def rank_candidates(candidates: list[Candidate], maximum: int) -> list[Candidate]:
    status_order = {"accepted": 2, "needs_review": 1, "rejected": 0}
    ranked = sorted(
        candidates,
        key=lambda item: (status_order[item.status], item.main_relevance, item.confidence),
        reverse=True,
    )
    kept: list[Candidate] = []
    selected = 0
    result = []
    for candidate in ranked:
        copy = candidate.model_copy(deep=True)
        duplicate = next((prior for prior in kept if _overlap_ratio(copy, prior) >= 0.65), None)
        if duplicate:
            copy.status = "rejected"
            copy.complete = False
            copy.selected = False
            copy.warnings.append(f"「{duplicate.title}」と場面が重なるため、重複候補として除きました。")
        elif copy.status != "rejected":
            kept.append(copy)
            copy.selected = copy.status == "accepted" and selected < maximum
            if copy.selected:
                selected += 1
        result.append(copy)
    return result


def _analysis_settings(settings: StudioSettings) -> dict:
    # Changing only a budget/render option should allow useful cached work to resume.
    excluded = {"max_model_calls", "layout", "aspect_ratio", "review_export"}
    # The default recovery policy can reuse successful pre-policy responses.
    # Explicitly disabling recovery gets a distinct identity: never replay a
    # response made by an alternate model when the user has forbidden that.
    if settings.provider != "gemini" or settings.gemini_model_recovery:
        excluded.add("gemini_model_recovery")
    # v0.2.1 was Gemini-only. Its unchanged prompts/results stay reusable after
    # upgrading, avoiding fresh API calls merely because provider was added.
    if settings.provider == "gemini":
        excluded.add("provider")
    return settings.model_dump(exclude=excluded)


def observation_compatible(previous: StudioSettings, current: StudioSettings) -> bool:
    """Only reuse observations made with the same media input and analysis focus."""
    fields = ("provider", "model", "mode", "scan_fps", "window_seconds",
              "overlap_seconds", "instructions", "gemini_model_recovery")
    return previous.provider != "manual" and all(
        getattr(previous, key) == getattr(current, key) for key in fields
    )


def _analysis_identity(source_hash: str, settings: StudioSettings) -> str:
    # Preserve the exact identity of already-written v0.3.11/12 caches.
    return _digest({
        "source": source_hash,
        "settings": _analysis_settings(settings),
        "version": PROMPT_VERSION,
        **({"input_version": _input_version(settings)} if settings.provider == "chatgpt" else {}),
    })


def _inherit_observation_cache(previous: Path, destination: Path, cancelled: Cancelled) -> None:
    """Copy saved JSON observations/partitions, never media or request budgets.

    Cache reads still validate the response schema and exact stage/prompt key.
    An incomplete or older-version cache can only supply matching records.
    Do not restore a previous job's recovery state or cumulative request count.
    """
    if previous.resolve() == destination.resolve() or not previous.is_dir():
        return
    destination.mkdir(parents=True, exist_ok=True)
    for path in previous.glob("*.json"):
        _check_cancelled(cancelled)
        target = destination / path.name
        if target.exists():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict) and "result" in payload:
            if payload.get("prompt_version") != PROMPT_VERSION:
                continue
            payload["inherited_response"] = True
        elif not isinstance(payload, (dict, list)):
            continue
        _atomic_json(target, payload)


def _proposal_in_window(proposal: _Proposal, seeds: list[dict], window: Span) -> dict:
    """Reference observations are hints; uploaded video time always starts at zero."""
    data = proposal.model_dump(exclude={"event_ids"})
    observations = []
    duration = window.end - window.start
    for event in seeds:
        if event["start"] >= window.end or event["end"] <= window.start:
            continue
        start, end = event["start"] - window.start, event["end"] - window.start
        item = {**event, "start": start, "end": end}
        if start < 0 or end > duration:
            item["attachment_overlap"] = {"start": max(0.0, start), "end": min(duration, end)}
            item["outside_attachment"] = {"before": start < 0, "after": end > duration}
        observations.append(item)
    data["observations"] = observations
    return data


def _detail_times_valid(detail: _DetailResponse, duration: float) -> bool:
    previous = 0.0
    for span in detail.segments:
        if not previous <= span.start < span.end <= duration:
            return False
        previous = span.end
    return all(
        0 <= item.time < duration
        and any(span.start <= item.time < span.end for span in detail.segments)
        for item in detail.evidence
    )


async def _repair_detail_times(
    session: _Session, detail: _DetailResponse, *, stage: str, prompt: str,
    duration: float, video_factory: Callable[[], Awaitable[Path]] | None,
    fps: float, fraction: float,
) -> _DetailResponse:
    if _detail_times_valid(detail, duration):
        return detail
    corrected, _ = await session.request(
        stage + "-time-repair-v2", _DetailResponse,
        prompt + (
            f"\n前回の回答に範囲外・逆順・不一致の時刻がありました。"
            f"指定された時刻基準の0〜{duration:.9f}秒を再確認し、"
            "映像または観察記録から確認できる範囲だけを返してください。"
            "時刻の推測、数字だけの切り詰め、見えていない根拠の補完は禁止です。"
        ), video_factory, fps, "切り出し時刻と根拠を再確認しています", fraction,
    )
    return corrected if _detail_times_valid(corrected, duration) else detail


def _detail_record(
    detail: _DetailResponse, window: Span, context: Span,
) -> tuple[dict, list[str]]:
    """Convert each observed time once into the common candidate-context clock."""
    record = detail.model_dump()
    offset = window.start - context.start
    duration = window.end - window.start
    issues = []
    spans = []
    previous_end = -1.0
    for span in detail.segments:
        if not 0 <= span.start < span.end <= duration or span.start < previous_end:
            issues.append("詳細観察の区間に範囲外・逆順・重複の時刻があり、全場面の根拠を確認できません。")
            continue
        spans.append({"start": offset + span.start, "end": offset + span.end})
        previous_end = span.end
    evidence = []
    for item in detail.evidence:
        if not 0 <= item.time < duration or not item.description.strip():
            issues.append("詳細観察の根拠に範囲外の時刻または空の内容があります。")
            continue
        converted_time = offset + item.time
        if not any(span["start"] <= converted_time < span["end"] for span in spans):
            issues.append("詳細観察の根拠が観察した場面の範囲に含まれていません。")
            continue
        evidence.append({**item.model_dump(), "time": converted_time})
    record.update(
        window_start=offset, window_end=window.end - context.start,
        segments=spans, evidence=evidence, validation_warnings=list(dict.fromkeys(issues)),
    )
    return record, issues


def _review_timeline(candidate: Candidate) -> list[dict]:
    timeline = []
    output_start = 0.0
    for segment in candidate.segments:
        output_end = output_start + segment.end - segment.start
        timeline.append({"output_start": output_start, "output_end": output_end,
                         "source_start": segment.start, "source_end": segment.end})
        output_start = output_end
    return timeline


def _checked_review(
    response: _ReviewResponse, issues: list[str] | None = None, *, audio_only: bool = False,
) -> _ReviewResponse:
    warnings = list(dict.fromkeys([*response.warnings, *(issues or [])]))
    checks = (response.setup_visible, response.action_visible, response.result_visible,
              (response.framing_ok or audio_only), response.continuity_ok)
    status = response.status
    if status == "passed" and (not all(checks) or warnings):
        status = "needs_review"
        warnings.append("完成動画の確認項目に未確認または問題があるため、自動合格にはしませんでした。")
    return response.model_copy(update={
        "status": status, "warnings": list(dict.fromkeys(warnings)),
        "framing_ok": False if audio_only else response.framing_ok,
    })


def _legacy_marker_exists(path: Path) -> bool:
    """A pre-upgrade marker may exceed the current Windows path limit."""
    try:
        return path.is_file()
    except OSError:
        return False


async def _review_video(
    session: _Session,
    video: Path,
    candidate: Candidate,
    settings: StudioSettings,
    *,
    stage: str,
    message: str,
    fraction: float,
    full_summary: str = "",
) -> tuple[_ReviewResponse, dict]:
    """Review the actual montage, including every seam, within input bounds."""
    from .media import probe

    info = await probe(video)
    fps = min(info.fps, 1.0 if settings.mode == "speech" else settings.detail_fps)
    marker_name = _digest({"stage": stage, "purpose": "use-windows-v1"})[:32]
    split_marker = session.cache_dir / f"m-{marker_name}.json"
    legacy_split_marker = session.cache_dir / f"{stage}-use-windows-v1.json"
    use_windows = split_marker.is_file() or _legacy_marker_exists(legacy_split_marker)
    if info.duration <= video_window_seconds(fps) and not use_windows:
        async def use_video() -> Path:
            return video

        try:
            response, _ = await session.request(
                stage, _ReviewResponse, review_prompt(settings, candidate, info.duration)
                + ("\n元動画全体の要約（参考資料）: " + json.dumps(full_summary, ensure_ascii=False)
                   if full_summary else ""),
                use_video, fps, message, fraction,
            )
            return _checked_review(response, audio_only=settings.mode == "speech"), dict(session.last_input_metadata)
        except StudioInputTooLarge:
            _atomic_json(split_marker, {"split": True})
            use_windows = True

    parts = await request_video_windows(
        session, source=video, context=Span(start=0, end=info.duration), fps=fps,
        stage=f"{stage}-parts-v1", schema=_ReviewWindowResponse,
        prompt=lambda window: review_window_prompt(
            settings, candidate, info.duration, window.start, window.end, _review_timeline(candidate),
        ),
        message=message, fraction=fraction, overlap=10.0, force_split=use_windows,
    )
    observations = []
    inputs = []
    issues = []
    all_evidence: list[dict] = []
    for part, window, cached, metadata in parts:
        evidence = []
        for item in part.evidence:
            if not 0 <= item.time < window.end - window.start or not item.description.strip():
                issues.append("完成動画の部分確認に範囲外の根拠時刻または空の内容があります。")
                continue
            evidence.append({**item.model_dump(), "time": window.start + item.time})
        observations.append({**part.model_dump(exclude={"evidence"}), "start": window.start,
                             "end": window.end, "evidence": evidence})
        all_evidence.extend(evidence)
        issues.extend(part.warnings)
        if settings.mode != "speech" and not part.framing_ok:
            issues.append("完成動画の一部で、必要な内容が画角に収まることを確認できません。")
        if not part.continuity_ok:
            issues.append("完成動画の一部で、動作や説明のつながりを確認できません。")
        inputs.append({"start": window.start, "end": window.end, "cached": cached, "input": metadata})
    beginning = next((part for part, window, _, _ in parts if window.start == 0), None)
    ending = next((part for part, window, _, _ in reversed(parts) if window.end == info.duration), None)
    if beginning is None or not beginning.opening_clear:
        issues.append("実際につないだ動画の冒頭で必要な前提を確認できません。")
    if ending is None or not ending.ending_clear:
        issues.append("実際につないだ動画の末尾で結果と必要な余韻を確認できません。")
    phases = {phase: [item["time"] for item in all_evidence if item["phase"] == phase]
              for phase in ("setup", "action", "result")}
    if settings.structure == "intro_conclusion":
        ordered_evidence = any(
            setup < result for setup in phases["setup"] for result in phases["result"]
        )
    else:
        ordered_evidence = any(
            setup <= action <= result and setup < result
            for setup in phases["setup"] for action in phases["action"] for result in phases["result"]
        )
    if not ordered_evidence:
        issues.append("実際につないだ動画で、指定構成の根拠と時間順が揃っていません。")
    response, _ = await session.request(
        f"{stage}-merge-v1", _ReviewResponse,
        review_merge_prompt(settings, candidate, info.duration, observations)
        + ("\n元動画全体の要約（参考資料）: " + json.dumps(full_summary, ensure_ascii=False)
           if full_summary else ""),
        None, fps, "確認した映像全体のつながりを整理しています", fraction,
    )
    metadata = {"input_type": "windowed_audio" if settings.mode == "speech" else "windowed_video",
                "duration": info.duration, "fps": None if settings.mode == "speech" else fps,
                "windows": inputs, "merge": dict(session.last_input_metadata)}
    return _checked_review(response, issues, audio_only=settings.mode == "speech"), metadata


async def _detail_in_windows(
    session: _Session,
    source: Path,
    context: Span,
    source_duration: float,
    fps: float,
    settings: StudioSettings,
    theme: str,
    proposal: _Proposal,
    seeds: list[dict],
    candidate_id: str,
    message: str,
    fraction: float,
    *,
    force_split: bool = False,
    full_summary: str = "",
) -> tuple[Candidate, list[str]]:
    from .media import make_analysis_montage

    # Review the neighborhoods of the selected scenes, not the entire gap
    # between a question at the beginning and its answer near the end.
    padding = max(5.0, min(20.0, settings.max_seconds * 0.25))
    neighborhoods: list[Span] = []
    for event in sorted(seeds, key=lambda item: item["start"]):
        start = max(context.start, event["start"] - padding)
        end = min(context.end, event["end"] + padding)
        if neighborhoods and start <= neighborhoods[-1].end:
            neighborhoods[-1] = Span(start=neighborhoods[-1].start, end=max(end, neighborhoods[-1].end))
        else:
            neighborhoods.append(Span(start=start, end=end))
    parts = []
    for number, neighborhood in enumerate(neighborhoods):
        parts.extend(await request_video_windows(
            session, source=source, context=neighborhood, fps=fps,
            stage=f"detail-{candidate_id}-observe-v2-{number}", schema=_DetailResponse,
            prompt=lambda window: detail_window_prompt(
                settings, window.end - window.start, theme,
                {**_proposal_in_window(proposal, seeds, window), "whole_video_summary": full_summary},
            ),
            message=message, fraction=fraction, force_split=force_split and len(neighborhoods) == 1,
        ))
    records = []
    issues = []
    notes = []
    for part, window, _, metadata in parts:
        if not _detail_times_valid(part, window.end - window.start):
            from .media import make_analysis_audio_clip, make_analysis_clip

            repair_stage = f"detail-{candidate_id}-repair-{_digest(window.model_dump())[:20]}"
            repair_path = session.cache_dir / f"v-{_digest(repair_stage)[:32]}.mp4"

            async def repair_video(w: Span = window, path: Path = repair_path) -> Path:
                if settings.mode == "speech":
                    return await make_analysis_audio_clip(source, path, w.start, w.end)
                return await make_analysis_clip(source, path, w.start, w.end, fps)

            previous_part = part
            part = await _repair_detail_times(
                session, part, stage=repair_stage,
                prompt=detail_window_prompt(
                    settings, window.end - window.start, theme,
                    {**_proposal_in_window(proposal, seeds, window), "whole_video_summary": full_summary},
                ),
                duration=window.end - window.start, video_factory=repair_video, fps=fps, fraction=fraction,
            )
            if part is not previous_part:
                metadata = dict(session.last_input_metadata)
        record, record_issues = _detail_record(part, window, context)
        records.append(record)
        issues.extend(record_issues)
        note = _image_input_note(metadata, settings.detail_fps)
        if note:
            notes.append(f"候補「{proposal.title}」の再確認 {window.start:g}〜{window.end:g}秒: " + note)
    merge_prompt = detail_merge_prompt(
        settings, context.end - context.start, theme,
        {**proposal.model_dump(exclude={"event_ids"}), "whole_video_summary": full_summary}, records,
    )
    detail, _ = await session.request(
        f"detail-{candidate_id}-merge-v2", _DetailResponse, merge_prompt,
        None, fps, "全区間で確認した準備・動作・結果をつないでいます", fraction,
    )
    detail = await _repair_detail_times(
        session, detail, stage=f"detail-{candidate_id}-merge-v2", prompt=merge_prompt,
        duration=context.end - context.start, video_factory=None, fps=fps, fraction=fraction,
    )
    for span in detail.segments:
        # Do not create footage out of unobserved gaps between selected scenes.
        if not any(
            neighborhood.start <= context.start + span.start
            and context.start + span.end <= neighborhood.end
            for neighborhood in neighborhoods
        ):
            issues.append("詳細確認していない時間帯を含む切り出しは採用できません。")
    invalid_anchors = False
    if settings.structure == "intro_conclusion":
        anchors = sorted(seeds, key=lambda item: item["start"])
        if len(detail.segments) != 2 or not all(
            context.start + span.start < anchor["end"]
            and context.start + span.end > anchor["start"]
            for span, anchor in zip(detail.segments, anchors)
        ):
            invalid_anchors = True
            issues.append("元動画の導入と最終結論の両方に対応する2区間を確認できません。")
    observed_evidence = [item for record in records for item in record["evidence"]]
    for evidence in detail.evidence:
        if not any(item["phase"] == evidence.phase and abs(item["time"] - evidence.time) <= 0.001
                   for item in observed_evidence):
            issues.append("統合候補の根拠に、詳細観察で確認されていない時刻または段階が含まれています。")
    if issues:
        detail = detail.model_copy(update={"missing_context": list(dict.fromkeys([*detail.missing_context, *issues]))})
    candidate = gate_candidate(detail, context, source_duration, settings, candidate_id)
    if invalid_anchors or any(not any(
        neighborhood.start <= span.start and span.end <= neighborhood.end
        for neighborhood in neighborhoods
    ) for span in candidate.segments):
        candidate = candidate.model_copy(update={
            "segments": [], "evidence": [], "status": "rejected", "complete": False,
        })
    duration = sum(segment.end - segment.start for segment in candidate.segments)
    if candidate.segments and settings.min_seconds <= duration <= settings.max_seconds:
        montage_name = _digest({"candidate": candidate_id, "purpose": "montage-v1"})[:32]
        montage = session.cache_dir / f"v-{montage_name}.mp4"
        await session.progress("選んだ場面を実際につなぎ、前提と結果が残るか確認しています", fraction)
        await make_analysis_montage(source, montage, candidate, settings)
        review, _ = await _review_video(
            session, montage, candidate, settings, stage=f"detail-{candidate_id}-coherence-v1",
            message="つないだ映像の準備・動作・結果を確認しています", fraction=fraction, full_summary=full_summary,
        )
        if review.status != "passed":
            candidate.warnings = list(dict.fromkeys([
                *candidate.warnings, "つないだ映像の確認: " + review.reason, *review.warnings,
            ]))
            candidate.status = "needs_review"
            candidate.complete = False
    return candidate, notes


async def analyze_video(
    source: Path,
    work_dir: Path,
    settings: StudioSettings,
    api_key: str,
    progress: Progress,
    cancelled: Cancelled,
    *,
    backend_factory: BackendFactory | None = None,
    observation_settings: StudioSettings | None = None,
    observation_work_dir: Path | None = None,
) -> AnalysisReport:
    from .media import make_analysis_audio_clip, make_analysis_clip, probe

    _validate_provider(settings)
    source = Path(source).resolve()
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    _check_cancelled(cancelled)
    info = await probe(source)
    if settings.mode == "speech" and not info.has_audio:
        raise StudioAnalysisError("元動画に音声がありません。「映像だけ」を選んで作り直してください。")
    await progress("元動画を確認しています", 0.01)
    source_hash = await asyncio.to_thread(_file_hash, source, cancelled)
    identity = _analysis_identity(source_hash, settings)
    scan_settings = (
        observation_settings if observation_settings is not None
        and observation_compatible(observation_settings, settings) else settings
    )
    scan_identity = _analysis_identity(source_hash, scan_settings)
    session = _Session(work_dir, identity, settings, api_key, progress, cancelled, backend_factory)
    detail_cache = session.cache_dir
    scan_cache = work_dir / "response-cache" / scan_identity
    windows = plan_windows(info.duration, settings.window_seconds, settings.overlap_seconds)
    scans: list[dict] = []
    coverage: list[dict] = []
    warnings: list[str] = []
    scan_fps = min(info.fps, 1.0 if settings.mode == "speech" else settings.scan_fps)
    try:
        session.cache_dir = scan_cache
        scan_cache.mkdir(parents=True, exist_ok=True)
        if observation_work_dir is not None and observation_settings is not None and observation_compatible(
            observation_settings, settings
        ):
            await progress("保存済みの全編観察記録を引き継いでいます", 0.02)
            await asyncio.to_thread(
                _inherit_observation_cache,
                observation_work_dir / "response-cache" / scan_identity,
                scan_cache,
                cancelled,
            )
        for index, window in enumerate(windows):
            _check_cancelled(cancelled)
            parts = await request_video_windows(
                session, source=source, context=window, fps=scan_fps,
                stage=f"scan-{index:05d}", schema=_ScanResponse,
                prompt=lambda part, original=window, number=index: (
                    scan_prompt(scan_settings, part.end - part.start, number, len(windows))
                    + ("\n入力上限に合わせ、この区間をさらに分割しています。前後も重なり付きで確認します。"
                       if part != original else "")
                ),
                message=f"全編を確認しています {index + 1}/{len(windows)}区間",
                fraction=0.05 + 0.45 * index / len(windows), overlap=settings.overlap_seconds,
                preserve_single_stage=True,
            )
            for response, part, cached, metadata in parts:
                prefix = None if part == window else f"event-{index:05d}-{_digest(part.model_dump())[:12]}"
                invalid = sum(
                    not 0 <= event.local_start < event.local_end <= part.end - part.start
                    for event in response.events
                )
                if invalid:
                    repair_stage = f"scan-repair-{index}-{_digest(part.model_dump())[:20]}"
                    repair_path = session.cache_dir / f"v-{_digest(repair_stage)[:32]}.mp4"

                    async def repair_video(w: Span = part, path: Path = repair_path) -> Path:
                        if settings.mode == "speech":
                            return await make_analysis_audio_clip(source, path, w.start, w.end)
                        return await make_analysis_clip(source, path, w.start, w.end, scan_fps)

                    corrected, repair_cached = await session.request(
                        repair_stage, _ScanResponse,
                        scan_prompt(scan_settings, part.end - part.start, index, len(windows))
                        + "\n前回は範囲外の時刻がありました。実際の添付をもう一度観察してください。"
                        + f" 添付開始は0秒、最後は{part.end - part.start:.6f}秒です。"
                          " 時刻を推測や補正せず、実際に確認した添付内の経過秒を返してください。",
                        repair_video, scan_fps,
                        f"全編確認 {index + 1}/{len(windows)}：範囲外の時刻を再確認しています",
                        0.05 + 0.45 * index / len(windows),
                    )
                    # Never replace valid observations with an empty or less
                    # complete retry merely because its invalid count is zero.
                    valid_before = len(response.events) - invalid
                    invalid_after = sum(
                        not 0 <= event.local_start < event.local_end <= part.end - part.start
                        for event in corrected.events
                    )
                    if invalid_after < invalid and len(corrected.events) - invalid_after >= valid_before:
                        response, metadata = corrected, dict(session.last_input_metadata)
                    cached = cached and repair_cached
                scan, scan_warnings = _convert_scan(response, part, index, event_prefix=prefix)
                scans.append(scan)
                warnings.extend(scan_warnings)
                note = _image_input_note(metadata, settings.scan_fps)
                if note:
                    warnings.append(f"全編確認 {part.start:g}〜{part.end:g}秒: " + note)
                coverage.append(
                    {"start": part.start, "end": part.end, "fps": None if settings.mode == "speech" else scan_fps,
                     "status": "analyzed", "cached": cached, "provider": settings.provider, "input": metadata}
                )
        # Compose with the NEW editorial settings. Full-video observations
        # are separate from proposals, detailed checks and the completed clip.
        session.cache_dir = detail_cache
        synthesis, _ = await session.request(
            "theme",
            _SynthesisResponse,
            synthesis_prompt(settings, scans),
            None,
            settings.scan_fps,
            "全編の主題と見どころのつながりを整理しています",
            0.52,
        )
        warnings.extend(synthesis.warnings)
        events = {event["event_id"]: event for scan in scans for event in scan["events"]}
        candidates = []
        proposals: list[_Proposal] = []
        seen_proposals: set[tuple[str, ...]] = set()
        for proposal in synthesis.priorities:
            key = tuple(sorted(set(proposal.event_ids)))
            if key in seen_proposals:
                continue
            seen_proposals.add(key)
            proposals.append(proposal.model_copy(update={"event_ids": list(key)}))
        proposals = proposals[: min(settings.max_clips * 2, 16)]
        for index, proposal in enumerate(proposals):
            _check_cancelled(cancelled)
            if sum(item.selected for item in rank_candidates(candidates, settings.max_clips)) >= settings.max_clips:
                break
            if not proposal.event_ids or any(event_id not in events for event_id in proposal.event_ids):
                warnings.append(f"候補「{proposal.title}」の参照場面が確認できないため採用しませんでした。")
                continue
            seeds = sorted((events[event_id] for event_id in proposal.event_ids), key=lambda event: event["start"])
            if settings.structure == "intro_conclusion" and (
                len(seeds) != 2 or seeds[0]["end"] > seeds[1]["start"]
                or seeds[0]["start"] >= info.duration / 3 or seeds[1]["end"] <= info.duration * 2 / 3
            ):
                warnings.append(f"候補「{proposal.title}」は動画冒頭と末尾の異なる場面を参照していません。")
                continue
            padding = max(5.0, min(20.0, settings.max_seconds * 0.25))
            context = Span(
                start=max(0.0, min(event["start"] for event in seeds) - padding),
                end=min(info.duration, max(event["end"] for event in seeds) + padding),
            )
            candidate_id = _candidate_id(source_hash, proposal.event_ids)
            video_name = _digest({"candidate": candidate_id, "purpose": "detail"})[:32]
            output = session.cache_dir / f"v-{video_name}.mp4"
            fps = min(info.fps, 1.0 if settings.mode == "speech" else settings.detail_fps)
            marker_name = _digest({"candidate": candidate_id, "purpose": "detail-use-windows-v1"})[:32]
            split_marker = session.cache_dir / f"m-{marker_name}.json"
            legacy_split_marker = session.cache_dir / f"detail-{candidate_id}-use-windows-v1.json"
            use_windows = split_marker.is_file() or _legacy_marker_exists(legacy_split_marker)
            message = f"準備・動作・結果を詳しく確認しています {index + 1}/{len(proposals)}候補"
            fraction = 0.57 + 0.38 * index / max(1, len(proposals))

            async def make_detail(w: Span = context, path: Path = output) -> Path:
                if settings.mode == "speech":
                    return await make_analysis_audio_clip(source, path, w.start, w.end)
                return await make_analysis_clip(source, path, w.start, w.end, fps)

            # Convert proposal references to LOCAL time for the detail model as well.
            if (settings.structure != "intro_conclusion"
                    and context.end - context.start <= video_window_seconds(fps) and not use_windows):
                try:
                    direct_prompt = detail_prompt(
                        settings, context.end - context.start, synthesis.theme,
                        {**_proposal_in_window(proposal, seeds, context), "whole_video_summary": synthesis.summary},
                    )
                    detail, _ = await session.request(
                        "detail-" + candidate_id, _DetailResponse, direct_prompt,
                        make_detail, fps, message, fraction,
                    )
                    detail = await _repair_detail_times(
                        session, detail, stage="detail-" + candidate_id, prompt=direct_prompt,
                        duration=context.end - context.start, video_factory=make_detail, fps=fps, fraction=fraction,
                    )
                    note = _image_input_note(session.last_input_metadata, settings.detail_fps)
                    if note:
                        warnings.append(f"候補「{proposal.title}」の再確認: " + note)
                    candidate = gate_candidate(detail, context, info.duration, settings, candidate_id)
                    needs_global_review = settings.structure == "whole" and settings.mode != "visual"
                    if candidate.status == "accepted" and (len(candidate.segments) > 1 or needs_global_review):
                        from .media import make_analysis_montage

                        montage_name = _digest({"candidate": candidate_id, "purpose": "direct-montage-v2"})[:32]
                        montage = session.cache_dir / f"v-{montage_name}.mp4"
                        await make_analysis_montage(source, montage, candidate, settings)
                        review, _ = await _review_video(
                            session, montage, candidate, settings, stage=f"detail-{candidate_id}-coherence-v2",
                            message="つないだ映像と全編の結論を照合しています", fraction=fraction,
                            full_summary=synthesis.summary,
                        )
                        if review.status != "passed":
                            candidate.status, candidate.complete = "needs_review", False
                            candidate.warnings.extend([review.reason, *review.warnings])
                    candidates.append(candidate)
                    continue
                except StudioInputTooLarge:
                    _atomic_json(split_marker, {"split": True})
                    use_windows = True
            candidate, notes = await _detail_in_windows(
                session, source, context, info.duration, fps, settings, synthesis.theme,
                proposal, seeds, candidate_id, message, fraction, force_split=use_windows,
                full_summary=synthesis.summary,
            )
            candidates.append(candidate)
            warnings.extend(notes)
        ranked_all = rank_candidates(candidates, settings.max_clips)
        # Internal alternatives are never additional public candidates.
        ranked = [
            candidate for candidate in ranked_all
            if candidate.status != "rejected"
            and (settings.structure != "intro_conclusion" or candidate.status == "accepted")
            and settings.min_seconds
            <= sum(span.end - span.start for span in candidate.segments) <= settings.max_seconds
        ][:settings.max_clips]
        if len(ranked) < len(ranked_all):
            warnings.append("指定本数を超える案や、条件を満たさない案は候補一覧から除きました。")
            for candidate in ranked_all:
                if candidate not in ranked and candidate.status != "accepted":
                    warnings.extend(f"不採用「{candidate.title}」: {reason}" for reason in candidate.warnings)
        if not any(candidate.status == "accepted" for candidate in ranked):
            warnings.append("自動採用できる候補はありませんでした。要確認の理由を確認してください。")
        warnings.extend(session.backend.cleanup_warnings)
        if settings.mode == "speech":
            warnings.append("音声だけで内容とつながりを確認しました。映像や画角はAIで確認していません。")
        else:
            warnings.append(
                f"全編確認は最大{settings.scan_fps:g}fps、候補の再確認は最大{settings.detail_fps:g}fpsです。"
                "フレーム間の短い動作は見落とす場合があります。"
            )
            if settings.mode == "visual":
                warnings.append("映像だけで分析しました。音声・発話の内容はAIで確認していません。")
        report = AnalysisReport(
            theme=synthesis.theme,
            summary=synthesis.summary,
            candidates=ranked,
            warnings=list(dict.fromkeys(warnings)),
            coverage=coverage,
            model_calls=session.budget.count,
            models_used=list(session.models_used),
            recovery_events=list(session.recovery_events),
        )
        _atomic_json(work_dir / "analysis-report.json", report.model_dump())
        await progress("候補と、採用・要確認の理由をまとめました", 1.0)
        return report
    finally:
        await session.close()


async def review_export(
    video: Path,
    candidate: Candidate,
    settings: StudioSettings,
    api_key: str,
    work_dir: Path,
    progress: Progress,
    cancelled: Cancelled,
    *,
    backend_factory: BackendFactory | None = None,
) -> dict:
    """Review the actual rendered result; share the job's cumulative call budget."""
    from .media import probe

    if not settings.review_export:
        return {
            "status": "needs_review",
            "reason": "完成動画のAI確認を省略しています。再生して確認してください。",
            "warnings": ["完成動画のAI確認は未実施です。"],
            "model_calls": 0,
            "total_model_calls": _CallBudget(Path(work_dir), settings.max_model_calls).count,
        }
    _validate_provider(settings)
    _check_cancelled(cancelled)
    video = Path(video).resolve()
    work_dir = Path(work_dir)
    await probe(video)
    fingerprint = await asyncio.to_thread(_file_hash, video, cancelled)
    excluded_settings = {"max_model_calls"}
    if settings.provider == "gemini":
        excluded_settings.add("provider")
    if settings.provider != "gemini" or settings.gemini_model_recovery:
        excluded_settings.add("gemini_model_recovery")
    identity = _digest(
        {
            "export": fingerprint,
            "candidate": candidate.model_dump(),
            "settings": settings.model_dump(exclude=excluded_settings),
            "version": PROMPT_VERSION,
            **({"input_version": _input_version(settings)} if settings.provider == "chatgpt" else {}),
        }
    )
    session = _Session(work_dir, identity, settings, api_key, progress, cancelled, backend_factory)
    before = session.budget.count
    try:
        response, input_metadata = await _review_video(
            session, video, candidate, settings, stage="export-review",
            message="書き出した動画の内容とつながりを確認しています", fraction=0.95,
        )
        warnings = list(response.warnings) + session.backend.cleanup_warnings
        status = response.status
        if status == "passed" and warnings:
            status = "needs_review"
        note = _image_input_note(input_metadata, settings.detail_fps)
        if note:
            warnings.append(note)
        if settings.mode == "speech":
            warnings.append("音声のみの確認です。映像・画角は再生してご確認ください。")
        elif settings.mode == "visual":
            warnings.append("映像のみの確認です。音声は確認していません。")
        result = {
            "status": status,
            "analysis_mode": settings.mode,
            "reason": response.reason,
            "warnings": list(dict.fromkeys(warnings)),
            "model_calls": session.budget.count - before,
            "total_model_calls": session.budget.count,
            "input": input_metadata,
            "model": session.last_input_metadata.get("effective_model") or settings.model,
            "models_used": list(session.models_used),
            "recovery_events": list(session.recovery_events),
        }
        _atomic_json(session.cache_dir / "review-result.json", result)
        return result
    finally:
        await session.close()
