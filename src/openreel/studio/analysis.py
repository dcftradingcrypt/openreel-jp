"""Resumable video-content analysis, independent of audience engagement.

The public report always uses original-video seconds. Gemini sees small files
starting at zero; their private response times are converted exactly once here.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import threading
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Literal, Protocol, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .gemini_catalog import GEMINI_API_BASE_URL, GEMINI_API_VERSION
from .gemini_errors import (
    GEMINI_OPERATIONS,
    describe_gemini_error,
    gemini_http_status,
    gemini_resource_kind,
    gemini_result_diagnostic,
)
from .models import AnalysisReport, Candidate, Evidence, Span, StudioSettings
from .prompts import PROMPT_VERSION, detail_prompt, review_prompt, scan_prompt, synthesis_prompt

Progress = Callable[[str, float], Awaitable[None]]
Cancelled = Callable[[], bool]
ResponseT = TypeVar("ResponseT", bound=BaseModel)
_BUDGET_LOCK = threading.Lock()
_GEMINI_MODEL_TIMEOUT = 30
_GEMINI_PROBE_TIMEOUT = 10


class StudioAnalysisError(RuntimeError):
    """A safe, user-facing failure; never contains API credentials or raw responses."""

    def __init__(self, message: str, *, diagnostic: dict | None = None):
        super().__init__(message)
        self.diagnostic = diagnostic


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


def _atomic_json(path: Path, value: dict) -> None:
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
    def __init__(self, api_key: str, model: str):
        self.model = model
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
            self.operation = "model_check"
            try:
                model = await asyncio.wait_for(
                    self.client.aio.models.get(model=self.model), timeout=_GEMINI_MODEL_TIMEOUT,
                )
            except asyncio.CancelledError:
                raise
            except Exception as error:
                message, diagnostic = describe_gemini_error(
                    error, operation="model_check", model=self.model,
                    model_check="not_found" if gemini_http_status(error) == 404 else "failed",
                )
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
            self._prepared = True

    async def _probe_missing_resource(self, error: BaseException, uploaded: Any) -> dict[str, str]:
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
        kind = gemini_resource_kind(error, operation="generate")
        # The GET observations are useful evidence about these separate
        # operations. They do not establish what the original generation route
        # could not find; even a text-only request can fail at its endpoint.
        return {"resource_kind": kind, "model_check": model_check, "file_check": file_check}

    async def generate(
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
        try:
            _check_cancelled(cancelled)
            await self.prepare()
            _check_cancelled(cancelled)
            contents: list[Any] = []
            if video is not None:
                self.operation = "upload"
                if video.stat().st_size >= 2 * 1024**3:
                    raise self._result_error(
                        "解析用の動画区間が大きすぎます。解析区間を短くしてください。",
                        code="GEMINI_VIDEO_TOO_LARGE",
                    )
                _check_cancelled(cancelled)
                # Paths cause google-genai to put the basename in an ASCII HTTP
                # header. A binary stream supports Japanese filenames without
                # sending a local filename or holding the whole video in memory.
                with video.open("rb") as stream:
                    uploaded = await self.client.aio.files.upload(
                        file=stream,
                        config=self.types.UploadFileConfig(mime_type="video/mp4"),
                    )
                self.operation = "processing"
                uploaded_name = getattr(uploaded, "name", None)
                if not uploaded_name:
                    raise self._result_error(
                        "Geminiから送信済み動画の識別情報が返らず、読み込み状況を確認できませんでした。",
                        code="GEMINI_FILE_REFERENCE_MISSING", uploaded=uploaded,
                    )
                deadline = time.monotonic() + 600
                while str(getattr(uploaded.state, "value", uploaded.state)).upper() == "PROCESSING":
                    _check_cancelled(cancelled)
                    if time.monotonic() >= deadline:
                        raise self._result_error(
                            "動画の受信処理が時間内に完了しませんでした。途中結果は保存されています。",
                            code="GEMINI_FILE_PROCESSING_TIMEOUT", retryable=True, uploaded=uploaded,
                        )
                    await asyncio.sleep(2)
                    uploaded = await self.client.aio.files.get(name=uploaded_name)
                state = str(getattr(uploaded.state, "value", uploaded.state)).upper()
                if state == "FAILED":
                    raise self._result_error(
                        "Geminiが送信済み動画の読み込みに失敗しました。元動画と途中結果は保存されています。",
                        code="GEMINI_FILE_PROCESSING_FAILED", uploaded=uploaded,
                    )
                if state != "ACTIVE":
                    raise self._result_error(
                        "Geminiに送った動画が解析可能な状態になっていません。元動画と途中結果は保存されています。",
                        code="GEMINI_FILE_STATE_INVALID", uploaded=uploaded,
                    )
                if not uploaded.uri:
                    raise self._result_error(
                        "Geminiから動画の参照先が返らず、解析を開始できませんでした。",
                        code="GEMINI_FILE_REFERENCE_MISSING", uploaded=uploaded,
                    )
                contents.append(
                    self.types.Part(
                        file_data=self.types.FileData(file_uri=uploaded.uri, mime_type="video/mp4"),
                        media_processing="STATIC",
                        video_metadata=self.types.VideoMetadata(fps=min(fps, 24.0)),
                    )
                )
            contents.append(prompt)
            _check_cancelled(cancelled)
            self.operation = "generate"
            reserve()
            response = await self.client.aio.models.generate_content(
                model=self.model,
                contents=contents,
                config=self.types.GenerateContentConfig(
                    response_mime_type="application/json",
                    # Our strict Pydantic schemas contain additionalProperties.
                    # Gemini's legacy OpenAPI responseSchema does not support it;
                    # send JSON Schema through its dedicated field instead.
                    response_json_schema=schema.model_json_schema(),
                    # Every inference request must have its own budget reservation.
                    automatic_continuation=False,
                ),
            )
            self.operation = "response"
            finish_reasons = {
                str(getattr(candidate.finish_reason, "value", candidate.finish_reason)).upper()
                for candidate in (getattr(response, "candidates", None) or [])
            }
            if "MAX_TOKENS" in finish_reasons:
                raise self._result_error(
                    "Geminiの回答が出力量の上限で途切れたため、解析結果を確定できませんでした。"
                    "途中結果は保存されています。",
                    code="GEMINI_OUTPUT_LIMIT", response_issue="incomplete", finish_reason="MAX_TOKENS",
                )
            if "CONTINUATION" in finish_reasons:
                raise self._result_error(
                    "Geminiの回答が途中で終了したため、解析結果を確定できませんでした。"
                    "途中結果は保存されています。",
                    code="GEMINI_RESPONSE_INCOMPLETE", response_issue="incomplete", finish_reason="CONTINUATION",
                )
            finish_reason = next(iter(finish_reasons)) if len(finish_reasons) == 1 else "UNKNOWN"
            block_reason = getattr(getattr(response, "prompt_feedback", None), "block_reason", None)
            block_reason = getattr(block_reason, "value", block_reason)
            if block_reason and block_reason != "BLOCKED_REASON_UNSPECIFIED":
                raise self._result_error(
                    "Geminiが入力を受け付けなかったため、解析結果を取得できませんでした。",
                    code="GEMINI_RESPONSE_BLOCKED", response_issue="blocked", block_reason=block_reason,
                )
            unsuccessful_reasons = finish_reasons - {"STOP", "FINISH_REASON_UNSPECIFIED", "NONE", ""}
            if unsuccessful_reasons:
                # A safety rejection or another aborted candidate can still
                # contain parseable JSON. Its finish state takes precedence.
                # Retain compatibility with older responses omitting the field.
                raise self._result_error(
                    "Geminiの回答が正常に完了していないため、解析結果として採用できませんでした。"
                    "途中結果は保存されています。",
                    code="GEMINI_RESPONSE_INCOMPLETE", response_issue="incomplete",
                    finish_reason=sorted(unsuccessful_reasons)[0],
                )
            text = response.text
            if not text or not text.strip():
                raise self._result_error(
                    "AIから解析結果が返りませんでした。候補0件としては扱いません。",
                    code="GEMINI_RESPONSE_EMPTY", response_issue="empty", finish_reason=finish_reason,
                )
            try:
                return schema.model_validate_json(text)
            except (ValidationError, ValueError) as error:
                raise self._result_error(
                    "AIの回答形式を確認できません。途中結果を残して停止しました。",
                    code="GEMINI_RESPONSE_INVALID", response_issue="invalid_json", finish_reason=finish_reason,
                ) from error
        except (asyncio.CancelledError, StudioAnalysisError):
            raise
        except Exception as error:
            # Only allowlisted diagnostic fields are persisted. Provider error
            # messages can contain credentials or request data and stay private.
            checks = {}
            if self.operation == "generate" and gemini_http_status(error) == 404:
                try:
                    checks = await self._probe_missing_resource(error, uploaded)
                except (asyncio.CancelledError, Exception):
                    # A diagnostic read (including its cancellation) must not
                    # replace the API failure that already occurred.
                    checks = {
                        "resource_kind": gemini_resource_kind(error, operation="generate"),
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
                except BaseException:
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
            self.backend = _GeminiBackend(api_key, settings.model)
        else:
            raise StudioAnalysisError("ChatGPTへのログインと接続設定が必要です。Geminiへ自動変更はしません。")
        self.progress = progress
        self.cancelled = cancelled
        self.last_input_metadata: dict = {}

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
        cache_path = self.cache_dir / f"{stage}-{_digest(prompt)[:20]}.json"
        if cache_path.exists():
            try:
                payload = json.loads(cache_path.read_text(encoding="utf-8"))
                value = schema.model_validate(payload["result"])
                metadata = payload.get("input_metadata", {})
                self.last_input_metadata = metadata if isinstance(metadata, dict) else {}
                await self.progress(f"{message}（保存済みの結果を再利用）", fraction)
                return value, True
            except (OSError, ValueError, KeyError, TypeError):
                # A corrupt cache must not be treated as successful analysis.
                cache_path.unlink(missing_ok=True)
        if self.budget.count >= self.budget.limit:
            self.budget.reserve()  # raises the same actionable error without a model request
        await self.progress(message, fraction)
        prepare = getattr(self.backend, "prepare", None)
        if prepare is not None:
            _check_cancelled(self.cancelled)
            await prepare()
            _check_cancelled(self.cancelled)
        video = await video_factory() if video_factory else None
        _check_cancelled(self.cancelled)
        task = asyncio.create_task(
            self.backend.generate(schema, prompt, video, fps, self.budget.reserve, self.cancelled)
        )
        try:
            while not task.done():
                done, _ = await asyncio.wait({task}, timeout=2)
                _check_cancelled(self.cancelled)
                if done:
                    break
                # Poll cancellation often; send a heartbeat only every ~20 seconds.
                if int(time.monotonic()) % 20 < 2:
                    operation = getattr(self.backend, "operation", None)
                    detail = GEMINI_OPERATIONS.get(operation, "AIの確認を待っています")
                    await self.progress(f"{message}（{detail}）", fraction)
            value = await task
            metadata = getattr(self.backend, "last_input_metadata", {})
            self.last_input_metadata = metadata if isinstance(metadata, dict) else {}
            _atomic_json(
                cache_path,
                {
                    "prompt_version": PROMPT_VERSION,
                    "result": value.model_dump(),
                    "input_metadata": self.last_input_metadata,
                },
            )
            return value, False
        finally:
            if not task.done() and not task.cancelling():
                task.cancel()
            try:
                # Settle even a completed child: cancellation can arrive after
                # its failure but before this caller retrieves the result. A
                # known production failure must survive cancellation during
                # diagnostic reads or cleanup and reach the saved job record.
                await task
            except StudioAnalysisError:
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


def _convert_scan(response: _ScanResponse, window: Span, index: int) -> tuple[dict, list[str]]:
    events = []
    warnings = list(response.warnings)
    duration = window.end - window.start
    for number, event in enumerate(response.events):
        if not 0 <= event.local_start < event.local_end <= duration:
            warnings.append(f"区間{index + 1}の候補{number + 1}は時刻が範囲外のため採用しませんでした。")
            continue
        data = event.model_dump(exclude={"local_start", "local_end"})
        data.update(
            event_id=f"event-{index:05d}-{number:03d}",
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
    if not all(phases.values()):
        warnings.append("準備・主な動作・結果の3つすべてを確かめる根拠が揃っていません。")
    elif not any(
        setup <= action <= result and setup < result
        for setup in phases["setup"]
        for action in phases["action"]
        for result in phases["result"]
    ):
        warnings.append("準備→動作→結果の時間順を確かめられません。")
    if not detail.complete or not all((detail.setup.strip(), detail.action.strip(), detail.result.strip())):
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
    # v0.2.1 was Gemini-only. Its unchanged prompts/results stay reusable after
    # upgrading, avoiding fresh API calls merely because provider was added.
    if settings.provider == "gemini":
        excluded.add("provider")
    return settings.model_dump(exclude=excluded)


async def analyze_video(
    source: Path,
    work_dir: Path,
    settings: StudioSettings,
    api_key: str,
    progress: Progress,
    cancelled: Cancelled,
    *,
    backend_factory: BackendFactory | None = None,
) -> AnalysisReport:
    from .media import make_analysis_clip, probe

    _validate_provider(settings)
    source = Path(source).resolve()
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    _check_cancelled(cancelled)
    info = await probe(source)
    await progress("元動画を確認しています", 0.01)
    source_hash = await asyncio.to_thread(_file_hash, source, cancelled)
    identity = _digest(
        {
            "source": source_hash,
            "settings": _analysis_settings(settings),
            "version": PROMPT_VERSION,
            **({"input_version": _input_version(settings)} if settings.provider == "chatgpt" else {}),
        }
    )
    session = _Session(work_dir, identity, settings, api_key, progress, cancelled, backend_factory)
    windows = plan_windows(info.duration, settings.window_seconds, settings.overlap_seconds)
    scans: list[dict] = []
    coverage: list[dict] = []
    warnings: list[str] = []
    try:
        for index, window in enumerate(windows):
            _check_cancelled(cancelled)
            output = session.cache_dir / f"scan-{index:05d}.mp4"

            async def make_scan(w: Span = window, path: Path = output) -> Path:
                return await make_analysis_clip(source, path, w.start, w.end, min(info.fps, settings.scan_fps))

            response, cached = await session.request(
                f"scan-{index:05d}",
                _ScanResponse,
                scan_prompt(settings, window.end - window.start, index, len(windows)),
                make_scan,
                min(info.fps, settings.scan_fps),
                f"全編を確認しています {index + 1}/{len(windows)}区間",
                0.05 + 0.45 * index / len(windows),
            )
            scan, scan_warnings = _convert_scan(response, window, index)
            scans.append(scan)
            warnings.extend(scan_warnings)
            note = _image_input_note(session.last_input_metadata, settings.scan_fps)
            if note:
                warnings.append(f"全編確認 {index + 1}/{len(windows)}: " + note)
            coverage.append(
                {
                    "start": window.start,
                    "end": window.end,
                    "fps": min(info.fps, settings.scan_fps),
                    "status": "analyzed",
                    "cached": cached,
                    "provider": settings.provider,
                    "input": session.last_input_metadata,
                }
            )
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
            if not proposal.event_ids or any(event_id not in events for event_id in proposal.event_ids):
                warnings.append(f"候補「{proposal.title}」の参照場面が確認できないため採用しませんでした。")
                continue
            seeds = [events[event_id] for event_id in proposal.event_ids]
            padding = max(5.0, min(20.0, settings.max_seconds * 0.25))
            context = Span(
                start=max(0.0, min(event["start"] for event in seeds) - padding),
                end=min(info.duration, max(event["end"] for event in seeds) + padding),
            )
            candidate_id = _candidate_id(source_hash, proposal.event_ids)
            output = session.cache_dir / f"detail-{candidate_id}.mp4"

            async def make_detail(w: Span = context, path: Path = output) -> Path:
                return await make_analysis_clip(source, path, w.start, w.end, min(info.fps, settings.detail_fps))

            # Convert proposal references to LOCAL time for the detail model as well.
            local_proposal = proposal.model_dump(exclude={"event_ids"})
            local_proposal["observations"] = [
                {**event, "start": event["start"] - context.start, "end": event["end"] - context.start}
                for event in seeds
            ]
            detail, _ = await session.request(
                "detail-" + candidate_id,
                _DetailResponse,
                detail_prompt(settings, context.end - context.start, synthesis.theme, local_proposal),
                make_detail,
                min(info.fps, settings.detail_fps),
                f"準備・動作・結果を詳しく確認しています {index + 1}/{len(proposals)}候補",
                0.57 + 0.38 * index / max(1, len(proposals)),
            )
            note = _image_input_note(session.last_input_metadata, settings.detail_fps)
            if note:
                warnings.append(f"候補「{proposal.title}」の再確認: " + note)
            candidates.append(gate_candidate(detail, context, info.duration, settings, candidate_id))
        ranked = rank_candidates(candidates, settings.max_clips)
        if not any(candidate.status == "accepted" for candidate in ranked):
            warnings.append("自動採用できる候補はありませんでした。要確認の理由を確認してください。")
        warnings.extend(session.backend.cleanup_warnings)
        warnings.append(
            f"全編確認は最大{settings.scan_fps:g}fps、候補の再確認は最大{settings.detail_fps:g}fpsです。"
            "フレーム間の短い動作は見落とす場合があります。"
        )
        report = AnalysisReport(
            theme=synthesis.theme,
            summary=synthesis.summary,
            candidates=ranked,
            warnings=list(dict.fromkeys(warnings)),
            coverage=coverage,
            model_calls=session.budget.count,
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
    info = await probe(video)
    fingerprint = await asyncio.to_thread(_file_hash, video, cancelled)
    identity = _digest(
        {
            "export": fingerprint,
            "candidate": candidate.model_dump(),
            "settings": settings.model_dump(
                exclude={"max_model_calls", "provider"} if settings.provider == "gemini" else {"max_model_calls"}
            ),
            "version": PROMPT_VERSION,
            **({"input_version": _input_version(settings)} if settings.provider == "chatgpt" else {}),
        }
    )
    session = _Session(work_dir, identity, settings, api_key, progress, cancelled, backend_factory)
    before = session.budget.count
    try:

        async def use_export() -> Path:
            return video

        response, _ = await session.request(
            "export-review",
            _ReviewResponse,
            review_prompt(settings, candidate, info.duration),
            use_export,
            min(info.fps, settings.detail_fps),
            "書き出した動画の画角・始まり・結果を確認しています",
            0.95,
        )
        warnings = list(response.warnings) + session.backend.cleanup_warnings
        checks = (
            response.setup_visible,
            response.action_visible,
            response.result_visible,
            response.framing_ok,
            response.continuity_ok,
        )
        status = response.status
        if status == "passed" and (not all(checks) or warnings):
            status = "needs_review"
            warnings.append("完成動画の確認項目に未確認または問題があるため、自動合格にはしませんでした。")
        note = _image_input_note(session.last_input_metadata, settings.detail_fps)
        if note:
            warnings.append(note)
        result = {
            "status": status,
            "reason": response.reason,
            "warnings": list(dict.fromkeys(warnings)),
            "model_calls": session.budget.count - before,
            "total_model_calls": session.budget.count,
            "input": session.last_input_metadata,
        }
        _atomic_json(session.cache_dir / "review-result.json", result)
        return result
    finally:
        await session.close()
