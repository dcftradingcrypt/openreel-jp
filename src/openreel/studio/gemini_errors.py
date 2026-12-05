"""Actionable Gemini failures without storing provider bodies or credentials."""

from __future__ import annotations

import re
import time
from datetime import timezone
from email.utils import parsedate_to_datetime
from importlib import metadata
from typing import Any

from .gemini_catalog import GEMINI_API_VERSION

GEMINI_OPERATIONS = {
    "prepare": "接続の準備",
    "models": "モデル一覧の取得",
    "model_check": "モデルの利用情報の確認",
    "upload": "動画の送信",
    "processing": "Google側での動画の読み込み",
    "count_tokens": "動画区間の入力上限の確認",
    "generate": "AIによる内容の確認",
    "response": "AIの回答の読み取り",
    "unknown": "処理",
}

_STATUSES = {
    "INVALID_ARGUMENT", "FAILED_PRECONDITION", "OUT_OF_RANGE", "UNAUTHENTICATED",
    "PERMISSION_DENIED", "NOT_FOUND", "RESOURCE_EXHAUSTED", "DEADLINE_EXCEEDED",
    "INTERNAL", "UNAVAILABLE", "CANCELLED", "UNKNOWN", "UNIMPLEMENTED",
}
_REASONS = {
    "API_KEY_INVALID", "API_KEY_EXPIRED", "API_KEY_NOT_FOUND",
    "API_KEY_SERVICE_BLOCKED", "API_KEY_HTTP_REFERRER_BLOCKED", "API_KEY_IP_ADDRESS_BLOCKED",
    "API_KEY_ANDROID_APP_BLOCKED", "API_KEY_IOS_APP_BLOCKED",
    "SERVICE_DISABLED", "BILLING_DISABLED", "CONSUMER_INVALID", "USER_PROJECT_DENIED",
    "ACCESS_TOKEN_SCOPE_INSUFFICIENT", "RATE_LIMIT_EXCEEDED", "QUOTA_EXCEEDED",
}
_EXCEPTION_NAMES = {
    "APIError", "ClientError", "ServerError", "HTTPStatusError", "TimeoutError",
    "TimeoutException", "ConnectTimeout", "ReadTimeout", "WriteTimeout", "PoolTimeout",
    "ConnectError", "ReadError", "WriteError", "CloseError", "NetworkError", "ProxyError",
    "ProtocolError", "RemoteProtocolError", "LocalProtocolError", "TransportError",
    "SSLError", "SSLCertVerificationError", "CertificateError", "UnicodeEncodeError",
    "FileNotFoundError", "PermissionError", "OSError", "ValueError", "ValidationError",
    "TypeError", "AttributeError", "RuntimeError", "ImportError", "ModuleNotFoundError",
}
_FILE_STATES = {"STATE_UNSPECIFIED", "PROCESSING", "ACTIVE", "FAILED"}
_FINISH_REASONS = {
    "FINISH_REASON_UNSPECIFIED", "STOP", "MAX_TOKENS", "SAFETY", "RECITATION", "LANGUAGE", "OTHER",
    "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "MALFORMED_FUNCTION_CALL", "IMAGE_SAFETY",
    "IMAGE_PROHIBITED_CONTENT", "IMAGE_OTHER", "NO_IMAGE", "IMAGE_RECITATION", "UNEXPECTED_TOOL_CALL",
    "TOO_MANY_TOOL_CALLS", "MISSING_THOUGHT_SIGNATURE", "MALFORMED_RESPONSE", "ESCALATION",
    "PUP_LIMITED_DISABLED", "CONTINUATION", "MODEL_ARMOR",
}
_BLOCK_REASONS = {"SAFETY", "OTHER", "BLOCKLIST", "PROHIBITED_CONTENT", "IMAGE_SAFETY", "MODEL_ARMOR", "JAILBREAK"}


def _chain_names(error: BaseException) -> set[str]:
    names: set[str] = set()
    seen: set[int] = set()
    for _ in range(8):
        if id(error) in seen:
            break
        seen.add(id(error))
        names.update(cls.__name__ for cls in type(error).__mro__)
        error = error.__cause__ or error.__context__
        if error is None:
            break
    return names


def gemini_http_status(error: BaseException) -> int | None:
    for value in (
        getattr(error, "code", None), getattr(error, "status_code", None),
        getattr(getattr(error, "response", None), "status_code", None),
    ):
        if type(value) is int and 100 <= value <= 599:
            return value
        if isinstance(value, str) and re.fullmatch(r"[1-5][0-9]{2}", value):
            return int(value)
    return None


def gemini_retry_after_seconds(error: BaseException) -> float | None:
    """Read an HTTP retry minimum without retaining headers or response text."""
    headers = getattr(getattr(error, "response", None), "headers", None)
    if headers is None:
        return None
    try:
        value = headers.get("retry-after") or headers.get("Retry-After")
    except (AttributeError, TypeError, ValueError):
        return None
    if not isinstance(value, str) or len(value) > 256:
        return None
    value = value.strip()
    if re.fullmatch(r"[0-9]+", value):
        return float(int(value))
    try:
        deadline = parsedate_to_datetime(value)
        if deadline.tzinfo is None:
            deadline = deadline.replace(tzinfo=timezone.utc)
        return max(0.0, deadline.timestamp() - time.time())
    except (TypeError, ValueError, OverflowError):
        return None


def gemini_input_limit_exceeded(error: BaseException) -> bool:
    """Recognize only explicit input/context-limit HTTP 400s; retain no text."""
    if gemini_http_status(error) != 400:
        return False
    message = getattr(error, "message", None)
    if not isinstance(message, str):
        return False
    hint = " ".join(message[:16000].lower().split())
    patterns = (
        r"\b(?:input|prompt) token(?:s| count)?\b.{0,160}"
        r"\b(?:exceed(?:s|ed)?|greater than|larger than|over)\b.{0,100}\b(?:maximum|max|limit|allowed)\b",
        r"\b(?:exceed(?:s|ed)?|above|over)\b.{0,100}\b(?:maximum|max|limit)\b.{0,100}"
        r"\b(?:input|prompt) tokens?\b",
        r"\b(?:input|prompt) (?:length|size)\b.{0,160}\b(?:exceed(?:s|ed)?|too (?:large|long))\b"
        r".{0,100}\b(?:tokens?|context)\b",
        r"\bcontext (?:length|window)\b.{0,160}"
        r"\b(?:exceed(?:s|ed)?|too (?:large|long)|larger than|greater than)\b",
        r"\b(?:maximum|max) context length\b.{0,200}\b(?:requested|resulted in|exceed(?:s|ed)?)\b",
    )
    return any(re.search(pattern, hint) for pattern in patterns)


def _api_fields(error: BaseException) -> tuple[str | None, str | None]:
    status = getattr(error, "status", None)
    status = status if isinstance(status, str) and status in _STATUSES else None
    payload = getattr(error, "details", None)
    if not isinstance(payload, dict):
        return status, None
    nested = payload.get("error", payload)
    if not isinstance(nested, dict):
        return status, None
    candidate = nested.get("status")
    if status is None and isinstance(candidate, str) and candidate in _STATUSES:
        status = candidate
    details = nested.get("details", [])
    if isinstance(details, list):
        for detail in details[:20]:
            if not isinstance(detail, dict):
                continue
            reason = detail.get("reason")
            if isinstance(reason, str) and reason in _REASONS:
                return status, reason
    return status, None


def gemini_resource_kind(error: BaseException, *, operation: str) -> str:
    """Classify a 404 using known fields; never copy resource names or text."""
    if gemini_http_status(error) != 404:
        return "unknown"
    if operation == "upload":
        # An upload session has not produced a File reference yet and does not
        # send a model ID. Do not prescribe a model switch or a missing file.
        return "unknown"
    kinds: set[str] = set()
    payload = getattr(error, "details", None)
    if isinstance(payload, dict):
        body = payload.get("error", payload)
        details = body.get("details", []) if isinstance(body, dict) else []
        if isinstance(details, list):
            for detail in details[:20]:
                if not isinstance(detail, dict) or detail.get("@type") != "type.googleapis.com/google.rpc.ResourceInfo":
                    continue
                resource_type = detail.get("resourceType", detail.get("resource_type", ""))
                resource_name = detail.get("resourceName", detail.get("resource_name", ""))
                for kind, plural in (("model", "models"), ("file", "files")):
                    if isinstance(resource_type, str) and re.search(r"[./]" + kind + r"$", resource_type, re.I):
                        kinds.add(kind)
                    if isinstance(resource_name, str) and re.match(r"^" + plural + r"/[A-Za-z0-9._-]+$", resource_name):
                        kinds.add(kind)
    message = getattr(error, "message", None)
    if isinstance(message, str):
        hint = message.lower()[:16000]
        missing = r"(?:not found|not exist|not available|not supported|expired)"
        if re.search(r"\bmodels/[a-z0-9._-]+.{0,160}" + missing, hint):
            kinds.add("model")
        if re.search(r"\b(?:file\b|files/)[^\n]{0,250}" + missing, hint):
            kinds.add("file")
    return next(iter(kinds)) if len(kinds) == 1 else "unknown"


def _base_diagnostic(*, operation: str, model: str, code: str, retryable: bool = False) -> dict[str, Any]:
    """Build safe common fields for both HTTP errors and unsuccessful results."""
    operation = operation if operation in GEMINI_OPERATIONS else "unknown"
    try:
        sdk_version = metadata.version("google-genai")
    except metadata.PackageNotFoundError:
        sdk_version = "unknown"
    if not re.fullmatch(r"[0-9A-Za-z.+-]{1,40}", sdk_version):
        sdk_version = "unknown"
    return {
        "provider": "gemini",
        "operation": operation,
        "operation_label": GEMINI_OPERATIONS[operation],
        "code": code,
        "http_status": None,
        "model": model if re.fullmatch(r"(?:models/)?gemini-[A-Za-z0-9._-]{1,100}", model) else "unknown",
        "sdk_version": sdk_version,
        "retryable": retryable,
        "api_version": GEMINI_API_VERSION,
        "resource_kind": "unknown",
        "model_check": "not_applicable",
        "file_check": "not_applicable",
    }


def gemini_result_diagnostic(
    *, operation: str, model: str, code: str, retryable: bool = False,
    uploaded: Any = None, response_issue: str | None = None,
    finish_reason: Any = None, block_reason: Any = None,
) -> dict[str, Any]:
    """Record a real unsuccessful result without inventing an HTTP exception.

    File.error.code is a google.rpc.Code (0..16), not an HTTP status. Provider
    messages, details, file names, URIs and response text are never retained.
    """
    diagnostic = _base_diagnostic(operation=operation, model=model, code=code, retryable=retryable)
    if uploaded is not None:
        state = getattr(uploaded, "state", None)
        state = getattr(state, "value", state)
        if state is None:
            state = "STATE_UNSPECIFIED"
        diagnostic["file_state"] = state if isinstance(state, str) and state in _FILE_STATES else "UNKNOWN"
        error = getattr(uploaded, "error", None)
        file_code = error.get("code") if isinstance(error, dict) else getattr(error, "code", None)
        if type(file_code) is int and 0 <= file_code <= 16:
            diagnostic["file_error_code"] = file_code
    if response_issue in {"empty", "invalid_json", "incomplete", "blocked"}:
        diagnostic["response_issue"] = response_issue
    if finish_reason is not None:
        finish_reason = getattr(finish_reason, "value", finish_reason)
        diagnostic["finish_reason"] = (
            finish_reason if isinstance(finish_reason, str) and finish_reason in _FINISH_REASONS else "UNKNOWN"
        )
    if block_reason is not None:
        block_reason = getattr(block_reason, "value", block_reason)
        diagnostic["block_reason"] = (
            block_reason if isinstance(block_reason, str) and block_reason in _BLOCK_REASONS else "UNKNOWN"
        )
    return diagnostic


def describe_gemini_error(
    error: BaseException, *, operation: str, model: str,
    resource_kind: str | None = None, model_check: str = "not_applicable", file_check: str = "not_applicable",
) -> tuple[str, dict[str, Any]]:
    """Return fixed Japanese guidance and an allowlisted, copyable diagnostic.

    Never stringify an exception: APIError.__str__ includes its raw JSON body.
    Names from both httpx and httpx2 work, including wrapped TLS exceptions.
    """
    operation = operation if operation in GEMINI_OPERATIONS else "unknown"
    label = GEMINI_OPERATIONS[operation]
    status_code = gemini_http_status(error)
    status, reason = _api_fields(error)
    names = _chain_names(error)
    provider_message = getattr(error, "message", None)
    # Inspect only for fixed patterns; never retain or echo any provider text.
    hint = provider_message.lower()[:16000] if isinstance(provider_message, str) else ""
    if resource_kind not in {"model", "file", "unknown"}:
        resource_kind = gemini_resource_kind(error, operation=operation)
    check_states = {"available", "not_found", "failed", "not_applicable"}
    model_check = model_check if model_check in check_states else "failed"
    file_check = file_check if file_check in check_states else "failed"
    retryable = False

    if reason in {"API_KEY_INVALID", "API_KEY_EXPIRED", "API_KEY_NOT_FOUND"} or (
        status_code == 400 and ("api key not valid" in hint or "api key expired" in hint)
    ):
        code = "GEMINI_API_KEY_INVALID"
        message = "GeminiがAPIキーを受け付けませんでした。接続設定でキーを入れ直し、続きから再開してください。"
    elif status_code in (401, 403) or reason in _REASONS - {
        "RATE_LIMIT_EXCEEDED", "QUOTA_EXCEEDED", "API_KEY_INVALID", "API_KEY_EXPIRED", "API_KEY_NOT_FOUND",
    }:
        code = "GEMINI_PERMISSION_DENIED"
        message = (
            "Geminiの利用が許可されませんでした。Google AI Studioでキーの制限・プロジェクトの利用設定を"
            "確認し、設定を直してから再開してください。"
        )
    elif status_code == 400 and status == "FAILED_PRECONDITION":
        code = "GEMINI_PRECONDITION_FAILED"
        message = (
            "Gemini APIの利用条件を満たしていないため停止しました。Google AI Studioで、"
            "地域・プロジェクト・請求設定に関する案内を確認してください。"
        )
    elif status_code == 429 or reason in {"RATE_LIMIT_EXCEEDED", "QUOTA_EXCEEDED"}:
        code = "GEMINI_QUOTA_EXCEEDED"
        message = (
            "Geminiの利用枠またはリクエスト頻度の上限に達しました。Google AI Studioで利用状況を確認し、"
            "枠が回復してから再開してください。"
        )
        retryable = True
    elif status_code == 404:
        if operation == "upload":
            code = "GEMINI_UPLOAD_NOT_FOUND"
            resource_kind = "unknown"
            message = (
                "Geminiへの動画送信中にHTTP 404が返り、送信を完了できませんでした。"
                "途中結果は保存されています。この作業から再開すると、必要な区間を送り直します。"
            )
        elif operation == "models":
            code = "GEMINI_MODEL_CATALOG_NOT_FOUND"
            message = "Geminiのモデル一覧の取得先からHTTP 404が返り、一覧を取得できませんでした。"
        elif resource_kind == "model":
            code = "GEMINI_MODEL_NOT_FOUND"
            message = (
                "選択したGeminiモデルで解析を開始できません（HTTP 404）。"
                "この作業の「再開に使うモデル」で別のモデルを選び、続きから再開してください。"
            )
        elif resource_kind == "file":
            code = "GEMINI_FILE_NOT_FOUND"
            message = "Geminiに送った一時動画が見つかりません。続きから再開すると、必要な動画区間を送り直します。"
            retryable = True
        elif operation == "model_check":
            code = "GEMINI_MODEL_LOOKUP_FAILED"
            message = (
                "Geminiのモデル情報の取得でHTTP 404が返り、解析を開始できませんでした。"
                "モデルが利用できないのか、取得先の問題なのかは特定できていません。"
                "元動画と途中結果は保存されています。"
            )
        elif operation == "processing":
            code = "GEMINI_FILE_LOOKUP_FAILED"
            message = (
                "Geminiに送信済みの動画情報の取得でHTTP 404が返りました。"
                "動画がなくなったのか、取得先の問題なのかは特定できていません。"
                "元動画と途中結果は保存されています。"
            )
        else:
            code = "GEMINI_RESOURCE_NOT_FOUND"
            message = (
                f"Geminiの{label}でHTTP 404が返りました。"
                "見つからない対象を特定できていません。"
                "エラーの詳細を確認し、この作業から続きの処理を再開してください。"
            )
    elif status_code in (408, 504) or names & {"TimeoutError", "TimeoutException"}:
        code = "GEMINI_TIMEOUT"
        message = f"Geminiの{label}が時間内に完了しませんでした。少し待ってから、続きから再開してください。"
        retryable = True
    elif status_code is not None and 500 <= status_code <= 599:
        code = "GEMINI_SERVICE_UNAVAILABLE"
        message = "Gemini側で一時的なエラーが発生しました。少し待ってから、続きから再開してください。"
        retryable = True
    elif status_code == 400:
        code = "GEMINI_REQUEST_INVALID"
        message = (
            "Geminiがアプリからの送信内容を受け付けませんでした（HTTP 400）。"
            "アプリを最新版に更新してください。再発する場合は、エラーの詳細をコピーしてお知らせください。"
        )
    elif names & {"SSLError", "SSLCertVerificationError", "CertificateError"}:
        code = "GEMINI_TLS_ERROR"
        message = (
            "Geminiとの安全な接続を確認できませんでした。PCの日付と、接続環境のプロキシ・証明書設定を"
            "確認してから再開してください。"
        )
    elif "ProxyError" in names:
        code = "GEMINI_PROXY_ERROR"
        message = "プロキシ経由でGeminiに接続できませんでした。接続環境のプロキシ設定を確認してから再開してください。"
    elif names & {"NetworkError", "TransportError", "ConnectionError"}:
        code = "GEMINI_NETWORK_ERROR"
        message = f"Geminiの{label}中に接続が切れました。インターネット接続を確認してから再開してください。"
        retryable = True
    elif names & {"FileNotFoundError", "PermissionError"}:
        code = "GEMINI_LOCAL_FILE_ERROR"
        message = "解析用の動画を開けませんでした。作業データの保存先と読み取り権限を確認してから再開してください。"
    elif names & {"ImportError", "ValueError", "TypeError", "AttributeError", "UnicodeError"}:
        code = "GEMINI_CLIENT_ERROR"
        message = (
            "アプリ内のGemini処理でエラーが発生しました。アプリを最新版に更新してください。"
            "再発する場合は、エラーの詳細をコピーしてお知らせください。"
        )
    else:
        code = "GEMINI_UNKNOWN_ERROR"
        message = (
            f"Geminiの{label}に失敗しました。"
            "エラーの詳細をコピーしてお知らせください。途中結果は保存されています。"
        )

    if operation == "models":
        # Connection setup has neither a resumable job nor its copy-details UI.
        message = message.replace("続きから再開してください。", "「モデルを再取得」を押してください。")
        message = message.replace("再開してください。", "「モデルを再取得」を押してください。")
        message = message.replace("エラーの詳細をコピーしてお知らせください。", "この表示をお知らせください。")
        message = message.replace("途中結果は保存されています。", "")
        message += f"（診断コード: {code}）"

    diagnostic = _base_diagnostic(operation=operation, model=model, code=code, retryable=retryable)
    diagnostic.update({
        "http_status": status_code,
        "exception_type": type(error).__name__ if type(error).__name__ in _EXCEPTION_NAMES else "Exception",
        "resource_kind": resource_kind,
        "model_check": model_check,
        "file_check": file_check,
    })
    if status:
        diagnostic["provider_status"] = status
    if reason:
        diagnostic["provider_reason"] = reason
    return message, diagnostic
