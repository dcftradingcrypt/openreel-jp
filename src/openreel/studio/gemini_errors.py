"""Actionable Gemini failures without storing provider bodies or credentials."""

from __future__ import annotations

import re
from importlib import metadata
from typing import Any

GEMINI_OPERATIONS = {
    "prepare": "接続の準備",
    "models": "モデル一覧の取得",
    "upload": "動画の送信",
    "processing": "Google側での動画の読み込み",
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


def _status_code(error: BaseException) -> int | None:
    for value in (
        getattr(error, "code", None), getattr(error, "status_code", None),
        getattr(getattr(error, "response", None), "status_code", None),
    ):
        if type(value) is int and 100 <= value <= 599:
            return value
        if isinstance(value, str) and re.fullmatch(r"[1-5][0-9]{2}", value):
            return int(value)
    return None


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


def describe_gemini_error(
    error: BaseException, *, operation: str, model: str
) -> tuple[str, dict[str, Any]]:
    """Return fixed Japanese guidance and an allowlisted, copyable diagnostic.

    Never stringify an exception: APIError.__str__ includes its raw JSON body.
    Names from both httpx and httpx2 work, including wrapped TLS exceptions.
    """
    operation = operation if operation in GEMINI_OPERATIONS else "unknown"
    label = GEMINI_OPERATIONS[operation]
    status_code = _status_code(error)
    status, reason = _api_fields(error)
    names = _chain_names(error)
    provider_message = getattr(error, "message", None)
    # Inspect only for fixed patterns; never retain or echo any provider text.
    hint = provider_message.lower()[:16000] if isinstance(provider_message, str) else ""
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
        if operation == "models":
            code = "GEMINI_MODEL_CATALOG_NOT_FOUND"
            message = "Geminiのモデル一覧が見つかりません（HTTP 404）。アプリを最新版に更新してから再取得してください。"
        elif operation == "generate":
            code = "GEMINI_MODEL_NOT_FOUND"
            message = (
                "選択したGeminiモデル、または送信済み動画が見つかりません。再開しても同じ場合は、"
                "接続設定で利用できるモデルを選び、新しい作業として動画を読み込んでください。"
            )
        else:
            code = "GEMINI_FILE_NOT_FOUND"
            message = "Geminiに送った一時動画が見つかりません。続きから再開すると、必要な動画区間を送り直します。"
            retryable = True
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

    try:
        sdk_version = metadata.version("google-genai")
    except metadata.PackageNotFoundError:
        sdk_version = "unknown"
    if not re.fullmatch(r"[0-9A-Za-z.+-]{1,40}", sdk_version):
        sdk_version = "unknown"
    diagnostic: dict[str, Any] = {
        "provider": "gemini",
        "operation": operation,
        "operation_label": label,
        "code": code,
        "http_status": status_code,
        "exception_type": type(error).__name__ if type(error).__name__ in _EXCEPTION_NAMES else "Exception",
        "model": model if re.fullmatch(r"(?:models/)?gemini-[A-Za-z0-9._-]{1,100}", model) else "unknown",
        "sdk_version": sdk_version,
        "retryable": retryable,
    }
    if status:
        diagnostic["provider_status"] = status
    if reason:
        diagnostic["provider_reason"] = reason
    return message, diagnostic
