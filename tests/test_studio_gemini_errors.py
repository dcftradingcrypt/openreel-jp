"""Safe recovery instructions for actual SDK and transport failure shapes."""

from __future__ import annotations

import json
import ssl

import httpx
import httpx2
import pytest
from google.genai import errors

from openreel.studio.gemini_errors import describe_gemini_error

SECRET = "AIza_PRIVATE_KEY_DO_NOT_COPY"
PRIVATE_TEXT = "private-video-filename-and-prompt"


def api_error(code, status, reason=None, message=None):
    body = {
        "error": {
            "code": code, "status": status,
            "message": message or f"{SECRET} {PRIVATE_TEXT}",
            "details": [{
                "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                "reason": reason or SECRET,
                "metadata": {"request": PRIVATE_TEXT, "api_key": SECRET},
            }],
        },
    }
    return errors.ClientError(code, body)


@pytest.mark.parametrize(
    "error,expected,instruction",
    [
        (api_error(400, "INVALID_ARGUMENT", "API_KEY_INVALID"), "GEMINI_API_KEY_INVALID", "キーを入れ直し"),
        (api_error(400, "INVALID_ARGUMENT", "API_KEY_EXPIRED"), "GEMINI_API_KEY_INVALID", "キーを入れ直し"),
        (api_error(400, "INVALID_ARGUMENT"), "GEMINI_REQUEST_INVALID", "送信内容"),
        (api_error(400, "FAILED_PRECONDITION"), "GEMINI_PRECONDITION_FAILED", "利用条件"),
        (api_error(403, "PERMISSION_DENIED", "SERVICE_DISABLED"), "GEMINI_PERMISSION_DENIED", "利用設定"),
        (api_error(401, "UNAUTHENTICATED"), "GEMINI_PERMISSION_DENIED", "利用設定"),
        (api_error(429, "RESOURCE_EXHAUSTED"), "GEMINI_QUOTA_EXCEEDED", "利用枠"),
        (api_error(503, "UNAVAILABLE"), "GEMINI_SERVICE_UNAVAILABLE", "少し待って"),
        (api_error(504, "DEADLINE_EXCEEDED"), "GEMINI_TIMEOUT", "時間内"),
        (ValueError(f"{SECRET} {PRIVATE_TEXT}"), "GEMINI_CLIENT_ERROR", "アプリ内"),
        (RuntimeError(f"{SECRET} {PRIVATE_TEXT}"), "GEMINI_UNKNOWN_ERROR", "エラーの詳細"),
    ],
)
def test_provider_failures_are_specific_and_do_not_retain_private_content(error, expected, instruction):
    message, diagnostic = describe_gemini_error(error, operation="generate", model="gemini-2.5-flash")
    assert diagnostic["code"] == expected
    assert diagnostic["operation"] == "generate"
    assert instruction in message
    saved = message + json.dumps(diagnostic)
    assert SECRET not in saved
    assert PRIVATE_TEXT not in saved
    assert "message" not in diagnostic and "details" not in diagnostic


@pytest.mark.parametrize("transport", [httpx, httpx2])
@pytest.mark.parametrize(
    "name,expected",
    [("ReadTimeout", "GEMINI_TIMEOUT"), ("ConnectError", "GEMINI_NETWORK_ERROR"),
     ("ProxyError", "GEMINI_PROXY_ERROR"), ("RemoteProtocolError", "GEMINI_NETWORK_ERROR")],
)
def test_both_sdk_http_transports_are_classified(transport, name, expected):
    error = getattr(transport, name)(f"{SECRET} https://private.example/?key={SECRET}")
    message, diagnostic = describe_gemini_error(error, operation="upload", model="gemini-2.5-flash")
    assert diagnostic["code"] == expected
    assert diagnostic["operation_label"] == "動画の送信"
    assert SECRET not in message + json.dumps(diagnostic)


def test_wrapped_tls_failure_is_not_reduced_to_generic_network_error():
    inner = ssl.SSLCertVerificationError("private certificate details")
    outer = httpx2.ConnectError(SECRET)
    outer.__cause__ = inner
    message, diagnostic = describe_gemini_error(outer, operation="upload", model="gemini-2.5-flash")
    assert diagnostic["code"] == "GEMINI_TLS_ERROR"
    assert "証明書" in message and SECRET not in message


def test_404_recovery_uses_operation_and_does_not_claim_global_model_change_repairs_old_job():
    error = api_error(404, "NOT_FOUND")
    message, diagnostic = describe_gemini_error(error, operation="processing", model="gemini-2.5-flash")
    assert diagnostic["code"] == "GEMINI_FILE_LOOKUP_FAILED"
    assert diagnostic["resource_kind"] == "unknown"
    assert "動画情報の取得" in message and "特定できていません" in message
    message, diagnostic = describe_gemini_error(error, operation="generate", model="gemini-2.5-flash")
    assert diagnostic["code"] == "GEMINI_RESOURCE_NOT_FOUND"
    assert diagnostic["resource_kind"] == "unknown"
    assert "特定できていません" in message
    assert "新しい作業" not in message


def test_invalid_key_without_structured_reason_is_not_called_a_network_error():
    error = api_error(400, "INVALID_ARGUMENT", message=f"API key not valid. {SECRET}")
    message, diagnostic = describe_gemini_error(error, operation="models", model="gemini-2.5-flash")
    assert diagnostic["code"] == "GEMINI_API_KEY_INVALID"
    assert SECRET not in message + json.dumps(diagnostic)


@pytest.mark.parametrize("error", [httpx.ReadTimeout(SECRET), RuntimeError(SECRET)])
def test_model_listing_guidance_matches_connection_setup_controls(error):
    message, diagnostic = describe_gemini_error(error, operation="models", model="gemini-2.5-flash")
    assert "再開" not in message and "途中結果" not in message and "詳細をコピー" not in message
    assert diagnostic["code"] in message


def test_unknown_diagnostic_values_cannot_carry_exception_or_model_secrets():
    error_type = type(SECRET, (RuntimeError,), {})
    error = error_type(PRIVATE_TEXT)
    error.code = "400"
    error.status = PRIVATE_TEXT
    message, diagnostic = describe_gemini_error(error, operation=SECRET, model=f"https://private/?key={SECRET}")
    assert diagnostic["http_status"] == 400
    assert diagnostic["exception_type"] == "Exception"
    assert diagnostic["operation"] == "unknown"
    assert diagnostic["model"] == "unknown"
    assert SECRET not in message + json.dumps(diagnostic)
    assert PRIVATE_TEXT not in message + json.dumps(diagnostic)


@pytest.mark.parametrize(
    "provider_message,kind,code",
    [
        (f"models/gemini-2.5-flash is not found for API version v1. {SECRET}", "model", "GEMINI_MODEL_NOT_FOUND"),
        (f"File https://generativelanguage.googleapis.com/v1/files/{SECRET} does not exist.",
         "file", "GEMINI_FILE_NOT_FOUND"),
        (f"Requested entity was not found. {SECRET}", "unknown", "GEMINI_RESOURCE_NOT_FOUND"),
    ],
)
def test_404_classifies_only_recognizable_resources(provider_message, kind, code):
    error = api_error(404, "NOT_FOUND", message=provider_message)
    message, diagnostic = describe_gemini_error(error, operation="generate", model="gemini-2.5-flash")
    assert diagnostic["resource_kind"] == kind and diagnostic["code"] == code
    assert diagnostic["api_version"] == "v1"
    assert SECRET not in message + json.dumps(diagnostic)
    assert "新しい作業" not in message
    if kind == "model":
        assert "この作業" in message and "再開に使うモデル" in message


def test_404_resource_info_is_reduced_to_kind_without_copying_its_private_name():
    error = errors.ClientError(404, {"error": {
        "status": "NOT_FOUND", "message": SECRET,
        "details": [{"@type": "type.googleapis.com/google.rpc.ResourceInfo",
                     "resourceType": "generativelanguage.googleapis.com/File", "resourceName": "files/" + SECRET}],
    }})
    message, diagnostic = describe_gemini_error(error, operation="generate", model="gemini-2.5-flash")
    assert diagnostic["resource_kind"] == "file"
    assert SECRET not in message + json.dumps(diagnostic)


def test_probe_fields_are_bounded_fixed_values():
    error = api_error(404, "NOT_FOUND")
    message, diagnostic = describe_gemini_error(
        error, operation="generate", model="gemini-2.5-flash", resource_kind=SECRET,
        model_check=SECRET, file_check=PRIVATE_TEXT,
    )
    assert diagnostic["resource_kind"] == "unknown"
    assert diagnostic["model_check"] == diagnostic["file_check"] == "failed"
    assert SECRET not in message + json.dumps(diagnostic)
    assert PRIVATE_TEXT not in message + json.dumps(diagnostic)
