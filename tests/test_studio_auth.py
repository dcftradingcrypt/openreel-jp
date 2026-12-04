"""Security boundaries for official ChatGPT OAuth; no real account or network.

JWTs are signed with fresh test keys and every HTTP request uses MockTransport.
These tests do not establish production account eligibility or inference quality.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import time
from urllib.parse import parse_qs, urlsplit

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from openreel.studio.chatgpt_auth import (
    AUTHORIZE_URL,
    DISCOVERY_URL,
    ISSUER,
    RESOURCE,
    SCOPES,
    TOKEN_URL,
    ChatGPTAuth,
    ChatGPTAuthError,
    OSKeyringStore,
)

CALLBACK = "http://127.0.0.1:8765/auth/callback"
CLIENT_ID = "oaiapp_test-registration-one"
JWKS = ISSUER + "/.well-known/jwks.json"
REVOKE = ISSUER + "/api/accounts/oauth/revoke"


class FakeVault:
    available = True

    def __init__(self):
        self.values = {}
        self.fail_write = False
        self.fail_delete = False

    def get(self, key):
        return self.values.get(key)

    def set(self, key, value):
        if self.fail_write:
            raise RuntimeError("test keyring locked")
        self.values[key] = value

    def delete(self, key):
        if self.fail_delete:
            raise RuntimeError("test keyring deletion unavailable")
        self.values.pop(key, None)


class FakeOpenAI:
    def __init__(self):
        self.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.other_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.nonce = "unset"
        self.client_id = CLIENT_ID
        self.subject = "test-user-subject"
        self.email = "example@example.invalid"
        self.scope = SCOPES
        self.expires_in = 3600
        self.claims_override = {}
        self.claims_remove = set()
        self.wrong_signing_key = False
        self.token_override = None
        self.discovery_override = {}
        self.calls = []
        self.token_count = 0
        self.refresh_count = 0
        self.refresh_error = None
        self.revocation_status = 200
        self.block_grant = None
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    def token(self, *, refresh=False):
        claims = {
            "iss": ISSUER,
            "aud": self.client_id,
            "sub": self.subject,
            "iat": int(time.time()),
            "exp": int(time.time()) + 3600,
            "nonce": self.nonce,
            "email": self.email,
            "name": "テスト利用者",
            **self.claims_override,
        }
        for key in self.claims_remove:
            claims.pop(key, None)
        value = jwt.encode(
            claims,
            self.other_key if self.wrong_signing_key else self.key,
            algorithm="RS256",
            headers={"kid": "test-signing-key"},
        )
        number = self.refresh_count if refresh else self.token_count
        prefix = "refresh" if refresh else "login"
        result = {
            "access_token": f"dummy-secret-access-{prefix}-{number}",
            "refresh_token": f"dummy-secret-refresh-{prefix}-{number}",
            "id_token": value,
            "token_type": "Bearer",
            "expires_in": self.expires_in,
            "scope": self.scope,
        }
        if self.token_override:
            result.update(self.token_override)
        return result

    async def handle(self, request):
        assert request.url.host in {"auth.openai.com", "api.openai.com"}
        fields = {k: v[0] for k, v in parse_qs(request.content.decode()).items()} if request.content else {}
        self.calls.append((request.method, str(request.url), fields))
        if str(request.url) == DISCOVERY_URL:
            return httpx.Response(
                200,
                json={
                    "issuer": ISSUER,
                    "jwks_uri": JWKS,
                    "revocation_endpoint": REVOKE,
                    **self.discovery_override,
                },
            )
        if str(request.url) == JWKS:
            key = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(self.key.public_key()))
            return httpx.Response(
                200, json={"keys": [{**key, "kid": "test-signing-key", "use": "sig", "alg": "RS256"}]}
            )
        if str(request.url) == REVOKE:
            return httpx.Response(self.revocation_status)
        assert str(request.url) == TOKEN_URL
        assert request.method == "POST"
        assert "client_secret" not in fields
        assert fields["resource"] == RESOURCE
        if self.block_grant == fields["grant_type"]:
            self.entered.set()
            await self.release.wait()
        if fields["grant_type"] == "authorization_code":
            self.token_count += 1
            assert fields["redirect_uri"] == CALLBACK
            return httpx.Response(200, json=self.token())
        assert fields["grant_type"] == "refresh_token"
        assert "scope" not in fields
        self.refresh_count += 1
        if self.refresh_error:
            status, code = self.refresh_error
            return httpx.Response(status, json={"error": code, "error_description": "dummy-secret-provider-body"})
        return httpx.Response(200, json=self.token(refresh=True))


@pytest.fixture
async def harness(tmp_path):
    remote = FakeOpenAI()
    vault = FakeVault()
    async with httpx.AsyncClient(transport=httpx.MockTransport(remote.handle)) as client:
        auth = ChatGPTAuth(tmp_path, http_client=client, credential_store=vault)
        yield auth, remote, vault, client, tmp_path
        await auth.close()


async def start(auth, remote, **kwargs):
    result = await auth.begin(CALLBACK, **kwargs)
    query = {k: v[0] for k, v in parse_qs(urlsplit(result["authorization_url"]).query).items()}
    remote.nonce = query["nonce"]
    return result, query


async def connect(auth, remote, **kwargs):
    _, query = await start(auth, remote, **kwargs)
    return await auth.complete_callback(
        code="dummy-authorization-code", state=query["state"], client_id=remote.client_id
    )


async def test_registration_pkce_scope_and_no_browser_tokens(harness):
    auth, remote, vault, _, root = harness
    result, query = await start(auth, remote)
    assert result["authorization_url"].startswith(AUTHORIZE_URL + "?")
    assert query["client_id"] == "dynamic_agent_client"
    assert query["agent_name_hint"] == "OpenReel JP"
    assert query["resource"] == RESOURCE
    assert set(query["scope"].split()) == set(SCOPES.split())
    assert query["code_challenge_method"] == "S256"
    assert query["redirect_uri"] == CALLBACK
    assert query["ext_agent_host_id"].startswith("urn:uuid:")
    assert "code_verifier" not in query and "id_token_hint" not in query
    status = await auth.complete_callback(code="dummy-authorization-code", state=query["state"], client_id=CLIENT_ID)
    token_call = next(c for c in remote.calls if c[1] == TOKEN_URL)
    verifier = token_call[2]["code_verifier"]
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    assert challenge == query["code_challenge"]
    assert status["configured"] and not status["pending"]
    assert status["storage"] == "keyring"
    assert status["account"]["email"] == remote.email
    assert await auth.get_access_token() == "dummy-secret-access-login-1"
    assert len(vault.values) == 1
    assert "dummy-secret" not in json.dumps(status)
    for file in root.rglob("*"):
        if file.is_file():
            text = file.read_text(encoding="utf-8")
            assert "dummy-secret" not in text and "access_token" not in text and "refresh_token" not in text
    with pytest.raises(ChatGPTAuthError):
        await auth.complete_callback(code="replay", state=query["state"], client_id=CLIENT_ID)
    assert remote.token_count == 1


@pytest.mark.parametrize(
    "callback",
    [
        "http://localhost:8765/auth/callback",
        "https://127.0.0.1:8765/auth/callback",
        "http://127.0.0.1:8765/api/callback",
        "http://127.0.0.1:8765/auth/callback?next=https://evil.invalid",
        "http://evil.invalid:8765/auth/callback",
        "http://user:pass@127.0.0.1:8765/auth/callback",
        "http://127.0.0.1:8765/auth/callback#fragment",
        "http://127.0.0.1/auth/callback",
    ],
)
async def test_rejects_unsafe_redirects(harness, callback):
    auth, remote, *_ = harness
    with pytest.raises(ChatGPTAuthError) as caught:
        await auth.begin(callback)
    assert caught.value.code == "invalid_callback"
    assert not remote.calls


async def test_wrong_state_cannot_consume_attempt_or_exchange_code(harness):
    auth, remote, *_ = harness
    _, query = await start(auth, remote)
    with pytest.raises(ChatGPTAuthError) as caught:
        await auth.complete_callback(code="secret-code-never-echo", state="wrong", client_id=CLIENT_ID)
    assert caught.value.code == "invalid_state" and "secret-code" not in str(caught.value)
    assert not remote.calls and (await auth.status())["pending"]
    with pytest.raises(ChatGPTAuthError) as caught:
        await auth.complete_callback(code="dummy", state="無関係の応答", client_id=CLIENT_ID)
    assert caught.value.code == "invalid_state" and not remote.calls
    await auth.complete_callback(code="good", state=query["state"], client_id=CLIENT_ID)
    assert (await auth.status())["configured"]


async def test_decline_and_cancel_never_exchange_credentials(harness):
    auth, remote, *_ = harness
    _, query = await start(auth, remote)
    declined = await auth.complete_callback(error="access_denied", state=query["state"])
    assert not declined["configured"] and not declined["pending"]
    assert declined["error_code"] == "access_denied" and not remote.calls
    _, query = await start(auth, remote)
    await auth.cancel()
    with pytest.raises(ChatGPTAuthError):
        await auth.complete_callback(code="late", state=query["state"], client_id=CLIENT_ID)
    assert not remote.calls


@pytest.mark.parametrize(
    "change",
    [
        "signature",
        "issuer",
        "audience",
        "nonce",
        "expired",
        "missing_nonce",
        "missing_subject",
        "azp",
    ],
)
async def test_rejects_invalid_identity_tokens(harness, change):
    auth, remote, vault, *_ = harness
    if change == "signature":
        remote.wrong_signing_key = True
    elif change == "issuer":
        remote.claims_override = {"iss": "https://evil.invalid"}
    elif change == "audience":
        remote.claims_override = {"aud": "other-app"}
    elif change == "nonce":
        remote.claims_override = {"nonce": "unrelated-login-attempt"}
    elif change == "expired":
        remote.claims_override = {"exp": int(time.time()) - 60}
    elif change == "missing_nonce":
        remote.claims_remove.add("nonce")
    elif change == "missing_subject":
        remote.claims_remove.add("sub")
    else:
        remote.claims_override = {"aud": [CLIENT_ID, "other-app"], "azp": "other-app"}
    with pytest.raises(ChatGPTAuthError) as caught:
        await connect(auth, remote)
    assert caught.value.code == "invalid_id_token"
    assert not (await auth.status())["configured"] and not vault.values
    assert any(c[1] == REVOKE for c in remote.calls)


@pytest.mark.parametrize("scope", ["openid profile email", "", None])
async def test_identity_without_plan_permission_is_not_connected(harness, scope):
    auth, remote, *_ = harness
    remote.scope = scope
    remote.token_override = {"refresh_token": ""}
    status = await connect(auth, remote)
    assert not status["configured"] and status["account"]
    assert status["error_code"] == "plan_permission_missing"
    with pytest.raises(ChatGPTAuthError) as caught:
        await auth.get_access_token()
    assert caught.value.code == "plan_permission_missing"
    _, query = await start(auth, remote)
    assert query["client_id"] == CLIENT_ID and query["prompt"] == "consent"


async def test_persistent_restore_reuses_account_and_host(harness):
    auth, remote, vault, client, root = harness
    await connect(auth, remote)
    host = auth._metadata["host_id"]
    replacement = ChatGPTAuth(root, http_client=client, credential_store=vault)
    try:
        assert (await replacement.status())["configured"]
        assert await replacement.get_access_token() == "dummy-secret-access-login-1"
        _, query = await start(replacement, remote)
        assert query["client_id"] == CLIENT_ID and query["ext_agent_host_id"] == host
        assert "agent_name_hint" not in query and "id_token_hint" not in query
        assert remote.token_count == 1
    finally:
        await replacement.close()


async def test_unavailable_vault_is_memory_only(harness):
    auth, remote, vault, client, root = harness
    vault.fail_write = True
    status = await connect(auth, remote)
    assert status["configured"] and status["storage"] == "memory"
    assert "この起動中だけ" in status["message"]
    assert await auth.get_access_token() == "dummy-secret-access-login-1"
    assert not vault.values
    for file in root.rglob("*"):
        if file.is_file():
            assert "dummy-secret" not in file.read_text()
    replacement = ChatGPTAuth(root, http_client=client, credential_store=vault)
    try:
        assert not (await replacement.status())["configured"]
        _, query = await start(replacement, remote)
        assert query["client_id"] == CLIENT_ID
    finally:
        await replacement.close()


def test_plaintext_keyring_backend_is_never_selected(monkeypatch):
    import keyring

    class PlaintextKeyring:
        priority = 99

    PlaintextKeyring.__module__ = "keyrings.alt.file"
    monkeypatch.setattr(keyring, "get_keyring", lambda: PlaintextKeyring())
    assert not OSKeyringStore().available


async def test_refresh_rotates_once_for_concurrent_requests(harness):
    auth, remote, vault, *_ = harness
    await connect(auth, remote)
    original_key = next(iter(vault.values))
    auth._credentials.expires_at = time.time() - 1
    values = await asyncio.gather(*(auth.get_access_token() for _ in range(8)))
    assert values == ["dummy-secret-access-refresh-1"] * 8
    assert remote.refresh_count == 1 and len(vault.values) == 1
    assert original_key not in vault.values
    payload = json.loads(next(iter(vault.values.values())))
    assert payload["refresh_token"] == "dummy-secret-refresh-refresh-1"


async def test_two_instances_reload_rotated_token_under_process_lock(harness):
    auth, remote, vault, client, root = harness
    remote.expires_in = 1
    await connect(auth, remote)
    replacement = ChatGPTAuth(root, http_client=client, credential_store=vault)
    await replacement.status()
    remote.expires_in = 3600
    try:
        values = await asyncio.gather(auth.get_access_token(), replacement.get_access_token())
        assert values == ["dummy-secret-access-refresh-1"] * 2
        assert remote.refresh_count == 1
    finally:
        await replacement.close()


@pytest.mark.parametrize("code", ["invalid_grant", "refresh_token_expired", "refresh_token_reused"])
async def test_terminal_refresh_failure_requires_login_and_clears_vault(harness, code):
    auth, remote, vault, *_ = harness
    await connect(auth, remote)
    auth._credentials.expires_at = time.time() - 1
    remote.refresh_error = (400, code)
    with pytest.raises(ChatGPTAuthError) as caught:
        await auth.get_access_token()
    assert caught.value.requires_login and caught.value.code == code
    assert "dummy-secret" not in str(caught.value)
    status = await auth.status()
    assert not status["configured"] and not vault.values
    _, query = await start(auth, remote)
    assert query["client_id"] == CLIENT_ID


async def test_transient_refresh_failure_preserves_connection_for_retry(harness):
    auth, remote, vault, *_ = harness
    await connect(auth, remote)
    auth._credentials.expires_at = time.time() - 1
    original = dict(vault.values)
    remote.refresh_error = (503, "temporary-unavailable")
    with pytest.raises(ChatGPTAuthError) as caught:
        await auth.get_access_token()
    assert caught.value.retryable and not caught.value.requires_login
    assert vault.values == original and (await auth.status())["configured"]
    assert "dummy-secret" not in str(caught.value)
    remote.refresh_error = None
    assert await auth.get_access_token() == "dummy-secret-access-refresh-2"


async def test_cancel_during_code_exchange_does_not_restore_connection(harness):
    auth, remote, vault, *_ = harness
    remote.block_grant = "authorization_code"
    _, query = await start(auth, remote)
    task = asyncio.create_task(auth.complete_callback(code="dummy", state=query["state"], client_id=CLIENT_ID))
    await asyncio.wait_for(remote.entered.wait(), 2)
    assert not (await auth.cancel())["pending"]
    remote.release.set()
    with pytest.raises(ChatGPTAuthError) as caught:
        await task
    assert caught.value.code == "login_cancelled"
    assert not vault.values and not (await auth.status())["configured"]
    assert any(c[1] == REVOKE for c in remote.calls)


async def test_logout_during_refresh_cannot_resurrect_session(harness):
    auth, remote, vault, *_ = harness
    await connect(auth, remote)
    auth._credentials.expires_at = time.time() - 1
    remote.block_grant = "refresh_token"
    refresh = asyncio.create_task(auth.get_access_token())
    await asyncio.wait_for(remote.entered.wait(), 2)
    logout = asyncio.create_task(auth.logout())
    await asyncio.sleep(0)
    assert not (await auth.status())["configured"]
    remote.release.set()
    with pytest.raises(ChatGPTAuthError) as caught:
        await refresh
    assert caught.value.code == "connection_changed"
    assert not (await logout)["configured"] and not vault.values
    assert any(c[1] == REVOKE and c[2]["token"] == "dummy-secret-refresh-refresh-1" for c in remote.calls)


async def test_analysis_cancellation_does_not_lose_a_rotated_refresh_token(harness):
    auth, remote, vault, *_ = harness
    await connect(auth, remote)
    auth._credentials.expires_at = time.time() - 1
    remote.block_grant = "refresh_token"
    refresh = asyncio.create_task(auth.get_access_token())
    await asyncio.wait_for(remote.entered.wait(), 2)
    refresh.cancel()
    remote.release.set()
    with pytest.raises(asyncio.CancelledError):
        await refresh
    assert await auth.get_access_token() == "dummy-secret-access-refresh-1"
    assert remote.refresh_count == 1 and len(vault.values) == 1


async def test_logout_persists_disconnection_even_if_vault_delete_fails(harness):
    auth, remote, vault, client, root = harness
    await connect(auth, remote)
    vault.fail_delete = True
    status = await auth.logout()
    assert not status["configured"]
    assert vault.values  # An orphaned key cannot be restored from the metadata.
    replacement = ChatGPTAuth(root, http_client=client, credential_store=vault)
    try:
        assert not (await replacement.status())["configured"]
    finally:
        await replacement.close()


async def test_remote_revocation_failure_is_visible_and_not_silently_successful(harness):
    auth, remote, vault, *_ = harness
    await connect(auth, remote)
    remote.revocation_status = 503
    status = await auth.logout()
    assert not status["configured"] and not vault.values
    assert status["error_code"] == "revocation_unconfirmed"
    assert "OpenAI側の解除は確認できません" in status["message"]
    assert len([c for c in remote.calls if c[1] == REVOKE]) == 2


async def test_discovery_cannot_redirect_credentials_to_another_host(harness):
    auth, remote, vault, *_ = harness
    remote.discovery_override = {"jwks_uri": "https://evil.invalid/jwks"}
    with pytest.raises(ChatGPTAuthError) as caught:
        await connect(auth, remote)
    assert caught.value.code == "invalid_discovery" and not vault.values
    assert all(urlsplit(c[1]).hostname == "auth.openai.com" for c in remote.calls)


async def test_returning_client_id_and_identity_must_match(harness):
    auth, remote, *_ = harness
    await connect(auth, remote)
    _, query = await start(auth, remote)
    with pytest.raises(ChatGPTAuthError) as caught:
        await auth.complete_callback(code="dummy", state=query["state"], client_id="oaiapp_wrong")
    assert caught.value.code == "invalid_callback" and remote.token_count == 1
    remote.subject = "different-user"
    with pytest.raises(ChatGPTAuthError) as caught:
        await connect(auth, remote)
    assert caught.value.code == "account_mismatch"
    assert (await auth.status())["configured"]
    assert await auth.get_access_token() == "dummy-secret-access-login-1"


async def test_accounts_with_same_email_have_distinct_registrations(harness):
    auth, remote, *_ = harness
    first = await connect(auth, remote)
    remote.client_id = "oaiapp_test-registration-two"
    second = await connect(auth, remote, new_account=True)
    assert first["account"]["email"] == second["account"]["email"]
    assert first["account"]["id"] != second["account"]["id"]
    assert len(second["accounts"]) == 2
    _, query = await start(auth, remote, account_id=first["account"]["id"])
    assert query["client_id"] == CLIENT_ID


async def test_expired_authorization_attempt_does_not_exchange_code(harness):
    auth, remote, *_ = harness
    _, query = await start(auth, remote)
    auth._pending.expires_at = time.time() - 1
    with pytest.raises(ChatGPTAuthError) as caught:
        await auth.complete_callback(code="late", state=query["state"], client_id=CLIENT_ID)
    assert caught.value.code == "login_expired" and not remote.calls
