"""Official ChatGPT plan OAuth for this local, open-source application.

Credentials are kept in a supported OS keyring, or only in this process's memory.
The small metadata file contains host/account registrations, never OAuth tokens.
See https://developers.openai.com/siwc/token-sharing-open-source/sign-in .
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlencode, urlsplit

import httpx
import jwt

ISSUER = "https://auth.openai.com"
RESOURCE = "https://api.openai.com/v1"
AUTHORIZE_URL = ISSUER + "/api/accounts/authorize"
TOKEN_URL = ISSUER + "/api/accounts/oauth/token"
DISCOVERY_URL = ISSUER + "/.well-known/openid-configuration"
CALLBACK_PATH = "/auth/callback"
PLAN_SCOPE = "chatgpt.tokens.use.direct"
SCOPES = "openid profile email offline_access resource.invoke " + PLAN_SCOPE
USAGE_URL = "https://chatgpt.com/settings/usage"
_TERMINAL_REFRESH = {
    "invalid_grant",
    "invalid_refresh_token",
    "token_expired",
    "refresh_token_expired",
    "refresh_token_invalidated",
    "refresh_token_reused",
}
_ID = re.compile(r"[A-Za-z0-9_.:-]{1,256}\Z")


class ChatGPTAuthError(ValueError):
    """A deliberately safe, user-facing error; never includes provider bodies."""

    def __init__(self, code: str, message: str, *, requires_login: bool = False, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.requires_login = requires_login
        self.retryable = retryable


class CredentialStore(Protocol):
    available: bool

    def get(self, key: str) -> str | None: ...
    def set(self, key: str, value: str) -> None: ...
    def delete(self, key: str) -> None: ...


class OSKeyringStore:
    """Allow only OS credential stores, never plaintext third-party backends."""

    service = "OpenReel JP - ChatGPT"
    _allowed = {
        "keyring.backends.Windows.WinVaultKeyring",
        "keyring.backends.macOS.Keyring",
        "keyring.backends.SecretService.Keyring",
        "keyring.backends.libsecret.Keyring",
    }

    def __init__(self):
        self.backend = None
        try:
            import keyring

            candidate = keyring.get_keyring()
            candidates = [candidate]
            if type(candidate).__module__ == "keyring.backends.chainer":
                candidates = list(candidate.backends)
            for candidate in candidates:
                qualified = type(candidate).__module__ + "." + type(candidate).__name__
                if qualified in self._allowed and candidate.priority > 0:
                    self.backend = candidate
                    break
        except Exception:
            # A locked/unavailable desktop vault is not a reason to save plaintext.
            pass
        self.available = self.backend is not None

    def get(self, key: str) -> str | None:
        if self.backend is None:
            raise RuntimeError("OS credential store unavailable")
        return self.backend.get_password(self.service, key)

    def set(self, key: str, value: str) -> None:
        if self.backend is None:
            raise RuntimeError("OS credential store unavailable")
        self.backend.set_password(self.service, key, value)

    def delete(self, key: str) -> None:
        if self.backend is None:
            raise RuntimeError("OS credential store unavailable")
        if self.backend.get_password(self.service, key) is not None:
            self.backend.delete_password(self.service, key)


@dataclass(repr=False)
class _Credentials:
    account_id: str
    client_id: str
    subject: str
    access_token: str = field(repr=False)
    refresh_token: str = field(repr=False)
    id_token: str = field(repr=False)
    nonce: str = field(repr=False)
    scopes: list[str]
    expires_at: float
    earliest_refresh_at: float = 0
    key: str | None = None


@dataclass(repr=False)
class _Attempt:
    state: str
    nonce: str
    verifier: str = field(repr=False)
    redirect_uri: str
    client_id: str
    account_id: str | None
    subject: str | None
    expires_at: float
    processing: bool = False


class ChatGPTAuth:
    """One instance per application; its public dictionaries contain no tokens.

    ``begin`` assumes the caller already serves GET /auth/callback on 127.0.0.1.
    Pass its code/state/client_id/error query values to ``complete_callback``.
    ``get_access_token`` is for trusted backend calls to api.openai.com/v1 only.
    """

    def __init__(
        self,
        data_dir: Path | str,
        *,
        http_client: httpx.AsyncClient | None = None,
        credential_store: CredentialStore | None = None,
    ):
        self.directory = Path(data_dir) / "chatgpt_auth"
        self.metadata_path = self.directory / "registrations.json"
        self._http = http_client or httpx.AsyncClient(timeout=20, follow_redirects=False, trust_env=False)
        self._owns_http = http_client is None
        self._store = credential_store if credential_store is not None else OSKeyringStore()
        self._storage = "keyring" if self._store.available else "memory"
        self._storage_warning = (
            "" if self._store.available else "安全な保存先を使えないため、接続はこの起動中だけ有効です。"
        )
        self._lock = asyncio.Lock()
        self._init_lock = asyncio.Lock()
        self._operation_lock = asyncio.Lock()
        self._loaded = False
        self._closed = False
        self._metadata: dict[str, Any] = {}
        self._credentials: _Credentials | None = None
        self._pending: _Attempt | None = None
        self._credential_epoch = 0
        self._retry_client_id: str | None = None
        self._message = "ChatGPTにログインしてください。"
        self._error: str | None = None
        self._error_code: str | None = None
        self._discovery: dict[str, Any] | None = None
        self._jwks: dict[str, Any] | None = None
        self._jwks_at = 0.0

    @asynccontextmanager
    async def _disk_lock(self):
        """Serialize keyring rotation across processes sharing the same data dir."""
        async with self._operation_lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.directory / "credentials.lock", os.O_CREAT | os.O_RDWR, 0o600)
            locked = False
            deadline = time.monotonic() + 45
            try:
                if os.fstat(fd).st_size == 0:
                    os.write(fd, b"0")
                while not locked:
                    try:
                        os.lseek(fd, 0, os.SEEK_SET)
                        if os.name == "nt":
                            import msvcrt

                            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                        else:
                            import fcntl

                            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        locked = True
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise ChatGPTAuthError(
                                "connection_busy",
                                "別の処理が接続を更新しています。少し待って再試行してください。",
                                retryable=True,
                            ) from None
                        await asyncio.sleep(0.05)
                yield
            finally:
                if locked:
                    if os.name == "nt":
                        import msvcrt

                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)

    def _read_metadata(self) -> dict[str, Any]:
        if not self.metadata_path.exists():
            return {"version": 1, "host_id": "urn:uuid:" + str(uuid.uuid4()), "accounts": [], "active_id": None}
        try:
            raw = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            host_id = raw["host_id"]
            uuid.UUID(host_id.removeprefix("urn:uuid:"))
            accounts = []
            for account in raw.get("accounts", []):
                if not isinstance(account, dict) or not _ID.fullmatch(str(account.get("client_id", ""))):
                    raise ValueError
                if not isinstance(account.get("subject"), str) or not account["subject"]:
                    raise ValueError
                account_id = self._account_id(account["client_id"], account["subject"])
                if account.get("id") != account_id:
                    raise ValueError
                key = account.get("credential_key")
                if key is not None and not re.fullmatch(r"[a-f0-9]{64}:[a-f0-9]{32}", key):
                    raise ValueError
                # Explicit whitelist: unknown fields can never be copied back to disk.
                accounts.append(
                    {
                        "id": account_id,
                        "client_id": account["client_id"],
                        "subject": account["subject"],
                        "email": str(account.get("email", ""))[:320],
                        "name": str(account.get("name", ""))[:200],
                        "credential_key": key,
                    }
                )
            active_id = raw.get("active_id")
            if active_id is not None and active_id not in {a["id"] for a in accounts}:
                raise ValueError
            return {
                "version": 1,
                "host_id": host_id,
                "accounts": accounts,
                "active_id": active_id,
                "revision": str(raw.get("revision", "")),
            }
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            raise ChatGPTAuthError(
                "registration_storage_invalid",
                "ChatGPTの接続設定を読み取れません。保存先を確認してください。",
            ) from None

    def _write_metadata(self, metadata: dict[str, Any]) -> None:
        metadata["revision"] = uuid.uuid4().hex
        temporary = self.metadata_path.with_name(".registrations-" + uuid.uuid4().hex + ".tmp")
        try:
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(metadata, stream, ensure_ascii=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.metadata_path)
        except OSError:
            raise ChatGPTAuthError("registration_storage_failed", "ChatGPTの接続設定を保存できません。") from None
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def _account_id(client_id: str, subject: str) -> str:
        return hashlib.sha256((ISSUER + "\0" + client_id + "\0" + subject).encode()).hexdigest()

    def _account(self, account_id: str | None) -> dict[str, Any] | None:
        return next((a for a in self._metadata.get("accounts", []) if a["id"] == account_id), None)

    async def _ensure_loaded(self) -> None:
        if self._closed:
            raise ChatGPTAuthError("closed", "アプリを起動し直してください。")
        if self._loaded:
            return
        async with self._init_lock:
            if self._loaded:
                return
            async with self._disk_lock():
                self._metadata = self._read_metadata()
                if not self.metadata_path.exists():
                    self._write_metadata(self._metadata)
                await self._restore_credentials()
                self._loaded = True

    async def _restore_credentials(self) -> None:
        self._credentials = None
        account = self._account(self._metadata.get("active_id"))
        if not account or not account.get("credential_key") or not self._store.available:
            return
        try:
            text = await asyncio.to_thread(self._store.get, account["credential_key"])
            if not text:
                return
            raw = json.loads(text)
            credentials = _Credentials(**raw)
            if (
                credentials.account_id != account["id"]
                or credentials.client_id != account["client_id"]
                or credentials.subject != account["subject"]
                or credentials.key != account["credential_key"]
                or not isinstance(credentials.scopes, list)
                or not math.isfinite(credentials.expires_at)
                or not all(isinstance(s, str) for s in credentials.scopes)
                or not all(
                    isinstance(t, str)
                    for t in [
                        credentials.access_token,
                        credentials.refresh_token,
                        credentials.id_token,
                        credentials.nonce,
                    ]
                )
            ):
                raise ValueError
            self._credentials = credentials
        except Exception:
            self._storage = "memory"
            self._storage_warning = "安全な保存先を読み取れません。再ログインした接続は、この起動中だけ使います。"

    async def _sync_metadata(self) -> None:
        metadata = self._read_metadata()
        if metadata.get("revision") != self._metadata.get("revision"):
            self._metadata = metadata
            self._credential_epoch += 1
            await self._restore_credentials()

    def _status(self) -> dict[str, Any]:
        if self._pending and self._pending.expires_at <= time.time():
            self._pending = None
            self._message = "ログインの待ち時間が切れました。もう一度接続してください。"
            self._error_code = "login_expired"
        credentials = self._credentials
        configured = bool(credentials and PLAN_SCOPE in credentials.scopes)
        account = self._account(self._metadata.get("active_id"))
        public_account = {k: account[k] for k in ("id", "email", "name")} if account else None
        message = self._message
        if configured and not self._pending and not self._error and not self._error_code:
            message = "ChatGPTにログイン済みです。モデルの利用可否は分析時に確認します。"
        if self._storage_warning:
            message += " " + self._storage_warning
        return {
            "configured": configured,
            "pending": self._pending is not None,
            "account": public_account,
            "storage": self._storage,
            "message": message,
            "error": self._error,
            "error_code": self._error_code,
            "expires_at": datetime.fromtimestamp(credentials.expires_at, UTC).isoformat() if credentials else None,
            "usage_url": USAGE_URL,
            "accounts": [{k: a[k] for k in ("id", "email", "name")} for a in self._metadata.get("accounts", [])],
        }

    async def status(self) -> dict[str, Any]:
        await self._ensure_loaded()
        async with self._lock:
            return self._status()

    async def begin(
        self,
        redirect_uri: str,
        *,
        account_id: str | None = None,
        new_account: bool = False,
    ) -> dict[str, Any]:
        await self._ensure_loaded()
        try:
            parsed = urlsplit(redirect_uri)
            valid = (
                parsed.scheme == "http"
                and parsed.hostname == "127.0.0.1"
                and parsed.port is not None
                and 1 <= parsed.port <= 65535
                and parsed.path == CALLBACK_PATH
                and not parsed.username
                and not parsed.password
                and not parsed.query
                and not parsed.fragment
                and parsed.netloc == f"127.0.0.1:{parsed.port}"
            )
        except ValueError:
            valid = False
        if not valid:
            raise ChatGPTAuthError("invalid_callback", "ログインの戻り先は127.0.0.1のアプリ画面にしてください。")
        async with self._lock:
            if account_id and new_account:
                raise ChatGPTAuthError("invalid_account", "接続するアカウントを1つ選んでください。")
            account = None if new_account else self._account(account_id or self._metadata.get("active_id"))
            if account_id and account is None:
                raise ChatGPTAuthError("unknown_account", "保存済みのアカウントが見つかりません。")
            client_id = account["client_id"] if account else self._retry_client_id or "dynamic_agent_client"
            if new_account:
                client_id = "dynamic_agent_client"
            attempt = _Attempt(
                state=secrets.token_urlsafe(32),
                nonce=secrets.token_urlsafe(32),
                verifier=secrets.token_urlsafe(48),
                redirect_uri=redirect_uri,
                client_id=client_id,
                account_id=account["id"] if account else None,
                subject=account["subject"] if account else None,
                expires_at=time.time() + 600,
            )
            challenge = (
                base64.urlsafe_b64encode(hashlib.sha256(attempt.verifier.encode()).digest()).rstrip(b"=").decode()
            )
            params = {
                "client_id": client_id,
                "ext_agent_host_id": self._metadata["host_id"],
                "response_type": "code",
                "redirect_uri": redirect_uri,
                "scope": SCOPES,
                "resource": RESOURCE,
                "state": attempt.state,
                "nonce": attempt.nonce,
                "code_challenge_method": "S256",
                "code_challenge": challenge,
            }
            if client_id == "dynamic_agent_client":
                params["agent_name_hint"] = "OpenReel JP"
            elif account and account.get("email"):
                params["login_hint"] = account["email"]
            # id_token_hint is optional. Omit it to keep JWTs out of browser-facing JSON/URLs.
            if self._credentials and PLAN_SCOPE not in self._credentials.scopes:
                params["prompt"] = "consent"
            self._pending = attempt
            self._error = self._error_code = None
            self._message = "開いたChatGPTの画面で接続を許可してください。"
            return {"authorization_url": AUTHORIZE_URL + "?" + urlencode(params), "status": self._status()}

    async def cancel(self) -> dict[str, Any]:
        await self._ensure_loaded()
        async with self._lock:
            self._pending = None
            self._error = self._error_code = None
            self._message = "ログインを中断しました。"
            return self._status()

    async def _get_discovery(self) -> dict[str, Any]:
        if self._discovery is not None:
            return self._discovery
        data = await self._request_json("GET", DISCOVERY_URL)
        if data.get("issuer") != ISSUER:
            raise ChatGPTAuthError("invalid_discovery", "OpenAIの認証情報を確認できませんでした。")
        for field_name in ("jwks_uri", "revocation_endpoint"):
            address = data.get(field_name)
            parts = urlsplit(address) if isinstance(address, str) else None
            if (
                not parts
                or parts.scheme != "https"
                or parts.netloc != "auth.openai.com"
                or parts.fragment
                or parts.query
            ):
                raise ChatGPTAuthError("invalid_discovery", "OpenAIの認証先を確認できませんでした。")
        self._discovery = data
        return data

    async def _request_json(self, method: str, url: str, **kwargs) -> dict[str, Any]:
        try:
            response = await self._http.request(method, url, follow_redirects=False, **kwargs)
        except httpx.HTTPError:
            raise ChatGPTAuthError(
                "network_error", "OpenAIに接続できません。通信を確認して再試行してください。", retryable=True
            ) from None
        if response.status_code != 200:
            error_code = ""
            try:
                raw = response.json().get("error")
                error_code = raw if isinstance(raw, str) else raw.get("code", "") if isinstance(raw, dict) else ""
            except (ValueError, AttributeError):
                pass
            if error_code in _TERMINAL_REFRESH:
                raise ChatGPTAuthError(
                    error_code, "ChatGPTの接続期限が切れました。もう一度ログインしてください。", requires_login=True
                )
            if error_code == "invalid_client":
                raise ChatGPTAuthError(
                    "invalid_client", "ChatGPTのアプリ登録を確認できません。接続設定を確認してください。"
                )
            raise ChatGPTAuthError(
                "provider_unavailable" if response.status_code >= 500 else "authorization_failed",
                "OpenAIで接続を完了できませんでした。時間をおいて再試行してください。",
                retryable=response.status_code >= 500 or response.status_code == 429,
            )
        try:
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError
            return data
        except ValueError:
            raise ChatGPTAuthError("invalid_response", "OpenAIの認証応答を読み取れませんでした。") from None

    async def _verify_id_token(self, token: str, client_id: str, nonce: str, *, refreshing: bool = False) -> dict:
        discovery = await self._get_discovery()
        try:
            header = jwt.get_unverified_header(token)
            if header.get("alg") != "RS256" or not isinstance(header.get("kid"), str):
                raise ValueError
            for attempt in range(2):
                if self._jwks is None or time.monotonic() - self._jwks_at > 3600 or attempt:
                    self._jwks = await self._request_json("GET", discovery["jwks_uri"])
                    self._jwks_at = time.monotonic()
                candidates = [k for k in self._jwks.get("keys", []) if k.get("kid") == header["kid"]]
                if len(candidates) == 1:
                    key = candidates[0]
                    if key.get("kty") != "RSA" or key.get("use", "sig") != "sig" or key.get("alg", "RS256") != "RS256":
                        raise ValueError
                    if "key_ops" in key and "verify" not in key["key_ops"]:
                        raise ValueError
                    break
            else:
                raise ValueError
            required = ["iss", "aud", "exp", "sub"] + ([] if refreshing else ["nonce"])
            claims = jwt.decode(
                token,
                jwt.PyJWK.from_dict(key).key,
                algorithms=["RS256"],
                audience=client_id,
                issuer=ISSUER,
                options={"require": required},
                leeway=0,
            )
            if not isinstance(claims.get("sub"), str) or not claims["sub"]:
                raise ValueError
            if "nonce" in claims and (
                not isinstance(claims["nonce"], str) or not hmac.compare_digest(claims["nonce"], nonce)
            ):
                raise ValueError
            audience = claims["aud"]
            if (isinstance(audience, list) and len(audience) > 1) or "azp" in claims:
                if claims.get("azp") != client_id:
                    raise ValueError
            return claims
        except ChatGPTAuthError:
            raise
        except (jwt.PyJWTError, ValueError, TypeError, KeyError, AttributeError):
            raise ChatGPTAuthError(
                "invalid_id_token",
                "ChatGPTの本人確認に失敗しました。もう一度ログインしてください。",
                requires_login=True,
            ) from None

    @staticmethod
    def _token_fields(data: dict, *, previous: _Credentials | None = None) -> dict[str, Any]:
        try:
            if not isinstance(data.get("access_token"), str) or not 1 <= len(data["access_token"]) <= 32768:
                raise ValueError
            if str(data.get("token_type", "")).lower() != "bearer":
                raise ValueError
            expires = float(data["expires_in"])
            if not math.isfinite(expires) or not 0 < expires <= 86400:
                raise ValueError
            scope = data.get("scope")
            if scope is None and previous is not None:
                scopes = previous.scopes
            elif scope is None:
                # Never infer consent from the requested scopes or callback query.
                scopes = []
            elif isinstance(scope, str):
                scopes = scope.split()
            else:
                raise ValueError
            refresh = data.get("refresh_token", "")
            if not isinstance(refresh, str) or len(refresh) > 32768:
                raise ValueError
            if "offline_access" in scopes and not refresh:
                raise ValueError
            earliest = float(data.get("earliest_refresh_at", 0) or 0)
            if not math.isfinite(earliest):
                raise ValueError
            return {
                "access_token": data["access_token"],
                "refresh_token": refresh,
                "scopes": scopes,
                "expires_at": time.time() + expires,
                "earliest_refresh_at": earliest,
            }
        except (ValueError, TypeError, KeyError):
            raise ChatGPTAuthError(
                "invalid_token_response",
                "ChatGPTの接続情報が不足しています。もう一度ログインしてください。",
                requires_login=True,
            ) from None

    async def _delete_key(self, key: str | None) -> None:
        if key and self._store.available:
            try:
                await asyncio.to_thread(self._store.delete, key)
            except Exception:
                # The metadata pointer is removed first, so this stale record is never restored.
                self._storage_warning = (
                    "保存先から古い接続情報を削除できませんでした。ChatGPTの使用量設定でも接続を解除できます。"
                )

    async def _save_credentials(self, credentials: _Credentials, claims: dict) -> None:
        old = self._account(credentials.account_id)
        old_key = old.get("credential_key") if old else None
        new_key = credentials.account_id + ":" + uuid.uuid4().hex
        credentials.key = None
        if self._store.available and self._storage == "keyring":
            try:
                credentials.key = new_key
                payload = json.dumps(vars(credentials), ensure_ascii=False)
                await asyncio.to_thread(self._store.set, new_key, payload)
                if await asyncio.to_thread(self._store.get, new_key) != payload:
                    raise ValueError
            except Exception:
                credentials.key = None
                self._storage = "memory"
                self._storage_warning = "安全な保存先に保存できないため、接続はこの起動中だけ有効です。"
                await self._delete_key(new_key)
        metadata = {**self._metadata, "accounts": [dict(a) for a in self._metadata["accounts"]]}
        account = {
            "id": credentials.account_id,
            "client_id": credentials.client_id,
            "subject": credentials.subject,
            "email": str(claims.get("email", old.get("email", "") if old else ""))[:320],
            "name": str(claims.get("name", old.get("name", "") if old else ""))[:200],
            "credential_key": credentials.key,
        }
        metadata["accounts"] = [a for a in metadata["accounts"] if a["id"] != credentials.account_id] + [account]
        metadata["active_id"] = credentials.account_id
        try:
            self._write_metadata(metadata)
        except ChatGPTAuthError:
            await self._delete_key(credentials.key)
            raise
        self._metadata = metadata
        self._credentials = credentials
        self._credential_epoch += 1
        await self._delete_key(old_key)

    async def complete_callback(
        self,
        *,
        code: str | None = None,
        state: str | None = None,
        client_id: str | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        # Losing the browser HTTP connection must not abandon a code exchange
        # after OpenAI has already issued credentials. Explicit cancel/logout
        # still invalidates the attempt while the transaction finishes.
        transaction = asyncio.create_task(
            self._complete_callback(code=code, state=state, client_id=client_id, error=error)
        )
        try:
            return await asyncio.shield(transaction)
        except asyncio.CancelledError:
            try:
                await transaction
            except ChatGPTAuthError:
                pass
            raise

    async def _complete_callback(
        self,
        *,
        code: str | None = None,
        state: str | None = None,
        client_id: str | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        await self._ensure_loaded()
        async with self._lock:
            pending = self._pending
            if pending is None or pending.expires_at <= time.time():
                self._pending = None
                raise ChatGPTAuthError(
                    "login_expired", "ログインが中断されたか、待ち時間が切れました。もう一度接続してください。"
                )
            if (
                not isinstance(state, str)
                or len(state) > 512
                or not hmac.compare_digest(state.encode(), pending.state.encode())
            ):
                raise ChatGPTAuthError(
                    "invalid_state", "ログインの戻り先を確認できませんでした。アプリから接続をやり直してください。"
                )
            if pending.processing:
                raise ChatGPTAuthError(
                    "callback_used", "このログイン応答は処理済みです。アプリの接続状態を確認してください。"
                )
            if error:
                self._pending = None
                self._message = "ChatGPTへの接続は許可されませんでした。必要なときに再接続できます。"
                self._error = self._message
                self._error_code = "access_denied"
                return self._status()
            issued_id = client_id or (pending.client_id if pending.client_id != "dynamic_agent_client" else "")
            if (
                not isinstance(issued_id, str)
                or not _ID.fullmatch(issued_id)
                or issued_id == "dynamic_agent_client"
                or (pending.client_id != "dynamic_agent_client" and issued_id != pending.client_id)
                or not isinstance(code, str)
                or not 1 <= len(code) <= 8192
            ):
                self._pending = None
                self._error_code = "invalid_callback"
                self._error = "ChatGPTの登録応答が不正です。アプリから接続をやり直してください。"
                raise ChatGPTAuthError(self._error_code, self._error)
            pending.processing = True
        response: dict[str, Any] = {}
        saved = False
        try:
            async with self._disk_lock():
                response = await self._request_json(
                    "POST",
                    TOKEN_URL,
                    data={
                        "grant_type": "authorization_code",
                        "client_id": issued_id,
                        "code": code,
                        "code_verifier": pending.verifier,
                        "redirect_uri": pending.redirect_uri,
                        "resource": RESOURCE,
                    },
                )
                fields = self._token_fields(response)
                id_token = response.get("id_token")
                if not isinstance(id_token, str) or not 1 <= len(id_token) <= 32768:
                    raise ChatGPTAuthError(
                        "invalid_id_token", "ChatGPTの本人確認情報がありません。", requires_login=True
                    )
                claims = await self._verify_id_token(id_token, issued_id, pending.nonce)
                if pending.subject is not None and claims["sub"] != pending.subject:
                    raise ChatGPTAuthError(
                        "account_mismatch", "選択したアカウントと一致しません。別のアカウントとして接続してください。"
                    )
                credentials = _Credentials(
                    account_id=self._account_id(issued_id, claims["sub"]),
                    client_id=issued_id,
                    subject=claims["sub"],
                    id_token=id_token,
                    nonce=pending.nonce,
                    **fields,
                )
                async with self._lock:
                    if self._pending is not pending or self._closed:
                        raise ChatGPTAuthError("login_cancelled", "ログインは中断されました。")
                    await self._sync_metadata()
                    await self._save_credentials(credentials, claims)
                    saved = True
                    self._pending = None
                    self._retry_client_id = None
                    self._error = self._error_code = None
                    if PLAN_SCOPE not in credentials.scopes:
                        self._error_code = "plan_permission_missing"
                        self._error = (
                            "ログインはできましたが、ChatGPTプランの利用が許可されていません。"
                            "再接続して利用を許可してください。"
                        )
                    return self._status()
        except ChatGPTAuthError as exc:
            async with self._lock:
                if self._pending is pending:
                    self._pending = None
                    self._error, self._error_code = str(exc), exc.code
                    if exc.code == "invalid_grant":
                        self._retry_client_id = issued_id
            raise
        except asyncio.CancelledError:
            async with self._lock:
                if self._pending is pending:
                    self._pending = None
                    self._message = "ログインを中断しました。"
            raise
        finally:
            if not saved and isinstance(response.get("refresh_token"), str):
                await self._revoke(issued_id, response["refresh_token"])

    async def _clear_active_credentials(self) -> None:
        account = self._account(self._metadata.get("active_id"))
        key = account.get("credential_key") if account else None
        metadata = {**self._metadata, "accounts": [dict(a) for a in self._metadata["accounts"]]}
        for item in metadata["accounts"]:
            if account and item["id"] == account["id"]:
                item["credential_key"] = None
        self._write_metadata(metadata)
        self._metadata = metadata
        self._credentials = None
        self._credential_epoch += 1
        await self._delete_key(key)

    async def get_access_token(self) -> str:
        # A cancelled analysis request must not lose a rotating refresh token.
        # Finish the short credential transaction, then propagate cancellation.
        transaction = asyncio.create_task(self._get_access_token())
        try:
            return await asyncio.shield(transaction)
        except asyncio.CancelledError:
            try:
                await transaction
            except ChatGPTAuthError:
                pass
            raise

    async def _get_access_token(self) -> str:
        await self._ensure_loaded()
        async with self._disk_lock():
            async with self._lock:
                await self._sync_metadata()
                current = self._credentials
                if not current:
                    raise ChatGPTAuthError("login_required", "ChatGPTにログインしてください。", requires_login=True)
                if PLAN_SCOPE not in current.scopes:
                    raise ChatGPTAuthError(
                        "plan_permission_missing",
                        "ChatGPTプランの利用を許可して再接続してください。",
                        requires_login=True,
                    )
                now = time.time()
                if current.expires_at > now + 60 or (
                    current.earliest_refresh_at > now and current.expires_at > now + 5
                ):
                    return current.access_token
                epoch = self._credential_epoch
                if not current.refresh_token:
                    await self._clear_active_credentials()
                    raise ChatGPTAuthError(
                        "login_required", "接続期限が切れました。再ログインしてください。", requires_login=True
                    )
            response: dict[str, Any] = {}
            saved = False
            try:
                response = await self._request_json(
                    "POST",
                    TOKEN_URL,
                    data={
                        "grant_type": "refresh_token",
                        "client_id": current.client_id,
                        "refresh_token": current.refresh_token,
                        "resource": RESOURCE,
                    },
                )
                fields = self._token_fields(response, previous=current)
                new_id_token = response.get("id_token", current.id_token)
                claims: dict = {"sub": current.subject}
                if "id_token" in response:
                    if not isinstance(new_id_token, str):
                        raise ChatGPTAuthError(
                            "invalid_id_token", "ChatGPTの本人確認に失敗しました。", requires_login=True
                        )
                    claims = await self._verify_id_token(
                        new_id_token, current.client_id, current.nonce, refreshing=True
                    )
                    if claims["sub"] != current.subject:
                        raise ChatGPTAuthError(
                            "account_mismatch",
                            "接続のアカウントが変わりました。もう一度ログインしてください。",
                            requires_login=True,
                        )
                replacement = _Credentials(
                    account_id=current.account_id,
                    client_id=current.client_id,
                    subject=current.subject,
                    id_token=new_id_token,
                    nonce=current.nonce,
                    **fields,
                )
                async with self._lock:
                    if epoch != self._credential_epoch or current is not self._credentials or self._closed:
                        raise ChatGPTAuthError(
                            "connection_changed",
                            "接続が変更されました。接続状態を確認してください。",
                            requires_login=True,
                        )
                    await self._save_credentials(replacement, claims)
                    saved = True
                    self._error = self._error_code = None
                    if PLAN_SCOPE not in replacement.scopes:
                        self._error_code = "plan_permission_missing"
                        self._error = "ChatGPTプランの利用許可がありません。再接続してください。"
                        raise ChatGPTAuthError(self._error_code, self._error, requires_login=True)
                    return replacement.access_token
            except ChatGPTAuthError as exc:
                async with self._lock:
                    if epoch == self._credential_epoch and current is self._credentials:
                        self._error, self._error_code = str(exc), exc.code
                        if exc.requires_login:
                            await self._clear_active_credentials()
                raise
            finally:
                if response.get("refresh_token") and not saved:
                    await self._revoke(current.client_id, response["refresh_token"])

    async def _revoke(self, client_id: str, refresh_token: str) -> bool:
        try:
            discovery = await self._get_discovery()
            for attempt in range(2):
                try:
                    response = await self._http.post(
                        discovery["revocation_endpoint"],
                        data={
                            "client_id": client_id,
                            "token": refresh_token,
                            "token_type_hint": "refresh_token",
                        },
                        follow_redirects=False,
                    )
                    if response.status_code == 200:
                        return True
                    if response.status_code < 500:
                        return False
                except (httpx.HTTPError, RuntimeError):
                    pass
                if not attempt:
                    await asyncio.sleep(0.2)
        except (ChatGPTAuthError, RuntimeError):
            pass
        return False

    async def logout(self) -> dict[str, Any]:
        await self._ensure_loaded()
        async with self._lock:
            self._pending = None
            credentials = self._credentials
            account = self._account(self._metadata.get("active_id"))
            had_saved_credentials = bool(account and account.get("credential_key"))
            self._credentials = None
            self._credential_epoch += 1
            epoch = self._credential_epoch
            self._error = self._error_code = None
            self._message = "ChatGPTとの接続を解除しています。"
        async with self._disk_lock():
            async with self._lock:
                # Do not restore a session merely because another refresh finished.
                self._metadata = self._read_metadata()
                if self._credential_epoch != epoch:
                    return self._status()
                await self._clear_active_credentials()
                epoch = self._credential_epoch
            revoked = (
                await self._revoke(credentials.client_id, credentials.refresh_token)
                if credentials and credentials.refresh_token
                else not had_saved_credentials
            )
        async with self._lock:
            if self._credential_epoch == epoch and self._pending is None:
                self._message = "ChatGPTとの接続を解除しました。"
                if not revoked:
                    self._message += " OpenAI側の解除は確認できません。ChatGPTの使用量設定でも接続を解除してください。"
                    self._error_code = "revocation_unconfirmed"
            return self._status()

    async def close(self) -> None:
        async with self._lock:
            self._closed = True
            self._pending = None
            self._credentials = None
            self._credential_epoch += 1
        if self._owns_http:
            async with self._operation_lock:
                await self._http.aclose()
