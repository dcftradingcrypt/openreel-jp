"""Local Japanese application with optional browser-owned lifetime."""

from __future__ import annotations

import asyncio
import html
import json
import shutil
import time
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from email.header import decode_header
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from openreel.studio import __version__
from openreel.studio.chatgpt_auth import ChatGPTAuthError
from openreel.studio.gemini_catalog import (
    GEMINI_API_BASE_URL,
    GEMINI_API_VERSION,
    filter_gemini_models,
    recommend_gemini_model,
)
from openreel.studio.jobs import VIDEO_SUFFIXES, JobManager
from openreel.studio.media import MediaError
from openreel.studio.media_setup import MediaSetup, media_available
from openreel.studio.models import Span, StudioSettings
from openreel.studio.runtime import default_data_dir
from openreel.studio.store import IDENTIFIER, atomic_json


class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ConnectionRequest(RequestModel):
    api_key: str = Field(default="", max_length=512)
    model: str | None = Field(default=None, max_length=200)


class CreateRequest(RequestModel):
    input_path: str | None = Field(default=None, max_length=4096)
    source_id: str | None = Field(default=None, max_length=32)
    observation_job_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    youtube_url: str | None = Field(default=None, max_length=2048)
    settings: StudioSettings = Field(default_factory=StudioSettings)
    manual_segments: list[Span] | None = Field(default=None, min_length=1, max_length=3)
    connection_revision: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")

    @model_validator(mode="after")
    def one_source(self):
        if sum(bool(value) for value in [self.input_path, self.source_id, self.youtube_url]) != 1:
            raise ValueError("ファイル・パス・YouTube URLのいずれか1つを指定してください。")
        return self


class RenderRequest(RequestModel):
    candidate_ids: list[str] = Field(min_length=1, max_length=8)
    connection_revision: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    expected_model: str | None = Field(default=None, min_length=1, max_length=200)


class ResumeRequest(RequestModel):
    max_model_calls: int | None = Field(default=None, ge=1, le=200)
    model: str | None = Field(default=None, min_length=1, max_length=200)
    gemini_model_recovery: bool | None = None
    connection_revision: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    expected_model: str | None = Field(default=None, min_length=1, max_length=200)


class EditRequest(RequestModel):
    segments: list[Span] | None = Field(default=None, min_length=1, max_length=3)
    title: str | None = Field(default=None, min_length=1, max_length=300)
    selected: bool | None = None


class ChatGPTLoginRequest(RequestModel):
    account_id: str | None = Field(default=None, max_length=64)
    new_account: bool = False


def create_app(
    data_dir: Path | str | None = None, *, shutdown_callback: Callable[[], None] | None = None,
    auto_shutdown_on_browser_close: bool = False,
) -> FastAPI:
    root = Path(data_dir) if data_dir is not None else default_data_dir()
    manager = JobManager(root)
    media_setup = MediaSetup(root)
    auto_shutdown = auto_shutdown_on_browser_close and shutdown_callback is not None
    stopping = asyncio.Event()
    viewers: set[object] = set()
    last_view_closed = time.monotonic()
    has_viewed = False

    def request_shutdown() -> None:
        # Close presence streams before asking uvicorn to stop. Otherwise
        # graceful HTTP shutdown could wait forever for a live EventSource.
        if stopping.is_set():
            return
        stopping.set()
        if shutdown_callback is not None:
            shutdown_callback()

    async def watch_browser() -> None:
        while not stopping.is_set():
            await asyncio.sleep(1)
            grace = 15 if has_viewed else 90
            if not viewers and time.monotonic() - last_view_closed >= grace:
                request_shutdown()
                return

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        watcher = asyncio.create_task(watch_browser()) if auto_shutdown else None
        try:
            yield
        finally:
            stopping.set()
            if watcher is not None:
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)
            await media_setup.close()
            await manager.shutdown()

    app = FastAPI(title="OpenReel JP", version=__version__, lifespan=lifespan)
    app.state.manager = manager
    app.state.media_setup = media_setup
    # An opaque process-local revision binds a screen's selection to the
    # connection it saw. It contains no key-derived information and is never
    # persisted with a job. A restart also invalidates an old browser screen.
    app.state.gemini_connection_revision = uuid.uuid4().hex
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"])

    def require_current_connection(provider: str, revision: str | None) -> None:
        if (
            provider == "gemini" and revision is not None
            and revision != app.state.gemini_connection_revision
        ):
            raise HTTPException(409, "接続設定が変わりました。画面の接続状態を更新してから、もう一度操作してください。")

    def require_current_model(job: dict, expected: str | None) -> None:
        if expected is not None and expected != job["settings"].get("model"):
            raise HTTPException(
                409, "この作業のモデルが別の画面で変更されました。現在の設定を確認してから、もう一度操作してください。"
            )

    @app.middleware("http")
    async def local_origin(request: Request, call_next):
        if request.url.path.startswith("/api/"):
            origin = request.headers.get("origin")
            foreign = origin and urlparse(origin).netloc != request.url.netloc
            if foreign or request.headers.get("sec-fetch-site") == "cross-site":
                return JSONResponse({"detail": "このアプリの画面から操作してください。"}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        if request.url.path.startswith("/api/") or request.url.path == "/auth/callback":
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(KeyError)
    async def missing(request: Request, error: KeyError):
        return JSONResponse({"detail": str(error).strip("'")}, status_code=404)

    @app.exception_handler(ValueError)
    async def invalid(request: Request, error: ValueError):
        return JSONResponse({"detail": manager.safe_error(error)}, status_code=400)

    @app.exception_handler(MediaError)
    async def invalid_media(request: Request, error: MediaError):
        return JSONResponse({"detail": manager.safe_error(error)}, status_code=400)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError):
        # Do not echo submitted values: the body may contain an API key.
        messages = [f"{'.'.join(str(v) for v in item['loc'][1:])}: {item['msg']}" for item in error.errors()]
        return JSONResponse({"detail": "入力内容を確認してください。 " + " / ".join(messages)}, status_code=422)

    @app.get("/")
    async def index():
        return FileResponse(Path(__file__).parent / "frontend" / "index.html")

    @app.get("/api/system")
    async def system():
        try:
            chatgpt = await manager.chatgpt_auth.status()
        except ChatGPTAuthError as error:
            chatgpt = {"configured": False, "pending": False, "message": str(error), "error": str(error)}
        return {
            "name": "OpenReel JP",
            "version": __version__,
            "ffmpeg": bool(shutil.which("ffmpeg")),
            "ffprobe": bool(shutil.which("ffprobe")),
            "api_key_configured": bool(manager.api_key),
            "default_model": manager.default_model,
            "data_dir": str(manager.store.root),
            "warnings": manager.store.warnings,
            "providers": {
                "gemini": {
                    "configured": bool(manager.api_key), "model": manager.default_model,
                    "connection_revision": app.state.gemini_connection_revision,
                },
                "chatgpt": chatgpt,
                "manual": {"available": True},
            },
            "media_setup": media_setup.status(),
            "can_shutdown": shutdown_callback is not None,
            "auto_shutdown_on_browser_close": auto_shutdown,
        }

    @app.post("/api/setup/media")
    async def prepare_media():
        if any(not task.done() for task in manager.tasks.values()):
            raise ValueError("作業を停止してから動画処理の準備を行ってください。")
        return media_setup.start()

    @app.get("/api/browser-presence")
    async def browser_presence():
        if not auto_shutdown or stopping.is_set():
            # EventSource treats 204 as a permanent stop, not an error loop.
            return Response(status_code=204)

        async def events():
            nonlocal has_viewed, last_view_closed
            connection = object()
            viewers.add(connection)
            has_viewed = True
            try:
                # The browser owns this HTTP connection. No JS heartbeat
                # timer is required, so background-tab timer throttling does
                # not cause false exits. Disconnect cancels the generator.
                yield "retry: 1000\n: connected\n\n"
                while not stopping.is_set():
                    try:
                        await asyncio.wait_for(stopping.wait(), timeout=3)
                    except TimeoutError:
                        yield ": heartbeat\n\n"
            finally:
                viewers.discard(connection)
                if not viewers:
                    last_view_closed = time.monotonic()

        return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})

    @app.post("/api/shutdown")
    async def shutdown():
        if shutdown_callback is None:
            raise ValueError("起動したターミナルからアプリを終了してください。")
        # The response reaches the page before uvicorn starts graceful shutdown.
        asyncio.get_running_loop().call_later(0.3, request_shutdown)
        return {"stopping": True, "message": "作業を保存して終了します。"}

    @app.post("/api/chatgpt/login")
    async def chatgpt_login(request: Request, body: ChatGPTLoginRequest | None = None):
        if manager.provider_busy("chatgpt"):
            raise ValueError("ChatGPTを使う作業を停止してから接続先を変更してください。")
        port = request.url.port
        if port is None:
            raise ValueError("アプリを127.0.0.1の起動URLから開き直してください。")
        return await manager.chatgpt_auth.begin(
            redirect_uri=f"http://127.0.0.1:{port}/auth/callback",
            account_id=body.account_id if body else None,
            new_account=body.new_account if body else False,
        )

    @app.get("/api/chatgpt/status")
    async def chatgpt_status():
        return await manager.chatgpt_auth.status()

    @app.delete("/api/chatgpt/login")
    async def cancel_chatgpt_login():
        return await manager.chatgpt_auth.cancel()

    @app.delete("/api/chatgpt/connection")
    async def disconnect_chatgpt():
        if manager.provider_busy("chatgpt"):
            raise ValueError("ChatGPTを使う作業を停止してから接続を解除してください。")
        return await manager.chatgpt_auth.logout()

    @app.get("/auth/callback")
    async def chatgpt_callback(
        code: str | None = None,
        state: str | None = None,
        client_id: str | None = None,
        error: str | None = None,
    ):
        status_code = 200
        try:
            status = await manager.chatgpt_auth.complete_callback(
                code=code, state=state, client_id=client_id, error=error
            )
            connected = status.get("configured") and not status.get("error")
            title = "ChatGPTへの接続ができました" if connected else "ChatGPTへの接続を完了できませんでした"
            status_code = 200 if connected else 400
            message = status["message"]
        except ChatGPTAuthError as problem:
            status_code = 400
            title = "ChatGPTへの接続を完了できませんでした"
            message = str(problem)
        # No submitted query or token is reflected into the page. Remove OAuth
        # parameters from browser history before the user follows the home link.
        return HTMLResponse(
            '<!doctype html><html lang="ja"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>OpenReel JP 接続</title><style>'
            'body{font-family:system-ui,sans-serif;max-width:40rem;margin:12vh auto;padding:24px;line-height:1.8}'
            'a{color:#116455;font-weight:bold}h1{font-size:1.5rem}</style>'
            '<script>history.replaceState(null,"","/auth/callback");</script>'
            f'<h1>{html.escape(title)}</h1><p>{html.escape(message)}</p>'
            '<p>元のアプリ画面に戻って続けられます。</p><a href="/">OpenReel JPに戻る</a></html>',
            status_code=status_code,
        )

    @app.post("/api/connection")
    async def connect(body: ConnectionRequest):
        key = body.api_key.strip()
        selected = StudioSettings(model=body.model).model if body.model and body.model.strip() else None
        if key and key != manager.api_key:
            if manager.provider_busy("gemini"):
                raise ValueError("Geminiを使う作業を停止してから接続設定を変更してください。")
            manager.api_key = key
            app.state.gemini_connection_revision = uuid.uuid4().hex
        if selected:
            manager.default_model = selected
        return {
            "configured": bool(manager.api_key), "model": manager.default_model, "verified": False,
            "connection_revision": app.state.gemini_connection_revision,
        }

    @app.delete("/api/connection")
    async def disconnect():
        if manager.provider_busy("gemini"):
            raise ValueError("処理を停止してから接続設定を消してください。")
        manager.api_key = ""
        app.state.gemini_connection_revision = uuid.uuid4().hex
        return {"configured": False, "connection_revision": app.state.gemini_connection_revision}

    @app.get("/api/models")
    async def models(provider: str = "gemini"):
        if provider == "chatgpt":
            import httpx

            token = await manager.chatgpt_auth.get_access_token()
            try:
                async with httpx.AsyncClient(timeout=30, follow_redirects=False, trust_env=False) as client:
                    response = await client.get(
                        "https://api.openai.com/v1/models", headers={"Authorization": "Bearer " + token}
                    )
                    response.raise_for_status()
                    catalog = response.json().get("models", [])
                found = [
                    {"id": item["slug"], "name": item.get("display_name") or item["slug"]}
                    for item in catalog
                    if isinstance(item, dict) and item.get("visibility") == "list"
                    and isinstance(item.get("slug"), str) and item["slug"]
                ]
                return {
                    "models": found,
                    "recommended_model": found[0]["id"] if found else None,
                    "verified": False,
                }
            except (httpx.HTTPError, ValueError, TypeError, AttributeError):
                raise HTTPException(
                    502, "ChatGPTのモデル一覧を取得できませんでした。接続状態を確認して再試行してください。"
                ) from None
        if provider != "gemini":
            raise ValueError("接続方法を選び直してください。")
        manager.require_key()
        api_key = manager.api_key
        connection_revision = app.state.gemini_connection_revision

        async def fetch_models():
            from google import genai
            from google.genai import types

            client = genai.Client(
                api_key=api_key, vertexai=False,
                http_options=types.HttpOptions(
                    base_url=GEMINI_API_BASE_URL, api_version=GEMINI_API_VERSION, timeout=30000,
                ),
            )
            try:
                items = []
                async for item in await client.aio.models.list():
                    items.append(item)
                return filter_gemini_models(items)
            finally:
                await client.aio.aclose()
                client.close()

        try:
            found = await asyncio.wait_for(fetch_models(), 45)
            require_current_connection("gemini", connection_revision)
            preferred = recommend_gemini_model(found, manager.default_model)
            return {
                "models": found, "recommended_model": preferred, "verified": False,
                "connection_revision": connection_revision,
            }
        except HTTPException:
            raise
        except Exception as error:
            from openreel.studio.gemini_errors import describe_gemini_error

            require_current_connection("gemini", connection_revision)
            message, _ = describe_gemini_error(error, operation="models", model=manager.default_model)
            raise HTTPException(502, message) from None

    @app.post("/api/uploads")
    async def upload(file: UploadFile = File(...)):
        if not media_available():
            await file.close()
            raise ValueError("先に「動画処理の準備」を完了してください。")
        try:
            # Browsers send the filename as UTF-8. Some Windows HTTP clients
            # send an RFC 2047 encoded word instead; decode before validation.
            parts = decode_header(file.filename or "source.mp4")
            decoded = "".join(
                part.decode(encoding or "utf-8", errors="strict") if isinstance(part, bytes) else part
                for part, encoding in parts
            )
            name = Path(decoded.replace("\\", "/")).name
        except (LookupError, UnicodeError, ValueError):
            await file.close()
            raise ValueError("動画のファイル名を読み取れません。名前を変更して選び直してください。") from None
        if not name or "\x00" in name or Path(name).suffix.lower() not in VIDEO_SUFFIXES:
            await file.close()
            raise ValueError("MP4 / MOV / MKV / WEBMなどの動画ファイルを選んでください。")
        source_id = uuid.uuid4().hex
        directory = manager.store.uploads_root / source_id
        directory.mkdir(parents=True)
        destination = directory / name
        size = 0
        try:
            with destination.open("xb") as stream:
                while block := await file.read(1024 * 1024):
                    size += len(block)
                    if size > 12 * 1024**3:
                        raise ValueError("12GBを超える動画はローカルのファイルパスを指定してください。")
                    stream.write(block)
            if size == 0:
                raise ValueError("空の動画ファイルは読み込めません。")
            from openreel.studio.media import probe

            media = await probe(destination)
            atomic_json(directory / "source.json", {"path": str(destination), "name": name, "size": size})
        except BaseException:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        finally:
            await file.close()
        return {"source_id": source_id, "name": name, "media": media.model_dump(mode="json")}

    @app.post("/api/jobs", status_code=201)
    async def create_job(body: CreateRequest):
        if not media_available():
            raise ValueError("先に「動画処理の準備」を完了してください。")
        require_current_connection(body.settings.provider, body.connection_revision)
        await manager.check_connection(body.settings)
        require_current_connection(body.settings.provider, body.connection_revision)
        source = body.input_path
        if body.source_id:
            if not IDENTIFIER.fullmatch(body.source_id):
                raise ValueError("動画を選び直してください。")
            metadata = manager.store.uploads_root / body.source_id / "source.json"
            if not metadata.is_file():
                raise ValueError("読み込んだ動画が見つかりません。動画を選び直してください。")
            saved = json.loads(metadata.read_text(encoding="utf-8"))
            source = saved["path"]
            if not Path(source).resolve().is_relative_to(metadata.parent.resolve()):
                raise ValueError("動画の保存先が一致しません。動画を選び直してください。")
        return manager.create(
            body.settings, source=source, url=body.youtube_url, manual_segments=body.manual_segments,
            observation_job_id=body.observation_job_id,
        )

    @app.get("/api/jobs")
    async def list_jobs():
        return {"jobs": manager.store.all()}

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str):
        return manager.store.get(job_id)

    @app.post("/api/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str):
        return await manager.cancel(job_id)

    @app.post("/api/jobs/{job_id}/resume")
    async def resume_job(job_id: str, body: ResumeRequest | None = None):
        job = manager.store.get(job_id)
        uses_ai = job.get("resume_action", "analyze") == "analyze" or job["settings"].get("review_export")
        if uses_ai:
            require_current_connection(
                job["settings"].get("provider", "gemini"), body.connection_revision if body else None,
            )
        require_current_model(job, body.expected_model if body else None)
        if uses_ai:
            await manager.check_connection(StudioSettings.model_validate(job["settings"]))
            require_current_connection(
                job["settings"].get("provider", "gemini"), body.connection_revision if body else None,
            )
        require_current_model(job, body.expected_model if body else None)
        return manager.resume(
            job_id, max_model_calls=body.max_model_calls if body else None, model=body.model if body else None,
            gemini_model_recovery=body.gemini_model_recovery if body else None,
        )

    @app.post("/api/jobs/{job_id}/render")
    async def render_job(job_id: str, body: RenderRequest):
        job = manager.store.get(job_id)
        if job["settings"].get("review_export"):
            require_current_connection(job["settings"].get("provider", "gemini"), body.connection_revision)
        require_current_model(job, body.expected_model)
        if job["settings"].get("review_export"):
            await manager.check_connection(StudioSettings.model_validate(job["settings"]))
            require_current_connection(job["settings"].get("provider", "gemini"), body.connection_revision)
        require_current_model(job, body.expected_model)
        return manager.render(job_id, body.candidate_ids)

    @app.patch("/api/jobs/{job_id}/candidates/{candidate_id}")
    async def edit_candidate(job_id: str, candidate_id: str, body: EditRequest):
        return manager.edit_candidate(job_id, candidate_id, body.model_dump(exclude_none=True))

    @app.get("/api/jobs/{job_id}/source")
    async def serve_source(job_id: str):
        job = manager.store.get(job_id)
        source = Path(job.get("source") or "")
        if not source.is_file() or source.suffix.lower() not in VIDEO_SUFFIXES:
            raise HTTPException(404, "元動画が見つかりません。")
        return FileResponse(source)

    @app.get("/api/jobs/{job_id}/clips/{candidate_id}")
    async def serve_export(job_id: str, candidate_id: str, download: bool = False):
        job = manager.store.get(job_id)
        export = job["exports"].get(candidate_id)
        if not export:
            raise HTTPException(404, "書き出しがまだありません。")
        path = Path(export["path"]).resolve()
        directory = (manager.store.job_dir(job_id) / "exports").resolve()
        if not path.is_file() or not path.is_relative_to(directory) or path.suffix != ".mp4":
            raise HTTPException(404, "書き出した動画が見つかりません。")
        return FileResponse(path, media_type="video/mp4", filename=path.name if download else None)

    @app.get("/api/jobs/{job_id}/report")
    async def download_report(job_id: str):
        job = manager.store.get(job_id)
        if not job.get("report"):
            raise HTTPException(404, "分析結果はまだありません。")
        payload = {
            "application": "OpenReel JP",
            "version": __version__,
            "source": job["name"],
            "source_sha256": job.get("source_fingerprint"),
            "settings": job["settings"],
            "report": job["report"],
            "exports": job["exports"],
            "updated_at": job["updated_at"],
        }
        return Response(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="openreel-jp-report.json"'},
        )

    return app
