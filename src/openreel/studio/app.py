"""Local Japanese application. Analysis survives closing the browser tab."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from openreel.studio import __version__
from openreel.studio.jobs import VIDEO_SUFFIXES, JobManager
from openreel.studio.media import MediaError
from openreel.studio.models import Span, StudioSettings
from openreel.studio.store import IDENTIFIER, atomic_json


class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ConnectionRequest(RequestModel):
    api_key: str = Field(default="", max_length=512)
    model: str | None = Field(default=None, max_length=200)


class CreateRequest(RequestModel):
    input_path: str | None = Field(default=None, max_length=4096)
    source_id: str | None = Field(default=None, max_length=32)
    youtube_url: str | None = Field(default=None, max_length=2048)
    settings: StudioSettings = Field(default_factory=StudioSettings)

    @model_validator(mode="after")
    def one_source(self):
        if sum(bool(value) for value in [self.input_path, self.source_id, self.youtube_url]) != 1:
            raise ValueError("ファイル・パス・YouTube URLのいずれか1つを指定してください。")
        return self


class RenderRequest(RequestModel):
    candidate_ids: list[str] = Field(min_length=1, max_length=8)


class ResumeRequest(RequestModel):
    max_model_calls: int | None = Field(default=None, ge=1, le=200)


class EditRequest(RequestModel):
    segments: list[Span] | None = Field(default=None, min_length=1, max_length=3)
    title: str | None = Field(default=None, min_length=1, max_length=300)
    selected: bool | None = None


def create_app(data_dir: Path | str | None = None) -> FastAPI:
    root = Path(data_dir or os.environ.get("OPENREEL_JP_DATA", "openreel_jp_data"))
    manager = JobManager(root)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        await manager.shutdown()

    app = FastAPI(title="OpenReel JP", version=__version__, lifespan=lifespan)
    app.state.manager = manager
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"])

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
        if request.url.path.startswith("/api/"):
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
        return {
            "name": "OpenReel JP",
            "version": __version__,
            "ffmpeg": bool(shutil.which("ffmpeg")),
            "ffprobe": bool(shutil.which("ffprobe")),
            "api_key_configured": bool(manager.api_key),
            "default_model": manager.default_model,
            "data_dir": str(manager.store.root),
            "warnings": manager.store.warnings,
        }

    @app.post("/api/connection")
    async def connect(body: ConnectionRequest):
        key = body.api_key.strip()
        if key:
            manager.api_key = key
        if body.model and body.model.strip():
            manager.default_model = StudioSettings(model=body.model).model
        return {"configured": bool(manager.api_key), "model": manager.default_model, "verified": False}

    @app.delete("/api/connection")
    async def disconnect():
        if any(not task.done() for task in manager.tasks.values()):
            raise ValueError("処理を停止してから接続設定を消してください。")
        manager.api_key = ""
        return {"configured": False}

    @app.get("/api/models")
    async def models():
        manager.require_key()

        async def fetch_models():
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=manager.api_key, http_options=types.HttpOptions(timeout=30000))
            try:
                found = []
                async for item in await client.aio.models.list():
                    name = (item.name or "").removeprefix("models/")
                    actions = item.supported_actions or []
                    if name.startswith("gemini-") and (not actions or "generateContent" in actions):
                        found.append({"id": name, "name": item.display_name or name})
                return found
            finally:
                await client.aio.aclose()

        try:
            return {"models": await asyncio.wait_for(fetch_models(), 45)}
        except Exception as error:
            raise HTTPException(
                502, "モデル一覧を取得できませんでした。キーと接続を確認してください。 " + manager.safe_error(error)
            ) from error

    @app.post("/api/uploads")
    async def upload(file: UploadFile = File(...)):
        name = Path((file.filename or "source.mp4").replace("\\", "/")).name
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
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            raise ValueError("FFmpegが見つかりません。セットアップ手順を確認してください。")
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
        return manager.create(body.settings, source=source, url=body.youtube_url)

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
        return manager.resume(job_id, max_model_calls=body.max_model_calls if body else None)

    @app.post("/api/jobs/{job_id}/render")
    async def render_job(job_id: str, body: RenderRequest):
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
