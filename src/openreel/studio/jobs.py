"""Background analysis/render jobs, resumable across UI and server restarts."""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import signal
import subprocess
import uuid
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from openreel.studio import __version__
from openreel.studio.chatgpt_auth import ChatGPTAuth
from openreel.studio.gemini_catalog import DEFAULT_GEMINI_MODEL, GEMINI_API_VERSION
from openreel.studio.models import AnalysisReport, Candidate, Span, StudioSettings
from openreel.studio.runtime import configure_media_path, download_command
from openreel.studio.store import ACTIVE_STATUSES, JobStore, now

VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mpeg", ".mpg"}
ERROR_HISTORY_LIMIT = 20


def source_path(value: str) -> Path:
    path = Path(value.strip().strip('"')).expanduser().resolve()
    if not path.is_file() or path.suffix.lower() not in VIDEO_SUFFIXES:
        raise ValueError("読み込める動画ファイルを指定してください（MP4 / MOV / MKV / WEBM など）。")
    return path


def youtube_url(value: str) -> str:
    parsed = urlparse(value.strip())
    if parsed.scheme != "https" or parsed.username or parsed.password or parsed.port not in (None, 443):
        raise ValueError("https:// で始まるYouTube動画のURLを指定してください。")
    if parsed.hostname == "youtu.be":
        identifier = parsed.path.strip("/")
    elif parsed.hostname in {"youtube.com", "www.youtube.com", "m.youtube.com"}:
        if parsed.path == "/watch":
            identifier = parse_qs(parsed.query).get("v", [""])[0]
        elif parsed.path.startswith(("/shorts/", "/live/", "/embed/")):
            identifier = parsed.path.strip("/").split("/")[-1]
        else:
            identifier = ""
    else:
        identifier = ""
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", identifier):
        raise ValueError("YouTubeの動画1本を指すURLを指定してください。")
    return "https://www.youtube.com/watch?v=" + identifier


def fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


async def stop_download(process: asyncio.subprocess.Process) -> None:
    """Stop yt-dlp together with its FFmpeg child, including on Windows."""
    if process.returncode is not None:
        return
    if os.name == "nt":
        killer = await asyncio.create_subprocess_exec(
            "taskkill",
            "/PID",
            str(process.pid),
            "/T",
            "/F",
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        await killer.wait()
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        await asyncio.wait_for(process.wait(), 5)
    except asyncio.TimeoutError:
        try:
            os.killpg(process.pid, signal.SIGKILL) if os.name == "posix" else process.kill()
        except ProcessLookupError:
            pass
        await process.wait()


class JobManager:
    def __init__(self, root: Path):
        self.store = JobStore(root)
        configure_media_path(self.store.root)
        self.chatgpt_auth = ChatGPTAuth(self.store.root)
        self.api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        self.default_model = os.environ.get("OPENREEL_JP_MODEL", DEFAULT_GEMINI_MODEL)
        self.tasks: dict[str, asyncio.Task] = {}
        self.gate = asyncio.Semaphore(1)

    def safe_error(self, error: BaseException) -> str:
        message = str(error) or type(error).__name__
        if self.api_key:
            message = message.replace(self.api_key, "[非表示]")
        message = re.sub(r"AIza[0-9A-Za-z_-]{20,}", "[非表示]", message)
        message = re.sub(r"(?i)(api[_-]?key|key)=([^\s&]+)", r"\1=[非表示]", message)
        message = re.sub(r"(?i)(Bearer\s+)\S+", r"\1[非表示]", message)
        message = re.sub(r"(?i)(access_token|refresh_token|id_token|code|state)=([^\s&]+)", r"\1=[非表示]", message)
        return message[-1600:]

    def safe_error_details(self, diagnostic: object) -> dict | None:
        """Persist only bounded, known diagnostic fields, never a raw response."""
        if not isinstance(diagnostic, dict):
            return None
        details: dict = {}
        for field in (
            "provider", "operation", "operation_label", "code", "exception_type", "model", "sdk_version",
            "provider_status", "provider_reason",
            "api_version", "resource_kind", "model_check", "file_check", "finish_reason", "app_version",
        ):
            value = diagnostic.get(field)
            if isinstance(value, str) and value.strip():
                details[field] = self.safe_error(ValueError(value))[:200]
        status = diagnostic.get("http_status")
        if type(status) is int and 100 <= status <= 599:
            details["http_status"] = status
        retryable = diagnostic.get("retryable")
        if type(retryable) is bool:
            details["retryable"] = retryable
        for field in ("retry_count", "retry_limit"):
            value = diagnostic.get(field)
            if type(value) is int and 0 <= value <= 200:
                details[field] = value
        retry_stop_reason = diagnostic.get("retry_stop_reason")
        if isinstance(retry_stop_reason, str) and retry_stop_reason in {
            "attempt_limit", "job_budget", "delay_limit", "cancelled",
        }:
            details["retry_stop_reason"] = retry_stop_reason
        for field in ("model_available", "file_available"):
            if type(diagnostic.get(field)) is bool:
                details[field] = diagnostic[field]
        for field, allowed in (
            ("file_state", {"STATE_UNSPECIFIED", "PROCESSING", "ACTIVE", "FAILED", "UNKNOWN"}),
            ("response_issue", {"empty", "invalid_json", "incomplete", "blocked"}),
            ("block_reason", {
                "SAFETY", "OTHER", "BLOCKLIST", "PROHIBITED_CONTENT", "IMAGE_SAFETY",
                "MODEL_ARMOR", "JAILBREAK", "UNKNOWN",
            }),
        ):
            value = diagnostic.get(field)
            if isinstance(value, str) and value in allowed:
                details[field] = value
        file_error_code = diagnostic.get("file_error_code")
        if type(file_error_code) is int and 0 <= file_error_code <= 16:
            details["file_error_code"] = file_error_code
        return details or None

    def _remember_error(self, job: dict, *, occurred_at: str | None = None) -> None:
        """Keep a bounded, credential-free record before clearing a failure.

        The first failure and the latest failures survive retries and restarts.
        Old jobs have no exact failure timestamp or application version; do not
        label those records as failures produced by the current application.
        The enclosing store.save writes this history atomically with the job.
        """
        if not job.get("error"):
            return
        history = job.get("error_history")
        history = [item for item in history if isinstance(item, dict)] if isinstance(history, list) else []
        recorded_id = job.get("error_record_id")
        if recorded_id and any(item.get("id") == recorded_id for item in history):
            return
        details = self.safe_error_details(job.get("error_details")) or {}
        original_details = job.get("error_details")
        stage = original_details.get("stage") if isinstance(original_details, dict) else None
        if not isinstance(stage, str) or not stage:
            stage = job.get("stage") or "停止した工程の記録なし"
        details["stage"] = self.safe_error(ValueError(stage))
        settings = job.get("settings")
        if isinstance(settings, dict):
            for field, value in (self.safe_error_details({
                "provider": settings.get("provider"), "model": settings.get("model"),
            }) or {}).items():
                details.setdefault(field, value)
        record = {
            "id": uuid.uuid4().hex,
            "occurred_at": occurred_at,
            "recorded_at": now(),
            "message": self.safe_error(ValueError(job["error"])),
            "details": details,
            "action": job.get("resume_action") if job.get("resume_action") in {"analyze", "render", "manual"} else None,
        }
        history.append(record)
        if len(history) > ERROR_HISTORY_LIMIT:
            history = [history[0], *history[-(ERROR_HISTORY_LIMIT - 1):]]
        job["error_history"] = history
        job["error_record_id"] = record["id"]

    def _clear_error(self, job: dict) -> None:
        self._remember_error(job)
        job["error"] = None
        job["error_details"] = None
        job["error_record_id"] = None

    def require_key(self) -> None:
        if not self.api_key:
            raise ValueError("Gemini APIキーを接続設定に入力してください。動画の分析にはAPI接続が必要です。")

    def active(self, job_id: str) -> bool:
        task = self.tasks.get(job_id)
        return bool(task and not task.done())

    def provider_busy(self, provider: str) -> bool:
        return any(
            self.active(job["id"]) and job["settings"].get("provider", "gemini") == provider
            for job in self.store.all()
        )

    async def check_connection(self, settings: StudioSettings) -> None:
        if settings.provider == "gemini":
            self.require_key()
        elif settings.provider == "chatgpt":
            await self.chatgpt_auth.get_access_token()

    def backend_factory(self, settings: StudioSettings):
        if settings.provider != "chatgpt":
            return None
        from openreel.studio.chatgpt_backend import ChatGPTBackend

        return lambda config, cache_dir: ChatGPTBackend(
            model=config.model,
            get_access_token=self.chatgpt_auth.get_access_token,
            work_dir=cache_dir,
        )

    @staticmethod
    def validate_spans(spans: list[Span], settings: StudioSettings, duration: float | None = None) -> None:
        if not 1 <= len(spans) <= 3:
            raise ValueError("切り抜く区間は1〜3か所にしてください。")
        if any(a.end > b.start for a, b in zip(spans, spans[1:])):
            raise ValueError("区間は元動画の順序で、重ならないよう指定してください。")
        if duration is not None and any(span.end > duration + 0.02 for span in spans):
            raise ValueError("元動画の長さを超える区間は指定できません。")
        length = sum(span.end - span.start for span in spans)
        if not settings.min_seconds <= length <= settings.max_seconds:
            raise ValueError(f"合計の長さを{settings.min_seconds:g}〜{settings.max_seconds:g}秒にしてください。")

    def create(
        self,
        settings: StudioSettings,
        source: str | None = None,
        url: str | None = None,
        manual_segments: list[Span] | None = None,
        observation_job_id: str | None = None,
    ) -> dict:
        if settings.provider == "gemini":
            self.require_key()
        if settings.provider == "manual":
            self.validate_spans(manual_segments or [], settings)
        elif manual_segments is not None:
            raise ValueError("区間の指定は「AIなしで区間を指定」で利用できます。")
        if bool(source) == bool(url):
            raise ValueError("動画ファイルまたはYouTube URLを1つ指定してください。")
        path = source_path(source) if source else None
        canonical_url = youtube_url(url) if url else None
        if observation_job_id:
            prior = self.store.get(observation_job_id)
            if (settings.provider == "manual" or not prior.get("report") or not prior.get("source")
                    or not path or Path(prior["source"]).resolve() != path
                    or not prior.get("source_fingerprint") or self.active(observation_job_id)):
                raise ValueError("引き継ぐ作業には完了した分析と同じ元動画が必要です。")
        job = {
            "id": uuid.uuid4().hex,
            "name": path.name if path else "YouTube動画",
            "source": str(path) if path else None,
            "youtube_url": canonical_url,
            "settings": settings.model_dump(mode="json"),
            "status": "queued",
            "stage": "処理を待っています",
            "progress": 0.0,
            "media": None,
            "report": None,
            "exports": {},
            "warnings": [],
            "error": None,
            "error_details": None,
            "error_history": [],
            "error_record_id": None,
            "model_history": [],
            "analysis_model": None,
            "analysis_models": [],
            "created_at": now(),
            "updated_at": now(),
            "resume_action": "manual" if settings.provider == "manual" else "analyze",
            "manual_segments": [span.model_dump() for span in manual_segments] if manual_segments else None,
            "source_fingerprint": None,
            "observation_job_id": observation_job_id,
        }
        self.store.save(job)
        self.tasks[job["id"]] = asyncio.create_task(self._run(job["id"], job["resume_action"]))
        return job

    async def update_progress(self, job: dict, text: str, ratio: float) -> None:
        job["stage"] = text
        job["progress"] = max(0.0, min(1.0, ratio))
        self.store.save(job)

    async def _download(self, job: dict) -> Path:
        folder = self.store.job_dir(job["id"]) / "source"
        folder.mkdir(parents=True, exist_ok=True)
        job["status"] = "downloading"
        await self.update_progress(job, "YouTubeから元動画を取得しています", 0.01)
        command = [
            *download_command(),
            "--ignore-config",
            "--no-playlist",
            "--no-progress",
            "--restrict-filenames",
            "--merge-output-format",
            "mp4",
            "--max-filesize",
            "12G",
            "--socket-timeout",
            "30",
            "--retries",
            "3",
            "-f",
            "bv*[height<=2160]+ba/b[height<=2160]/b",
            "-o",
            str(folder / "source.%(ext)s"),
            "--",
            job["youtube_url"],
        ]
        options = (
            {"start_new_session": True}
            if os.name == "posix"
            else {
                "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW,
            }
        )
        spawning = asyncio.create_task(
            asyncio.create_subprocess_exec(
                *command,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                **options,
            )
        )
        try:
            process = await asyncio.shield(spawning)
        except asyncio.CancelledError:
            process = await spawning
            await stop_download(process)
            raise
        try:
            _, stderr = await asyncio.wait_for(process.communicate(), timeout=7200)
        except BaseException:
            await stop_download(process)
            raise
        if process.returncode:
            detail = stderr.decode("utf-8", errors="replace")[-900:]
            raise RuntimeError("動画を取得できませんでした。元の動画ファイルでも読み込めます。\n" + detail)
        videos = [p for p in folder.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES]
        if not videos:
            raise RuntimeError("動画ファイルが見つかりません。元の動画ファイルを指定してください。")
        result = max(videos, key=lambda path: path.stat().st_size)
        job["source"] = str(result.resolve())
        job["name"] = result.name
        self.store.save(job)
        return result

    async def _run(self, job_id: str, action: str) -> None:
        job = self.store.get(job_id)
        try:
            async with self.gate:
                self._clear_error(job)
                settings = StudioSettings.model_validate(job["settings"])
                if action == "analyze" or settings.review_export:
                    await self.check_connection(settings)
                source = source_path(job["source"]) if job.get("source") else await self._download(job)
                work = self.store.job_dir(job_id) / "analysis"
                work.mkdir(parents=True, exist_ok=True)
                from openreel.studio.media import probe

                media = await probe(source)
                job["media"] = media.model_dump(mode="json")
                current_hash = await asyncio.to_thread(fingerprint, source)
                if action == "render" and current_hash != job.get("source_fingerprint"):
                    raise RuntimeError("元動画が分析時から変わっています。新しい作業として分析してください。")
                if action == "analyze":
                    from openreel.studio.analysis import analyze_video, observation_compatible

                    scan_kwargs = {}
                    scan_settings = settings
                    prior_id = job.get("observation_job_id")
                    if prior_id:
                        prior = self.store.get(prior_id)
                        if prior.get("source_fingerprint") != current_hash:
                            raise RuntimeError(
                                "元動画が前回の分析時から変更されています。新しい作業として読み込んでください。"
                            )
                        previous = StudioSettings.model_validate(prior.get("observation_settings") or prior["settings"])
                        if observation_compatible(previous, settings):
                            scan_settings = previous
                            scan_kwargs = {
                                "observation_settings": previous,
                                "observation_work_dir": self.store.job_dir(prior_id) / "analysis",
                            }
                    job["status"] = "analyzing"
                    job["source_fingerprint"] = current_hash
                    job["observation_settings"] = scan_settings.model_dump(mode="json")
                    self.store.save(job)
                    report = await analyze_video(
                        source=source,
                        work_dir=work,
                        settings=settings,
                        api_key=self.api_key,
                        progress=lambda text, ratio: self.update_progress(job, text, ratio),
                        cancelled=lambda: job["status"] == "cancelled",
                        backend_factory=self.backend_factory(settings),
                        **scan_kwargs,
                    )
                    if await asyncio.to_thread(fingerprint, source) != current_hash:
                        raise RuntimeError("分析中に元動画が変更されました。元動画を閉じて再開してください。")
                    job["report"] = report.model_dump(mode="json")
                    # The requested model stays in settings; successful results
                    # can use another model after Gemini recovery. Old reports
                    # without provenance retain their recorded request model.
                    models_used = list(dict.fromkeys(report.models_used or [settings.model]))
                    job["analysis_models"] = models_used
                    job["analysis_model"] = models_used[0] if len(models_used) == 1 else None
                    job["status"] = "ready"
                    job["stage"] = (
                        "候補を確認して書き出してください" if report.candidates else "条件に合う候補がありませんでした"
                    )
                    job["progress"] = 1.0
                elif action == "manual":
                    spans = [Span.model_validate(item) for item in job.get("manual_segments") or []]
                    self.validate_spans(spans, settings, media.duration)
                    candidate = Candidate(
                        id="manual-1",
                        title="指定した区間",
                        reason="利用者が指定した区間です。映像AIによる内容判定はしていません。",
                        segments=spans,
                        main_relevance=0,
                        confidence=0,
                        complete=False,
                        status="needs_review",
                        selected=True,
                        warnings=["つながりと見切れを再生して確認してください。"],
                    )
                    report = AnalysisReport(
                        theme="手動で区間を指定",
                        summary="AIを使わず、指定した区間を元の順番でつなぎます。",
                        candidates=[candidate],
                    )
                    job["report"] = report.model_dump(mode="json")
                    job["source_fingerprint"] = current_hash
                    job["status"] = "ready"
                    job["stage"] = "指定した区間を確認して書き出してください"
                    job["progress"] = 1.0
                else:
                    await self._render(job, source, settings, work)
                self.store.save(job)
        except asyncio.CancelledError as interrupted:
            diagnostic = getattr(interrupted, "diagnostic", None)
            details = self.safe_error_details(diagnostic)
            if details and details.get("retry_stop_reason") == "cancelled":
                # This failure happened before cancellation. Keep its safe
                # fields without inventing the time of the earlier API error.
                stage = getattr(interrupted, "analysis_stage", None)
                stage = stage if isinstance(stage, str) and stage else job.get("stage") or "内容の確認"
                previous = getattr(interrupted, "retry_error_message", "Geminiが一時エラーを返しました。")
                job["error"] = self.safe_error(ValueError(f"自動再送を中断しました。直前のエラー：{previous}"))
                job["error_details"] = {
                    **details, "stage": self.safe_error(ValueError(stage)), "app_version": __version__,
                }
                self._remember_error(job)
                # App shutdown keeps an interrupted job's stage. Replace any
                # pending countdown with the application-owned analysis stage.
                job["stage"] = self.safe_error(ValueError(stage))
            if job["status"] != "interrupted":
                job["status"] = "cancelled"
                job["stage"] = "停止しました。保存した工程から再開できます。"
            self.store.save(job)
            raise
        except Exception as error:
            job["status"] = "failed"
            # Keep the window/operation visible instead of replacing it with a
            # generic failure. Analysis results and their cache remain untouched.
            failed_stage = getattr(error, "analysis_stage", None)
            if not isinstance(failed_stage, str) or not failed_stage:
                failed_stage = job.get("stage") or "処理を開始しています"
            job["stage"] = self.safe_error(ValueError(failed_stage))
            job["error"] = self.safe_error(error)
            job["error_details"] = self.safe_error_details(getattr(error, "diagnostic", None)) or {}
            job["error_details"].update(stage=job["stage"], app_version=__version__)
            self._remember_error(job, occurred_at=now())
            self.store.save(job)

    async def _render(self, job: dict, source: Path, settings: StudioSettings, work: Path) -> None:
        from openreel.studio.media import render_candidate

        job["status"] = "rendering"
        candidates = {c["id"]: Candidate.model_validate(c) for c in job["report"]["candidates"]}
        pending = job.get("render_candidate_ids", [])
        for index, candidate_id in enumerate(pending):
            candidate = candidates[candidate_id]
            old = job["exports"].get(candidate_id, {})
            if old.get("status") == "completed" and Path(old.get("path", "")).is_file():
                continue
            destination = self.store.job_dir(job["id"]) / "exports" / f"{candidate_id}.mp4"
            old_qc = old.get("qc") or {}
            reusable = (
                old.get("status") == "rendered"
                and old_qc.get("ok") is True and old_qc.get("full_decode") is True
                and old_qc.get("segments") == [span.model_dump() for span in candidate.segments]
                and old_qc.get("layout") == settings.layout
                and old_qc.get("aspect_ratio") == settings.aspect_ratio
                and old.get("path") == str(destination)
                and destination.is_file()
                and isinstance(old.get("render_fingerprint"), str)
                and await asyncio.to_thread(fingerprint, destination) == old["render_fingerprint"]
            )
            if reusable:
                result = old
                await self.update_progress(
                    job, f"{index + 1}/{len(pending)}本目の保存済み動画を再利用しています", index / len(pending)
                )
            else:
                await self.update_progress(
                    job, f"{index + 1}/{len(pending)}本目を書き出しています", index / len(pending)
                )
                qc = await render_candidate(source, destination, candidate, settings)
                result = {
                    "status": "rendered",
                    "path": str(destination),
                    "url": f"/api/jobs/{job['id']}/clips/{candidate_id}",
                    "qc": qc,
                    "render_fingerprint": await asyncio.to_thread(fingerprint, destination),
                    "review": {"status": "not_run", "reason": "映像AIによる完成確認は未実施です。"},
                }
            job["exports"][candidate_id] = result
            self.store.save(job)
            if settings.review_export:
                from openreel.studio.analysis import review_export

                await self.update_progress(
                    job, f"{index + 1}/{len(pending)}本目の完成動画を確認しています", (index + 0.8) / len(pending)
                )
                review = await review_export(
                    video=destination,
                    candidate=candidate,
                    settings=settings,
                    api_key=self.api_key,
                    work_dir=work,
                    progress=lambda text, ratio: self.update_progress(job, text, (index + 0.8) / len(pending)),
                    cancelled=lambda: job["status"] == "cancelled",
                    backend_factory=self.backend_factory(settings),
                )
                result["review"] = {
                    **review, "provider": settings.provider,
                    "model": review.get("model", settings.model),
                    "requested_model": settings.model, "checked_at": now(),
                    **({"api_version": GEMINI_API_VERSION} if settings.provider == "gemini" else {}),
                }
                job["report"]["model_calls"] = review.get("total_model_calls", job["report"].get("model_calls", 0))
            result["status"] = "completed"
            self.store.save(job)
        job["status"] = "completed"
        unverified = sum(
            job["exports"][identifier].get("review", {}).get("status") != "passed" for identifier in pending
        )
        job["stage"] = (
            f"書き出しが完了しました。{unverified}本は内容確認が未合格・未実施です。再生して確認してください。"
            if unverified
            else "書き出しとAIによる内容確認が完了しました。完成動画を再生して確認してください。"
        )
        if settings.provider == "manual":
            job["stage"] = "書き出しが完了しました。再生して仕上がりを確認してください。"
        job["progress"] = 1.0

    def resume(
        self, job_id: str, max_model_calls: int | None = None, model: str | None = None,
        gemini_model_recovery: bool | None = None,
    ) -> dict:
        job = self.store.get(job_id)
        if self.active(job_id):
            raise ValueError("この作業は処理中です。")
        if job["status"] not in {"cancelled", "failed", "interrupted"}:
            raise ValueError("再開できる中断中の作業ではありません。")
        action = job.get("resume_action", "analyze")
        if action == "analyze" or job["settings"].get("review_export"):
            if job["settings"].get("provider", "gemini") == "gemini":
                self.require_key()
        previous = StudioSettings.model_validate(job["settings"])
        if model is not None and previous.provider != "gemini":
            raise ValueError("再開時のモデル変更はGeminiの作業で利用できます。")
        if gemini_model_recovery is not None and previous.provider != "gemini":
            raise ValueError("別モデルで続ける設定はGeminiの作業で利用できます。")
        changes = {}
        if max_model_calls is not None:
            changes["max_model_calls"] = max_model_calls
        if model is not None:
            changes["model"] = model
        if gemini_model_recovery is not None:
            changes["gemini_model_recovery"] = gemini_model_recovery
        settings = StudioSettings.model_validate({**job["settings"], **changes})
        if settings.model != previous.model:
            job.setdefault("model_history", []).append({
                "from_model": previous.model, "to_model": settings.model, "action": action, "changed_at": now(),
            })
            if job.get("report") and not job.get("analysis_model") and not job.get("analysis_models"):
                models_used = job["report"].get("models_used") or [previous.model]
                job["analysis_models"] = list(dict.fromkeys(models_used))
                if len(job["analysis_models"]) == 1:
                    job["analysis_model"] = job["analysis_models"][0]
            for export in job.get("exports", {}).values():
                review = export.get("review")
                if isinstance(review, dict) and review.get("status") not in (None, "not_run"):
                    review.setdefault("model", previous.model)
                    review.setdefault("provider", previous.provider)
        self._clear_error(job)
        job["settings"] = settings.model_dump(mode="json")
        job["status"] = "queued"
        job["stage"] = (
            "選んだモデルで内容を確認し直します" if settings.model != previous.model and action == "analyze"
            else "保存済みの工程から再開します"
        )
        self.store.save(job)
        self.tasks[job_id] = asyncio.create_task(self._run(job_id, action))
        return job

    async def cancel(self, job_id: str) -> dict:
        job = self.store.get(job_id)
        task = self.tasks.get(job_id)
        if task and not task.done():
            job["status"] = "cancelled"
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            if job["status"] == "failed":
                # The provider may already have failed when cancellation
                # interrupts diagnostic reads or cleanup. Keep the failure's
                # original stage and saved record instead of a stop message.
                return job
        elif job["status"] in ACTIVE_STATUSES:
            job["status"] = "cancelled"
        else:
            return job
        job["stage"] = "停止しました。保存した工程から再開できます。"
        self.store.save(job)
        return job

    def render(self, job_id: str, candidate_ids: list[str]) -> dict:
        job = self.store.get(job_id)
        if self.active(job_id):
            raise ValueError("この作業は処理中です。")
        if not job.get("report"):
            raise ValueError("先に動画を分析してください。")
        if job["settings"].get("review_export"):
            if job["settings"].get("provider", "gemini") == "gemini":
                self.require_key()
        ids = list(dict.fromkeys(candidate_ids))
        candidates = {c["id"]: c for c in job["report"]["candidates"]}
        if not ids or len(ids) > 8 or any(i not in candidates for i in ids):
            raise ValueError("書き出す候補を1〜8本選んでください。")
        for candidate_id in ids:
            candidate = candidates[candidate_id]
            if candidate["status"] == "rejected":
                raise ValueError("見送りの候補は書き出せません。範囲を編集して内容を確認してください。")
            if candidate["status"] == "needs_review" and job["settings"].get("provider") != "manual":
                candidate["warnings"] = list(
                    dict.fromkeys(
                        candidate.get("warnings", [])
                        + ["要確認の候補を利用者が選択して書き出しました。自動採用ではありません。 "]
                    )
                )
        self._clear_error(job)
        job["resume_action"] = "render"
        job["render_candidate_ids"] = ids
        job["status"] = "queued"
        job["stage"] = "書き出しを待っています"
        self.store.save(job)
        self.tasks[job_id] = asyncio.create_task(self._run(job_id, "render"))
        return job

    def edit_candidate(self, job_id: str, candidate_id: str, changes: dict) -> dict:
        job = self.store.get(job_id)
        if self.active(job_id):
            raise ValueError("処理中は候補を編集できません。")
        if not job.get("report"):
            raise ValueError("候補がまだありません。")
        candidate = next((c for c in job["report"]["candidates"] if c["id"] == candidate_id), None)
        if candidate is None:
            raise KeyError("候補が見つかりません。")
        modified = dict(candidate)
        if "title" in changes:
            modified["title"] = changes["title"]
        if "selected" in changes:
            modified["selected"] = changes["selected"]
        if "segments" in changes:
            spans = [Span.model_validate(item) for item in changes["segments"]]
            if not 1 <= len(spans) <= 3:
                raise ValueError("切り抜く区間は1〜3か所にしてください。")
            if any(a.end > b.start for a, b in zip(spans, spans[1:])):
                raise ValueError("区間は元動画の順序で、重ならないよう指定してください。")
            duration = job["media"]["duration"]
            if any(span.end > duration + 0.02 for span in spans):
                raise ValueError("元動画の長さを超える区間は指定できません。")
            length = sum(span.end - span.start for span in spans)
            settings = StudioSettings.model_validate(job["settings"])
            if not settings.min_seconds <= length <= settings.max_seconds:
                raise ValueError(f"合計の長さを{settings.min_seconds:g}〜{settings.max_seconds:g}秒にしてください。")
            if [span.model_dump() for span in spans] != candidate["segments"]:
                modified["segments"] = [span.model_dump() for span in spans]
                modified["status"] = "needs_review"
                modified["complete"] = False
                modified["selected"] = False
                range_warning = (
                    "切り抜く範囲を変更しました。再生してつながりを確認してください。"
                    if job["settings"].get("provider") == "manual"
                    else "切り抜く範囲を変更しました。元の分析評価はこの範囲の品質を保証しません。"
                )
                modified["warnings"] = list(dict.fromkeys(candidate.get("warnings", []) + [range_warning]))
                old = job["exports"].pop(candidate_id, None)
                if old:
                    modified["warnings"].append("前回の書き出しは変更前のため、書き出し直してください。")
        validated = Candidate.model_validate(modified)
        candidate.clear()
        candidate.update(validated.model_dump(mode="json"))
        self.store.save(job)
        return job

    async def shutdown(self) -> None:
        pending = []
        for job_id, task in self.tasks.items():
            if not task.done():
                job = self.store.get(job_id)
                job["status"] = "interrupted"
                # Status explains the shutdown. Preserve the last operation so
                # a failure already received during cleanup keeps its context.
                self.store.save(job)
                task.cancel()
                pending.append(task)
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        await self.chatgpt_auth.close()
