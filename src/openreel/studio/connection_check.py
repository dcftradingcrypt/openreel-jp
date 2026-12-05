"""An explicit, bounded live video check using the key held by the local app.

No credentials, provider bodies, or check results are written to disk. A passed
check proves one small video request for one key/model, not a complete job.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import hmac
import re
import secrets
import shutil
import uuid
from pathlib import Path

from . import __version__, media
from .analysis import StudioAnalysisError, _GeminiBackend, _ScanResponse
from .gemini_catalog import connection_check_thinking_level
from .gemini_errors import GEMINI_OPERATIONS, describe_gemini_error
from .media_setup import media_available
from .store import now

_PROMPT = """これはAPI接続確認用の2秒間の無音動画です。
実際に見える色・図形・動きを、window_summaryに短い日本語で記述してください。
今回は候補の選定を行わないため、eventsは空配列にしてください。
確認できない点がある場合だけwarningsに記載してください。見えない内容を想像しないでください。
"""


def _model_id(model: str) -> str:
    model = model.strip().removeprefix("models/")
    if not re.fullmatch(r"gemini-[A-Za-z0-9._-]{1,100}", model):
        raise ValueError("接続を確認するGeminiモデルを選んでください。")
    return model


async def create_sample(destination: Path) -> None:
    """Create a two-second moving test pattern; never read a user's video."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    await media._run_command(
        [
            *media._ffmpeg(), "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=8:duration=2",
            "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(destination),
        ],
        timeout=30,
        label="接続確認用の動画作成",
    )


class GeminiConnectionCheck:
    """One user-triggered check at a time, with at most one generation request."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.task: asyncio.Task | None = None
        self._salt = secrets.token_bytes(32)
        self._identity: bytes | None = None
        self._state = self._idle("")

    @property
    def active(self) -> bool:
        return self.task is not None and not self.task.done()

    @staticmethod
    def _idle(model: str) -> dict:
        return {
            "status": "idle", "stage": "短い動画での接続確認はまだ行っていません。",
            "error": None, "error_details": None, "model": model, "checked_at": None,
            "model_calls": 0, "max_model_calls": 1, "sample_seconds": 2,
            "scope": "sample_video", "full_job_verified": False,
        }

    def _binding(self, api_key: str, model: str) -> bytes:
        # A process-local, salted identity avoids retaining a second raw key.
        return hmac.digest(self._salt, (api_key.strip() + "\0" + model).encode(), hashlib.sha256)

    def status(self, api_key: str, model: str) -> dict:
        normalized = _model_id(model) if model else ""
        identity = self._binding(api_key, normalized)
        same = bool(api_key.strip()) and self._identity is not None and hmac.compare_digest(identity, self._identity)
        result = copy.deepcopy(self._state if same else self._idle(normalized))
        result["active"] = self.active
        result["active_model"] = self._state["model"] if self.active else None
        return result

    def start(self, api_key: str, model: str) -> dict:
        if self.active:
            raise ValueError("接続確認を実行中です。終わるまで待つか、確認を停止してください。")
        if not api_key.strip():
            raise ValueError("先にGemini APIキーを接続設定へ入力してください。")
        model = _model_id(model)
        if not media_available():
            raise ValueError("先に「動画処理の準備」を完了してください。")
        self._identity = self._binding(api_key, model)
        self._state = self._idle(model)
        self._state.update(status="running", stage="選択したモデルを確認しています。")
        self.task = asyncio.create_task(self._run(api_key.strip(), model, self._state))
        return self.status(api_key, model)

    async def _run(self, api_key: str, model: str, state: dict) -> None:
        backend = None
        directory = self.root / "connection-check" / uuid.uuid4().hex
        try:
            async with asyncio.timeout(240):
                backend = _GeminiBackend(
                    api_key, model, max_output_tokens=4096,
                    thinking_level=connection_check_thinking_level(model),
                )
                await backend.prepare()
                state["stage"] = "2秒の接続確認用動画を作っています。"
                sample = directory / "sample.mp4"
                await create_sample(sample)

                def reserve() -> None:
                    if state["model_calls"] >= 1:
                        raise StudioAnalysisError("接続確認のAI依頼は1回までです。自動では再送しません。")
                    state["model_calls"] += 1

                state["stage"] = "2秒の接続確認用動画を送信しています。"
                generating = asyncio.create_task(backend.generate(
                    _ScanResponse, _PROMPT, sample, 1, reserve, lambda: False,
                ))
                try:
                    while not generating.done():
                        await asyncio.wait({generating}, timeout=0.5)
                        operation = GEMINI_OPERATIONS.get(getattr(backend, "operation", "unknown"), "処理")
                        state["stage"] = f"短い動画で確認中：{operation}"
                    result = await generating
                finally:
                    if not generating.done():
                        generating.cancel()
                        try:
                            await generating
                        except asyncio.CancelledError:
                            pass
                if not result.window_summary.strip():
                    raise StudioAnalysisError("接続確認用の動画について、有効な説明が返りませんでした。")
                state.update(
                    status="passed", stage="2秒の動画の送信・解析・回答形式を確認しました。元動画の解析は未確認です。",
                    checked_at=now(),
                    checks={"model_metadata": True, "video_request": True, "structured_response": True},
                    warnings=list(backend.cleanup_warnings),
                )
        except asyncio.CancelledError:
            state.update(status="cancelled", stage="接続確認を停止しました。", error=None, error_details=None)
            raise
        except StudioAnalysisError as error:
            state.update(status="failed", error=str(error), error_details=copy.deepcopy(error.diagnostic))
        except media.MediaError:
            state.update(
                status="failed", error="接続確認用の動画を作れませんでした。「動画処理の準備」を確認してください。",
                error_details={"provider": "gemini", "code": "GEMINI_CHECK_MEDIA_ERROR", "operation": "prepare"},
            )
        except Exception as error:
            message, diagnostic = describe_gemini_error(
                error, operation=getattr(backend, "operation", "prepare"), model=model,
            )
            state.update(status="failed", error=message, error_details=diagnostic)
        finally:
            try:
                if backend is not None:
                    try:
                        await asyncio.wait_for(backend.close(), timeout=10)
                    except Exception:
                        pass
            finally:
                shutil.rmtree(directory, ignore_errors=True)
                if state["status"] == "failed":
                    state["stage"] = "短い動画での接続確認を完了できませんでした。"
                    if isinstance(state["error_details"], dict):
                        state["error_details"]["app_version"] = __version__
                if state["status"] != "running":
                    state["finished_at"] = now()

    async def cancel(self) -> dict:
        state = self._state
        if self.active:
            task = self.task
            # Two simultaneous cancel/disconnect requests must not interrupt
            # each other's file deletion or client shutdown.
            if not task.cancelling():
                task.cancel()
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                if not task.done():
                    raise
            # Cancellation before the task's first turn never enters _run().
            if state["status"] == "running":
                state.update(status="cancelled", stage="接続確認を停止しました。")
        else:
            # Key replacement/disconnect must invalidate even a previous pass.
            self._identity = None
            self._state = self._idle("")
            state = self._state
        return {
            **copy.deepcopy(state), "active": self.active,
            "active_model": self._state["model"] if self.active else None,
        }

    async def close(self) -> None:
        await self.cancel()
