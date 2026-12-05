"""User-initiated FFmpeg preparation, scoped to this application's data folder.

The application does not redistribute FFmpeg. Windows users download the
published Gyan essentials ZIP and its SHA-256 directly from the distributor.
"""

from __future__ import annotations

import asyncio
import errno
import hashlib
import json
import logging
import os
import re
import shutil
import stat
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import httpx

from openreel.studio import __version__
from openreel.studio.runtime import configure_media_path
from openreel.studio.store import atomic_json

DOWNLOAD_URL = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
DISTRIBUTOR_URL = "https://www.gyan.dev/ffmpeg/builds/"
MAX_DOWNLOAD = 400 * 1024**2
MAX_UNPACKED = 1500 * 1024**2
_OPERATIONS = {"directory", "checksum", "download", "extract", "verify", "install"}
_EXCEPTION_NAMES = {
    "OSError", "PermissionError", "FileNotFoundError", "FileExistsError", "NotADirectoryError",
    "IsADirectoryError", "TimeoutError", "ConnectionError", "SSLError", "SSLCertVerificationError",
    "CertificateError", "HTTPStatusError", "HTTPError", "RequestError", "TransportError", "NetworkError",
    "ConnectError", "ReadError", "WriteError", "CloseError", "ProxyError", "TimeoutException",
    "ConnectTimeout", "ReadTimeout", "WriteTimeout", "PoolTimeout", "ProtocolError", "RemoteProtocolError",
    "LocalProtocolError", "UnsupportedProtocol", "TooManyRedirects", "DecodingError", "BadZipFile",
    "LargeZipFile", "ImportError", "ModuleNotFoundError", "ValueError", "TypeError", "AttributeError",
    "KeyError", "RuntimeError", "NotImplementedError", "UnicodeEncodeError", "UnicodeDecodeError", "MediaError",
}
# Only our own validation messages may be displayed verbatim. Library errors
# (including ValueError) can contain paths, proxy credentials or response data.
_VALIDATION_MESSAGES = {
    "配布ファイルが想定した大きさを超えています。",
    "配布ファイルの内容を安全に確認できませんでした。",
    "配布ファイルの構成が想定と異なります。",
    "動画処理に必要なファイルが配布ファイルにありません。",
    "動画処理ツールの起動を確認できませんでした。",
    "安全な接続で照合情報を取得できませんでした。",
    "配布ファイルの照合情報が正しくありません。",
    "配布ファイルの照合情報を読み取れませんでした。",
    "安全な接続で配布ファイルを取得できませんでした。",
    "配布元の照合値と一致しませんでした。少し待って「再試行」を押してください。",
}


def _describe_setup_error(error: Exception, operation: str) -> tuple[str, dict]:
    chain: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and len(chain) < 8 and all(current is not item for item in chain):
        chain.append(current)
        current = current.__cause__ or current.__context__
    names = {cls.__name__ for item in chain for cls in type(item).__mro__}
    safe_names = [type(item).__name__ if type(item).__name__ in _EXCEPTION_NAMES else "Exception" for item in chain]
    status = next((
        value for item in chain
        if type(value := getattr(getattr(item, "response", None), "status_code", None)) is int
        and 100 <= value <= 599
    ), None)
    details: dict = {
        "operation": operation if operation in _OPERATIONS else "unknown",
        "exception_type": safe_names[0],
        "cause_types": safe_names[1:],
        "http_status": status,
        "app_version": __version__ if re.fullmatch(r"[0-9A-Za-z.+-]{1,40}", __version__) else "unknown",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    for attribute in ("errno", "winerror"):
        number = next((
            value for item in chain
            if type(value := getattr(item, attribute, None)) is int and -(2**31) <= value < 2**31
        ), None)
        if number is not None:
            details[attribute] = number
    validation = next((message for message in _VALIDATION_MESSAGES if error.args == (message,)), None)
    if isinstance(error, ValueError) and validation is not None:
        message = validation
    elif status is not None:
        message = f"配布元から動画処理ツールを取得できませんでした（HTTP {status}）。少し待ってから再試行してください。"
    elif names & {"SSLError", "SSLCertVerificationError", "CertificateError"}:
        message = "配布元との安全な接続を確認できませんでした。PCの日時と接続環境の証明書設定を確認してください。"
    elif details.get("errno") in {errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)} or (
        details.get("winerror") in {39, 112}
    ):
        message = "動画処理ツールの保存先の空き容量が不足しています。空き容量を増やして再試行してください。"
    elif "PermissionError" in names or details.get("errno") in {errno.EACCES, errno.EPERM, errno.EROFS} or (
        details.get("winerror") in {5, 32, 33}
    ):
        message = (
            "動画処理ツールの保存先に書き込めませんでした。保存先の権限と、"
            "他のアプリがファイルを使用していないか確認してください。"
        )
    elif names & {"RequestError", "TransportError", "ConnectionError", "TimeoutError"}:
        message = (
            "動画処理ツールの配布元に接続できませんでした。"
            "インターネット接続とプロキシの設定を確認して、再試行してください。"
        )
    else:
        message = "動画処理の準備中にエラーが発生しました。アプリを再起動して、再試行してください。"
    return message, details


def media_available() -> bool:
    return bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def extract_tools(archive: Path, destination: Path) -> None:
    """Copy only the two expected binaries and notices; never use extractall."""
    with zipfile.ZipFile(archive) as source:
        members = source.infolist()
        if len(members) > 10000 or sum(m.file_size for m in members) > MAX_UNPACKED:
            raise ValueError("配布ファイルが想定した大きさを超えています。")
        binaries = {}
        notices = []
        for member in members:
            path = PurePosixPath(member.filename.replace("\\", "/"))
            mode = member.external_attr >> 16
            if path.is_absolute() or ".." in path.parts or ":" in str(path) or stat.S_ISLNK(mode):
                raise ValueError("配布ファイルの内容を安全に確認できませんでした。")
            if path.name in {"ffmpeg.exe", "ffprobe.exe"} and path.parent.name == "bin":
                if path.name in binaries or member.file_size < 1000:
                    raise ValueError("配布ファイルの構成が想定と異なります。")
                binaries[path.name] = member
            elif path.name.lower() in {"license", "license.txt", "readme.txt"} and member.file_size < 2 * 1024**2:
                notices.append(member)
        if set(binaries) != {"ffmpeg.exe", "ffprobe.exe"}:
            raise ValueError("動画処理に必要なファイルが配布ファイルにありません。")
        (destination / "bin").mkdir(parents=True)
        for name, member in binaries.items():
            with source.open(member) as input_file, (destination / "bin" / name).open("xb") as output:
                shutil.copyfileobj(input_file, output, 1024 * 1024)
        for index, member in enumerate(notices):
            name = PurePosixPath(member.filename).name
            with source.open(member) as input_file, (destination / f"notice-{index}-{name}").open("xb") as output:
                shutil.copyfileobj(input_file, output)


async def verify_tools(directory: Path) -> None:
    from openreel.studio.media import _run_command

    for name in ("ffmpeg.exe", "ffprobe.exe"):
        output = await _run_command(
            [str(directory / "bin" / name), "-version"],
            timeout=15,
            label="動画処理ツールの起動確認",
        )
        if not output.lower().startswith(name.removesuffix(".exe").encode() + b" version"):
            raise ValueError("動画処理ツールの起動を確認できませんでした。")


class MediaSetup:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.task: asyncio.Task | None = None
        self._status = "missing"
        self.progress = 0.0
        self.message = "動画の読み込みと書き出しに必要な準備を行ってください。"
        self.error: str | None = None
        self.error_details: dict | None = None
        configure_media_path(self.root)

    def status(self) -> dict:
        ready = media_available()
        return {
            "status": "ready" if ready else self._status,
            "progress": 1.0 if ready else self.progress,
            "message": "動画処理の準備ができています。" if ready else self.message,
            "error": None if ready else self.error,
            "error_details": None if ready else self.error_details,
            "download_url": DISTRIBUTOR_URL,
            "automatic_available": os.name == "nt",
        }

    def start(self) -> dict:
        if media_available() or (self.task and not self.task.done()):
            return self.status()
        if os.name != "nt":
            raise ValueError("この画面からの自動準備はWindows版で利用できます。FFmpegを導入して再起動してください。")
        self._status = "installing"
        self.progress = 0.0
        self.message = "動画処理ツールを配布元から取得しています。"
        self.error = None
        self.error_details = None
        self.task = asyncio.create_task(self._install())
        return self.status()

    async def _install(self) -> None:
        temporary = self.root / "tools" / (".download-" + uuid.uuid4().hex)
        archive = temporary / "ffmpeg.zip"
        prepared = temporary / "prepared"
        destination = self.root / "tools" / "ffmpeg"
        backup = self.root / "tools" / (".previous-" + uuid.uuid4().hex)
        installed = False
        operation = "directory"
        try:
            temporary.mkdir(parents=True)
            operation = "checksum"
            timeout = httpx.Timeout(60, connect=20)
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
                checksum = await client.get(DOWNLOAD_URL + ".sha256")
                checksum.raise_for_status()
                if any(r.url.scheme != "https" for r in [*checksum.history, checksum]):
                    raise ValueError("安全な接続で照合情報を取得できませんでした。")
                if len(checksum.content) > 10240:
                    raise ValueError("配布ファイルの照合情報が正しくありません。")
                match = re.match(r"\s*([a-fA-F0-9]{64})(?:\s|$)", checksum.text)
                if not match:
                    raise ValueError("配布ファイルの照合情報を読み取れませんでした。")
                expected = match[1].lower()
                size = 0
                digest = hashlib.sha256()
                operation = "download"
                async with client.stream("GET", DOWNLOAD_URL) as response:
                    response.raise_for_status()
                    if any(r.url.scheme != "https" for r in [*response.history, response]):
                        raise ValueError("安全な接続で配布ファイルを取得できませんでした。")
                    declared = response.headers.get("content-length", "0")
                    total = int(declared) if declared.isdigit() else 0
                    if total > MAX_DOWNLOAD:
                        raise ValueError("配布ファイルが想定した大きさを超えています。")
                    with archive.open("xb") as output:
                        async for block in response.aiter_bytes(1024 * 1024):
                            size += len(block)
                            if size > MAX_DOWNLOAD:
                                raise ValueError("配布ファイルが想定した大きさを超えています。")
                            digest.update(block)
                            output.write(block)
                            self.progress = min(0.85, size / total * 0.85) if total else 0.2
                            self.message = f"動画処理ツールを取得しています（{size // 1024**2} MB）。"
                if digest.hexdigest() != expected:
                    raise ValueError("配布元の照合値と一致しませんでした。少し待って「再試行」を押してください。")
            self.progress = 0.9
            self.message = "ファイルを照合し、動画処理ツールの起動を確認しています。"
            operation = "extract"
            # Shield disk work so shutdown waits before deleting the staging directory.
            extracting = asyncio.create_task(asyncio.to_thread(extract_tools, archive, prepared))
            try:
                await asyncio.shield(extracting)
            except asyncio.CancelledError:
                await extracting
                raise
            operation = "verify"
            await verify_tools(prepared)
            operation = "install"
            atomic_json(prepared / "download.json", {"url": DOWNLOAD_URL, "sha256": expected})
            if destination.exists():
                os.replace(destination, backup)
            try:
                os.replace(prepared, destination)
            except OSError:
                if backup.exists():
                    os.replace(backup, destination)
                raise
            configure_media_path(self.root)
            installed = True
            self._status = "ready"
            self.progress = 1.0
            self.message = "動画処理の準備ができています。"
        except asyncio.CancelledError:
            self._status = "missing"
            self.message = "準備を中断しました。次回、もう一度「動画処理の準備」を押してください。"
            raise
        except Exception as error:
            self._status = "failed"
            self.message = "動画処理の準備を完了できませんでした。"
            self.error, self.error_details = _describe_setup_error(error, operation)
            # The windowed app already sends this logger to app.log, which the
            # Windows release workflow retains. Never log the exception itself.
            try:
                logging.getLogger("uvicorn.error").error(
                    "media_setup_error %s", json.dumps(self.error_details, ensure_ascii=False, sort_keys=True),
                )
            except Exception:
                pass
            try:
                atomic_json(self.root / "logs" / "media-setup-error.json", self.error_details)
            except Exception:
                pass  # Logging cannot replace the original installation failure.
        finally:
            shutil.rmtree(temporary, ignore_errors=True)
            if installed:
                shutil.rmtree(backup, ignore_errors=True)

    async def close(self) -> None:
        if self.task and not self.task.done():
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
