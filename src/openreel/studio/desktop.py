"""Double-clickable local application, including frozen Windows installations."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

from openreel.studio import __version__
from openreel.studio.runtime import default_data_dir
from openreel.studio.store import atomic_json


class ExistingVersionMismatchError(RuntimeError):
    """The selected executable must not silently reuse a different version."""

    def __init__(self, version: object, url: str):
        running = version if isinstance(version, str) and re.fullmatch(r"[0-9A-Za-z.+_-]{1,80}", version) else "不明"
        reason = (
            "起動中のOpenReel JPの版を確認できません。" if running == "不明"
            else "別の版のOpenReel JPが起動しています。"
        )
        super().__init__(
            f"{reason}\n"
            f"開こうとした版：{__version__}\n現在動いている版：{running}\n\n"
            "開こうとした版は、まだ起動していません。\n"
            "ブラウザで次のURLを開いてください（起動中の版の終了操作用です）。\n"
            f"{url}\n\n"
            "その画面の「アプリを終了」を押し、終了後に使いたい実行ファイルを開き直してください。\n"
            "旧版はタブを閉じただけでは終了しない場合があります。"
        )


class InstanceLock:
    def __init__(self, root: Path):
        root.mkdir(parents=True, exist_ok=True)
        self.file = (root / "instance.lock").open("a+b")
        self.locked = False

    def acquire(self) -> bool:
        self.file.seek(0, os.SEEK_END)
        if not self.file.tell():
            self.file.write(b"0")
            self.file.flush()
        self.file.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.locked = True
        except OSError:
            return False
        return True

    def close(self) -> None:
        if self.locked:
            self.file.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self.file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.file.fileno(), fcntl.LOCK_UN)
        self.file.close()


def existing_url(root: Path) -> str | None:
    try:
        metadata = json.loads((root / "instance.json").read_text(encoding="utf-8"))
        port = metadata["port"]
        if type(port) is not int or not 1024 <= port <= 65535:
            return None
        url = f"http://127.0.0.1:{port}"
        # A local URL must never use a proxy configured in the user's shell.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url + "/api/system", timeout=1) as response:
            state = json.loads(response.read(128 * 1024))
        if (
            isinstance(state, dict) and state.get("name") == "OpenReel JP"
            and Path(state.get("data_dir", "")).resolve() == root.resolve()
        ):
            if state.get("version") != __version__:
                raise ExistingVersionMismatchError(state.get("version"), url)
            return url
    except (OSError, ValueError, KeyError, TypeError, urllib.error.URLError):
        pass
    return None


def bind_listener(port: int) -> socket.socket:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if os.name == "nt":
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    try:
        try:
            listener.bind(("127.0.0.1", port))
        except OSError:
            # Another app owns the customary port; keep it intact and use a free one.
            listener.bind(("127.0.0.1", 0))
        listener.listen(128)
        listener.setblocking(False)
        return listener
    except BaseException:
        listener.close()
        raise


def open_browser(url: str) -> None:
    try:
        opened = webbrowser.open(url)
    except webbrowser.Error:
        opened = False
    if not opened and os.name == "nt":
        import ctypes

        ctypes.windll.user32.MessageBoxW(
            None, f"アプリは起動しています。ブラウザで次のURLを開いてください。\n\n{url}",
            "OpenReel JP", 0x40,
        )


def run_desktop(data_dir: Path, *, port: int = 8765, no_browser: bool = False) -> None:
    import uvicorn

    from openreel.studio.app import create_app

    root = data_dir.expanduser().resolve()
    lock = InstanceLock(root)
    listener = None
    try:
        if not lock.acquire():
            for _ in range(20):
                url = existing_url(root)
                if url:
                    if not no_browser:
                        open_browser(url)
                    return
                time.sleep(0.25)
            raise RuntimeError("アプリはすでに起動中です。少し待って、もう一度開いてください。")
        log_dir = root / "logs"
        log_dir.mkdir(exist_ok=True)
        from logging.handlers import RotatingFileHandler

        handler = RotatingFileHandler(log_dir / "app.log", maxBytes=2 * 1024**2, backupCount=2, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        logger = logging.getLogger("uvicorn.error")
        logger.addHandler(handler)
        logger.setLevel(logging.WARNING)
        listener = bind_listener(port)
        actual_port = listener.getsockname()[1]
        url = f"http://127.0.0.1:{actual_port}"
        app = create_app(
            root, shutdown_callback=lambda: setattr(server, "should_exit", True),
            auto_shutdown_on_browser_close=not no_browser,
        )
        server = uvicorn.Server(uvicorn.Config(
            app, host="127.0.0.1", port=actual_port,
            access_log=False, log_config=None, log_level="warning", loop="asyncio", http="h11", ws="none",
            timeout_graceful_shutdown=10,
        ))
        atomic_json(root / "instance.json", {"port": actual_port, "pid": os.getpid()})

        def open_when_ready():
            for _ in range(150):
                if server.should_exit:
                    return
                if server.started:
                    open_browser(url)
                    return
                time.sleep(0.1)

        if not no_browser:
            threading.Thread(target=open_when_ready, daemon=True).start()
        if sys.stdout is not None:
            print(f"OpenReel JP: {url}", flush=True)
        try:
            server.run(sockets=[listener])
        finally:
            (root / "instance.json").unlink(missing_ok=True)
            logger.removeHandler(handler)
            handler.close()
    finally:
        if listener is not None:
            listener.close()
        lock.close()


def main() -> None:
    # PyInstaller's windowed mode has no console streams. Some dependencies
    # still write to them, including yt-dlp when invoked as a child worker.
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
    if len(sys.argv) > 1 and sys.argv[1] == "--runtime-check":
        # Build validation only: load both the module and the challenge script
        # resources from the frozen application, without contacting YouTube.
        from jwt.algorithms import RSAAlgorithm
        from yt_dlp_ejs.yt import solver

        if RSAAlgorithm is None or not solver.core().strip() or not solver.lib().strip():
            raise SystemExit(1)
        return
    if len(sys.argv) > 1 and sys.argv[1] == "--download-worker":
        import yt_dlp

        yt_dlp.main(sys.argv[2:])
        return
    parser = argparse.ArgumentParser(description="OpenReel JPを開きます。")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", type=Path, default=None)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("ポート番号は1024〜65535で指定してください。")
    try:
        run_desktop(args.data_dir or default_data_dir(), port=args.port, no_browser=args.no_browser)
    except ExistingVersionMismatchError as error:
        # A version switch is unrelated to storage permissions. Do not disguise
        # the running old server as the executable the user just opened, or
        # terminate its active jobs and in-memory credentials automatically.
        if os.name == "nt":
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, str(error), "OpenReel JP — 版の切り替え", 0x30)
        else:
            print(str(error), file=sys.stderr)
        raise SystemExit(1) from None
    except Exception as error:
        message = f"OpenReel JPを起動できませんでした。\n{error}\n保存先の空き容量と書き込み権限を確認してください。"
        if os.name == "nt":
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, message, "OpenReel JP", 0x10)
        else:
            print(message, file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
