"""Windows setup using only the Python standard library.

The batch launcher selects a runnable Python and owns the final pause. This
module never changes security settings, downloads FFmpeg, or touches job data.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence, TextIO

ROOT = Path(__file__).resolve().parents[1]
MINIMUM_PYTHON = (3, 11)
WINGET_COMMAND = "winget install --id Gyan.FFmpeg --exact"
REQUIRED_SOURCE_FILES = (
    "pyproject.toml",
    "src/openreel/studio/cli.py",
    "src/openreel/studio/app.py",
)
RUNTIME_PROBE = (
    "import json,struct,sys; "
    "print(json.dumps({'version':list(sys.version_info[:3]),"
    "'bits':struct.calcsize('P')*8,'prefix':sys.prefix,'base_prefix':sys.base_prefix}))"
)
APP_PROBE = """
import asyncio
import os
import tempfile
import google.genai, fastapi, uvicorn, pydantic, httpx, dotenv, multipart, yt_dlp
from openreel.studio.app import create_app
from openreel.studio.analysis import analyze_video
from openreel.studio.cli import main

os.environ.pop('GEMINI_API_KEY', None)
os.environ.pop('GOOGLE_API_KEY', None)

async def check_responses():
    with tempfile.TemporaryDirectory(prefix='openreel-setup-check-') as data_dir:
        app = create_app(data_dir=data_dir)
        try:
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url='http://127.0.0.1',
                    trust_env=False,
                ) as client:
                    for path in ('/', '/api/system'):
                        response = await client.get(path)
                        if response.status_code != 200:
                            raise RuntimeError(f'{path}: HTTP {response.status_code}')
                        print(f'GET {path}: HTTP 200', flush=True)
        finally:
            # Ensure cleanup even if an exception interrupts lifespan teardown.
            await app.state.manager.shutdown()

asyncio.run(check_responses())
print('Required imports and application HTTP responses: OK')
"""


class SetupError(RuntimeError):
    """An actionable setup error safe to pass through the log redactor."""


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    output: str = ""


@dataclass(frozen=True)
class RuntimeInfo:
    version: tuple[int, int, int]
    bits: int
    prefix: str
    base_prefix: str


Runner = Callable[[Sequence[str], Path, float], CommandResult]


def redact(value: str) -> str:
    """Remove common credentials without reading or enumerating the environment."""
    value = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", str(value))
    # The userinfo part of pip index/proxy URLs must never enter setup.log.
    value = re.sub(r"(?i)\b(https?://)[^\s/@]+(?::[^\s/@]*)?@", r"\1[REDACTED]@", value)
    value = re.sub(
        r"(?i)([?&](?:api[_-]?key|key|token|access_token|password|signature|x-amz-signature)=)[^&#\s]+",
        r"\1[REDACTED]",
        value,
    )
    value = re.sub(
        r"(?i)\b((?:[a-z0-9_]*(?:api_key|access_token|password|secret)|api[-_]?key|token)"
        r"\s*[:=]\s*)(?:\"[^\"]*\"|'[^']*'|[^\s,;&#]+)",
        r"\1[REDACTED]",
        value,
    )
    value = re.sub(r"\bAIza[0-9A-Za-z_-]{20,}\b", "[REDACTED]", value)
    value = re.sub(r"\b(?:sk-(?:proj-)?[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,})\b", "[REDACTED]", value)
    value = re.sub(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b", "[REDACTED]", value)
    value = re.sub(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b", "[REDACTED]", value)
    return value


class SetupLog:
    """UTF-8 diagnostic log; no environment/configuration dump is collected."""

    def __init__(self, path: Path, console: TextIO | None = None):
        self.path = path
        self.console = console or sys.stdout
        try:
            self.file = path.open("a", encoding="utf-8", newline="\n")
        except OSError as error:
            raise SetupError(
                "setup.logを保存できません。ZIPをすべて展開し、書き込みできるフォルダで実行してください。"
            ) from error

    def write(self, message: str, *, display: bool = True) -> None:
        safe = redact(message).rstrip("\r\n")
        self.file.write(safe + "\n")
        self.file.flush()
        if display:
            try:
                print(safe, file=self.console, flush=True)
            except UnicodeEncodeError:
                encoding = getattr(self.console, "encoding", None) or "ascii"
                print(safe.encode(encoding, errors="replace").decode(encoding), file=self.console, flush=True)

    def close(self) -> None:
        self.file.close()


def validate_source(root: Path) -> None:
    missing = [name for name in REQUIRED_SOURCE_FILES if not (root / name).is_file()]
    if missing:
        raise SetupError(
            "セットアップに必要なファイルが揃っていません。ZIPの中から直接開かず、"
            "『すべて展開』でフォルダ全体を展開してからsetup-windows.cmdを開いてください。\n"
            "不足: " + ", ".join(missing)
        )


def venv_python(venv: Path, platform_name: str | None = None) -> Path:
    return venv / ("Scripts/python.exe" if (platform_name or os.name) == "nt" else "bin/python")


def run_command(command: Sequence[str], cwd: Path, timeout: float) -> CommandResult:
    """Use argument arrays; package output is redacted before it is displayed."""
    setup_environment = os.environ.copy()
    setup_environment["PYTHONUTF8"] = "1"
    setup_environment["PYTHONIOENCODING"] = "utf-8"
    setup_environment["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    try:
        result = subprocess.run(
            list(command),
            cwd=cwd,
            env=setup_environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        return CommandResult(result.returncode, redact(result.stdout or ""))
    except subprocess.TimeoutExpired as error:
        output = error.stdout or ""
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        return CommandResult(124, redact(output) + "\n処理が時間内に終わりませんでした。")
    except OSError as error:
        return CommandResult(127, redact(f"コマンドを実行できませんでした: {error}"))


def parse_runtime(output: str) -> RuntimeInfo | None:
    """Accept only an actual Python response, not a Store alias or launcher banner."""
    try:
        payload = json.loads(output.strip())
        version = payload["version"]
        bits = payload["bits"]
        prefix, base_prefix = payload["prefix"], payload["base_prefix"]
        if (
            not isinstance(version, list)
            or len(version) != 3
            or not all(type(part) is int and part >= 0 for part in version)
            or bits not in (32, 64)
            or not isinstance(prefix, str)
            or not isinstance(base_prefix, str)
            or not prefix
            or not base_prefix
        ):
            return None
        return RuntimeInfo(tuple(version), bits, prefix, base_prefix)
    except (ValueError, KeyError, TypeError):
        return None


def reusable_venv(info: RuntimeInfo | None, directory: Path) -> bool:
    if info is None or info.version[:2] < MINIMUM_PYTHON or info.prefix == info.base_prefix:
        return False
    try:
        return Path(info.prefix).resolve() == directory.resolve()
    except (OSError, RuntimeError):
        return False


def backup_venv(directory: Path, timestamp: datetime | None = None) -> Path:
    """Rename an unusable venv, preserving all previous files and job directories."""
    stamp = (timestamp or datetime.now()).strftime("%Y%m%d-%H%M%S")
    candidate = directory.with_name(directory.name + ".backup-" + stamp)
    index = 1
    while candidate.exists() or candidate.is_symlink():
        candidate = directory.with_name(directory.name + ".backup-" + stamp + f"-{index}")
        index += 1
    try:
        directory.rename(candidate)
    except OSError as error:
        raise SetupError(
            "既存の仮想環境を退避できません。OpenReel JPの起動ウィンドウを閉じてから再実行してください。"
            "ファイルは削除していません。"
        ) from error
    return candidate


class WindowsSetup:
    def __init__(
        self,
        root: Path,
        log: SetupLog,
        runner: Runner = run_command,
        interpreter: str | None = None,
        platform_name: str | None = None,
        finder: Callable[[str], str | None] = shutil.which,
    ):
        self.root = root
        self.log = log
        self.runner = runner
        self.interpreter = interpreter or sys.executable
        self.platform_name = platform_name or os.name
        self.finder = finder
        self.venv = root / ".venv"
        self.python = venv_python(self.venv, self.platform_name)

    def command(
        self, arguments: Sequence[str], label: str, *, timeout: float = 300, output: bool = True
    ) -> CommandResult:
        self.log.write("実行: " + label)
        result = self.runner(arguments, self.root, timeout)
        if output and result.output.strip():
            self.log.write(result.output)
        self.log.write(f"終了コード: {result.returncode} ({label})")
        return result

    def inspect_venv(self) -> RuntimeInfo | None:
        if not self.python.is_file():
            return None
        result = self.command([str(self.python), "-I", "-c", RUNTIME_PROBE], "仮想環境のPython確認", output=False)
        info = parse_runtime(result.output) if result.returncode == 0 else None
        if info:
            self.log.write("仮想環境のPython: " + ".".join(map(str, info.version)) + f" ({info.bits}bit)")
        return info

    def prepare_venv(self) -> None:
        self.log.write("\n[1/5] 仮想環境を確認しています")
        if self.venv.exists() or self.venv.is_symlink():
            if reusable_venv(self.inspect_venv(), self.venv):
                self.log.write("正常な仮想環境を再利用します。")
                return
            backup = backup_venv(self.venv)
            self.log.write("使用できない仮想環境を削除せず退避しました: " + backup.name)
        result = self.command([self.interpreter, "-m", "venv", str(self.venv)], "仮想環境の作成")
        if result.returncode != 0 or not reusable_venv(self.inspect_venv(), self.venv):
            raise SetupError(
                "仮想環境を作成できませんでした。上のPythonエラーとフォルダの書き込み権限を確認してください。"
            )

    def ensure_pip(self) -> None:
        self.log.write("\n[2/5] pipを確認しています")
        result = self.command([str(self.python), "-m", "pip", "--version"], "pipの確認")
        if result.returncode != 0:
            result = self.command([str(self.python), "-m", "ensurepip", "--upgrade"], "pipの準備")
            if result.returncode != 0:
                raise SetupError("pipを用意できませんでした。標準のPythonを使って再実行してください。")
            result = self.command([str(self.python), "-m", "pip", "--version"], "pipの再確認")
            if result.returncode != 0:
                raise SetupError("pipを実行できませんでした。setup.logの『pipの準備』を確認してください。")
        # A pip self-upgrade is deliberately not required for installation.

    def install(self) -> None:
        self.log.write("\n[3/5] 必要なパッケージを導入しています（数分かかる場合があります）")
        result = self.command(
            [str(self.python), "-m", "pip", "--disable-pip-version-check", "install", "-e", str(self.root)],
            "OpenReel JPと依存パッケージの導入",
            timeout=1800,
        )
        if result.returncode != 0:
            raise SetupError(
                "パッケージの導入に失敗しました。setup.logの『OpenReel JPと依存パッケージの導入』"
                "に具体的なエラーを保存しました。"
            )

    def verify_packages(self) -> None:
        self.log.write("\n[4/5] パッケージとアプリの画面応答を確認しています")
        checked = self.command([str(self.python), "-m", "pip", "check"], "依存関係の確認")
        if checked.returncode != 0:
            raise SetupError("パッケージの依存関係が揃っていません。setup.logの『依存関係の確認』を確認してください。")
        application = self.command([str(self.python), "-c", APP_PROBE], "必要なモジュールと画面応答の確認")
        if application.returncode != 0:
            raise SetupError(
                "アプリの読み込みまたは画面応答を確認できませんでした。"
                "setup.logの『必要なモジュールと画面応答の確認』を確認してください。"
            )

    def verify_media_tools(self) -> None:
        self.log.write("\n[5/5] FFmpegとffprobeを確認しています")
        unavailable = []
        for name in ("ffmpeg", "ffprobe"):
            executable = self.finder(name)
            if not executable:
                self.log.write(name + " がPATHに見つかりません。")
                unavailable.append(name)
                continue
            result = self.command([executable, "-version"], name + "の動作確認", timeout=30, output=False)
            if result.returncode != 0:
                self.log.write(result.output)
                unavailable.append(name)
            elif result.output:
                self.log.write(result.output.splitlines()[0])
        if unavailable:
            raise SetupError(
                ", ".join(unavailable) + " を実行できません。Windowsのターミナルで次を実行してください:\n"
                + WINGET_COMMAND
                + "\n導入後は起動中のウィンドウを閉じ、setup-windows.cmdを開き直してください。"
                "すでに導入済みの場合もPATHの反映のため開き直してください。"
                "wingetが使えない場合は https://www.gyan.dev/ffmpeg/builds/ から一式を用意し、"
                "ffmpeg.exeとffprobe.exeのあるbinフォルダをPATHに追加してください。"
            )

    def execute(self) -> None:
        self.prepare_venv()
        self.ensure_pip()
        self.install()
        self.verify_packages()
        self.verify_media_tools()


def setup(
    root: Path = ROOT,
    *,
    runner: Runner = run_command,
    console: TextIO | None = None,
    interpreter: str | None = None,
    platform_name: str | None = None,
    finder: Callable[[str], str | None] = shutil.which,
    version: tuple[int, ...] | None = None,
    bits: int | None = None,
) -> int:
    """Run the setup; injectable process/filesystem decisions keep tests offline."""
    console = console or sys.stdout
    root = Path(root).resolve()
    selected_version = tuple(version or sys.version_info[:3])
    log = None
    try:
        log = SetupLog(root / "setup.log", console)
        log.write("OpenReel JP 初回セットアップ " + datetime.now().isoformat(timespec="seconds"))
        selected_bits = bits or struct.calcsize("P") * 8
        log.write("選択したPython: " + ".".join(map(str, selected_version)) + f" ({selected_bits}bit)")
        if selected_version[:2] < MINIMUM_PYTHON:
            raise SetupError("Python 3.11以上が必要です。対応するPythonでsetup-windows.cmdを実行してください。")
        validate_source(root)
        if selected_bits == 32:
            log.write("32bit版のPythonです。依存パッケージを導入できない場合は64bit版のPythonを推奨します。")
        WindowsSetup(root, log, runner, interpreter, platform_name, finder).execute()
        log.write("\nセットアップが完了しました。画面とAPIの応答を確認しました。start-windows.cmdを開いてください。")
        return 0
    except SetupError as error:
        message = "\nセットアップは未完了です。\n" + str(error)
        if log:
            log.write(message)
            log.write("確認用ログ: " + str(log.path))
        else:
            print(redact(message), file=console, flush=True)
        return 1
    except KeyboardInterrupt:
        if log:
            log.write("\nセットアップを中断しました。作業データは変更していません。")
        return 130
    except Exception as error:
        message = f"セットアップを完了できませんでした ({type(error).__name__}): {error}"
        if log:
            log.write(message)
            log.write("確認用ログ: " + str(log.path))
        else:
            print(redact(message), file=console, flush=True)
        return 1
    finally:
        if log:
            log.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OpenReel JPのWindowsセットアップ")
    parser.add_argument("--non-interactive", action="store_true", help="バッチ/CI用。この処理は入力待ちを行いません。")
    parser.parse_args(argv)
    return setup()


if __name__ == "__main__":
    raise SystemExit(main())
