"""Offline installer decisions, preservation and redacted failure diagnostics."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "openreel_windows_setup", Path(__file__).resolve().parents[1] / "tools" / "setup_windows.py"
)
assert _SPEC and _SPEC.loader
installer = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = installer
_SPEC.loader.exec_module(installer)


@pytest.fixture
def source_tree(tmp_path):
    root = tmp_path / "日本語 の フォルダ (setup)"
    for name in installer.REQUIRED_SOURCE_FILES:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture", encoding="utf-8")
    data = root / "openreel_jp_data" / "jobs" / "keep.json"
    data.parent.mkdir(parents=True)
    data.write_text('{"keep": true}', encoding="utf-8")
    return root


def runtime_json(root, version=(3, 12, 4), *, real_venv=True):
    return json.dumps(
        {
            "version": list(version),
            "bits": 64,
            "prefix": str(root / ".venv") if real_venv else "system-python",
            "base_prefix": "system-python",
        }
    )


class FakeRunner:
    def __init__(self, root, *, existing_version=(3, 12, 4), broken=False, pip_missing=False, fail=None):
        self.root = root
        self.version = existing_version
        self.broken = broken
        self.pip_missing = pip_missing
        self.fail = fail
        self.calls = []

    def __call__(self, command, cwd, timeout):
        assert cwd == self.root
        assert timeout > 0
        command = list(command)
        self.calls.append(command)
        result = installer.CommandResult
        if command[1:3] == ["-m", "venv"]:
            if self.fail == "venv":
                return result(1, "venv creation failed")
            path = installer.venv_python(self.root / ".venv", "nt")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"python-placeholder")
            self.version = (3, 12, 4)
            self.broken = False
            return result(0)
        if command[-1] == installer.RUNTIME_PROBE:
            if self.broken:
                return result(1, "broken interpreter")
            return result(0, runtime_json(self.root, self.version))
        if "ensurepip" in command:
            if self.fail == "ensurepip":
                return result(1, "cannot run ensurepip")
            self.pip_missing = False
            return result(0, "pip prepared")
        if command[-1] == "--version":
            return result(1, "No module named pip") if self.pip_missing else result(0, "pip 24.0 (python 3.12)")
        if "install" in command:
            if self.fail == "install":
                return result(1, "index https://alice:do-not-leak@packages.example/simple API_KEY=private-fixture")
            return result(0, "Installed openreel-jp")
        if command[-1] == "check":
            return result(1, "dependency conflict") if self.fail == "check" else result(0, "No broken requirements")
        if command[-1] == installer.APP_PROBE:
            if self.fail == "import":
                return result(1, "ImportError fixture")
            if self.fail == "http":
                return result(1, "RuntimeError: /api/system: HTTP 500")
            return result(0, "Required imports and application HTTP responses: OK")
        if command[-1] == "-version":
            name = Path(command[0]).stem
            return result(1, "not executable") if self.fail == name else result(0, name + " version fixture")
        raise AssertionError("Unexpected command: " + repr(command))


def execute(root, runner, **overrides):
    console = io.StringIO()
    options = {
        "runner": runner,
        "console": console,
        "interpreter": "selected-python",
        "platform_name": "nt",
        "finder": lambda name: "/fake-bin/" + name + ".exe",
        "version": (3, 12, 4),
        "bits": 64,
    }
    options.update(overrides)
    code = installer.setup(root, **options)
    return code, console.getvalue(), (root / "setup.log").read_text(encoding="utf-8")


def existing_venv(root):
    python = installer.venv_python(root / ".venv", "nt")
    python.parent.mkdir(parents=True)
    python.write_bytes(b"existing-python")
    marker = root / ".venv" / "keep-marker.txt"
    marker.write_text("preserve-me", encoding="utf-8")
    return marker


def test_first_setup_checks_every_stage_and_paths_with_spaces(source_tree):
    runner = FakeRunner(source_tree)
    code, console, log = execute(source_tree, runner)
    assert code == 0
    assert "セットアップが完了しました" in console
    assert all(f"[{stage}/5]" in log for stage in range(1, 6))
    install = next(command for command in runner.calls if "install" in command)
    assert install[-2:] == ["-e", str(source_tree)]
    assert not any(command[-3:] == ["install", "--upgrade", "pip"] for command in runner.calls)
    assert (source_tree / "openreel_jp_data" / "jobs" / "keep.json").read_text() == '{"keep": true}'


def test_valid_existing_venv_is_not_rebuilt(source_tree):
    marker = existing_venv(source_tree)
    runner = FakeRunner(source_tree)
    code, console, log = execute(source_tree, runner)
    assert code == 0
    assert "再利用" in log
    assert not any(command[1:3] == ["-m", "venv"] for command in runner.calls)
    assert marker.read_text() == "preserve-me"
    assert not list(source_tree.glob(".venv.backup-*"))


@pytest.mark.parametrize("old_version,broken", [((3, 10, 9), False), ((3, 12, 4), True)])
def test_old_or_broken_venv_is_backed_up_not_deleted(source_tree, old_version, broken):
    existing_venv(source_tree)
    runner = FakeRunner(source_tree, existing_version=old_version, broken=broken)
    code, console, log = execute(source_tree, runner)
    assert code == 0
    backups = list(source_tree.glob(".venv.backup-*"))
    assert len(backups) == 1
    assert (backups[0] / "keep-marker.txt").read_text() == "preserve-me"
    assert installer.venv_python(source_tree / ".venv", "nt").is_file()
    assert (source_tree / "openreel_jp_data" / "jobs" / "keep.json").is_file()


def test_backup_names_do_not_overwrite_previous_backup(tmp_path):
    directory = tmp_path / ".venv"
    directory.mkdir()
    stamp = datetime(2026, 12, 4, 12, 34, 56)
    prior = tmp_path / ".venv.backup-20261204-123456"
    prior.mkdir()
    (prior / "keep").write_text("previous")
    destination = installer.backup_venv(directory, stamp)
    assert destination.name == ".venv.backup-20261204-123456-1"
    assert (prior / "keep").read_text() == "previous"


def test_missing_pip_uses_ensurepip(source_tree):
    runner = FakeRunner(source_tree, pip_missing=True)
    code, console, log = execute(source_tree, runner)
    assert code == 0
    assert any("ensurepip" in command for command in runner.calls)
    assert not any("--upgrade" in command and "pip" in command for command in runner.calls)


@pytest.mark.parametrize("failure", ["venv", "ensurepip", "install", "check", "import", "http", "ffprobe"])
def test_failure_never_claims_setup_complete(source_tree, failure):
    runner = FakeRunner(source_tree, pip_missing=failure == "ensurepip", fail=failure)
    code, console, log = execute(source_tree, runner)
    assert code == 1
    assert "セットアップが完了しました" not in console
    assert "セットアップは未完了" in log
    assert "終了コード: 1" in log


def test_pip_failure_credentials_are_redacted_from_console_and_log(source_tree, monkeypatch):
    monkeypatch.setenv("UNRELATED_SETUP_SECRET", "environment-must-not-be-dumped")
    runner = FakeRunner(source_tree, fail="install")
    code, console, log = execute(source_tree, runner)
    assert code == 1
    for output in (console, log):
        assert "do-not-leak" not in output
        assert "private-fixture" not in output
        assert "environment-must-not-be-dumped" not in output
        assert "https://[REDACTED]@packages.example/simple" in output
        assert "API_KEY=[REDACTED]" in output


@pytest.mark.parametrize("missing", ["ffmpeg", "ffprobe"])
def test_both_ffmpeg_programs_are_required_and_winget_is_not_run(source_tree, missing):
    runner = FakeRunner(source_tree)
    code, console, log = execute(
        source_tree, runner, finder=lambda name: None if name == missing else "/fake-bin/" + name + ".exe"
    )
    assert code == 1
    assert installer.WINGET_COMMAND in console
    assert missing in log
    assert not any("winget" in command for command in runner.calls)


def test_missing_source_files_explain_extracting_whole_zip(tmp_path):
    console = io.StringIO()
    code = installer.setup(tmp_path, console=console, version=(3, 12, 4))
    assert code == 1
    assert "すべて展開" in console.getvalue()
    assert "pyproject.toml" in console.getvalue()
    assert "すべて展開" in (tmp_path / "setup.log").read_text(encoding="utf-8")
    assert not (tmp_path / ".venv").exists()


def test_unsupported_python_exits_before_running_commands(source_tree):
    runner = FakeRunner(source_tree)
    code, console, log = execute(source_tree, runner, version=(3, 10, 9))
    assert code == 1
    assert "Python 3.11以上" in log
    assert not runner.calls


def test_newer_python_and_32bit_are_not_arbitrarily_blocked(source_tree):
    runner = FakeRunner(source_tree)
    code, console, log = execute(source_tree, runner, version=(3, 15, 0), bits=32)
    assert code == 0
    assert "64bit版" in log


def test_bootstrap_log_is_preserved(source_tree):
    (source_tree / "setup.log").write_text("Launcher: Python selected\n", encoding="utf-8")
    code, console, log = execute(source_tree, FakeRunner(source_tree))
    assert code == 0
    assert log.startswith("Launcher: Python selected\n")
    assert "OpenReel JP 初回セットアップ" in log


def test_untrusted_probe_output_is_not_a_valid_venv(source_tree):
    assert installer.parse_runtime("Python was not found; open Microsoft Store") is None
    system = installer.parse_runtime(runtime_json(source_tree, real_venv=False))
    assert not installer.reusable_venv(system, source_tree / ".venv")
    wrong = installer.parse_runtime(runtime_json(source_tree / "another-checkout"))
    assert not installer.reusable_venv(wrong, source_tree / ".venv")


def test_common_token_and_query_credentials_are_redacted():
    google_key = "AIza" + "a" * 30
    text = f"https://host.example/path?api_key=secret-query&x=1 GEMINI_API_KEY='{google_key}'"
    safe = installer.redact(text)
    assert "secret-query" not in safe and google_key not in safe
    assert "&x=1" in safe


def test_real_subprocess_works_in_japanese_directory_without_shell(source_tree):
    result = installer.run_command([sys.executable, "-c", "print('日本語の確認')"], source_tree, 20)
    assert result.returncode == 0
    assert "日本語の確認" in result.output


def test_real_application_probe_checks_http_without_touching_user_data(tmp_path, monkeypatch):
    user_data = tmp_path / "利用者の作業データ"
    job = user_data / "jobs" / ("a" * 32) / "job.json"
    job.parent.mkdir(parents=True)
    original = json.dumps({"id": "a" * 32, "status": "analyzing"}).encode()
    job.write_bytes(original)
    monkeypatch.setenv("OPENREEL_JP_DATA", str(user_data))
    monkeypatch.setenv("GEMINI_API_KEY", "setup-probe-secret-must-not-be-printed")
    monkeypatch.setenv("GOOGLE_API_KEY", "setup-probe-secret-must-not-be-printed")
    for name in ("TMPDIR", "TEMP", "TMP"):
        monkeypatch.setenv(name, str(tmp_path))

    result = installer.run_command([sys.executable, "-c", installer.APP_PROBE], installer.ROOT, 60)

    assert job.read_bytes() == original
    assert not list(tmp_path.glob("openreel-setup-check-*"))
    assert "setup-probe-secret-must-not-be-printed" not in result.output
    assert result.returncode == 0, result.output
    assert "GET /: HTTP 200" in result.output
    assert "GET /api/system: HTTP 200" in result.output
    assert "Required imports and application HTTP responses: OK" in result.output


def test_non_interactive_option_does_not_pause(monkeypatch):
    monkeypatch.setattr(installer, "setup", lambda: 0)
    assert installer.main(["--non-interactive"]) == 0
