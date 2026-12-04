"""Portable-runtime and installer failure recovery without network or installers.

The fake ZIP contains inert bytes; no downloaded executable is ever run here.
Windows release CI separately exercises the real frozen executable and FFmpeg.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import stat
import sys
import threading
import types
import zipfile
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

from openreel.studio import desktop, media_setup, runtime
from tools import bundle_deno


def make_zip(*, extra: list[tuple[str | zipfile.ZipInfo, bytes]] | None = None) -> bytes:
    memory = io.BytesIO()
    with zipfile.ZipFile(memory, "w") as archive:
        for name in ("ffmpeg.exe", "ffprobe.exe"):
            archive.writestr("ffmpeg-test/bin/" + name, b"INERT-TEST-DATA" + b"0" * 1500)
        archive.writestr("ffmpeg-test/LICENSE", b"test license notice")
        archive.writestr("ffmpeg-test/README.txt", b"test readme notice")
        archive.writestr("ffmpeg-test/bin/unrequested.exe", b"must never be extracted")
        for name, content in extra or []:
            archive.writestr(name, content)
    return memory.getvalue()


def test_extracts_only_required_binaries_and_notices(tmp_path):
    archive = tmp_path / "source.zip"
    archive.write_bytes(make_zip())
    destination = tmp_path / "prepared"
    media_setup.extract_tools(archive, destination)
    assert {p.name for p in (destination / "bin").iterdir()} == {"ffmpeg.exe", "ffprobe.exe"}
    assert len(list(destination.glob("notice-*"))) == 2
    assert not list(destination.rglob("unrequested.exe"))


@pytest.mark.parametrize(
    "name",
    [
        "../outside.txt",
        "/absolute.txt",
        "C:/Windows/evil.txt",
        "folder/../../outside.txt",
        "folder\\..\\outside.txt",
        "folder/drive:stream",
        "//server/share/file.txt",
    ],
)
def test_zip_traversal_and_windows_paths_are_rejected(tmp_path, name):
    archive = tmp_path / "unsafe.zip"
    archive.write_bytes(make_zip(extra=[(name, b"unsafe")]))
    with pytest.raises(ValueError, match="安全"):
        media_setup.extract_tools(archive, tmp_path / "prepared")
    assert not (tmp_path / "outside.txt").exists()
    assert not (tmp_path / "prepared").exists()


def test_zip_symlink_and_duplicate_binaries_are_rejected(tmp_path):
    symlink = zipfile.ZipInfo("ffmpeg-test/link")
    symlink.create_system = 3
    symlink.external_attr = (stat.S_IFLNK | 0o777) << 16
    for index, entry in enumerate(
        [
            (symlink, b"../../elsewhere"),
            ("another-root/bin/ffmpeg.exe", b"0" * 1500),
        ]
    ):
        archive = tmp_path / f"unsafe-{index}.zip"
        archive.write_bytes(make_zip(extra=[entry]))
        with pytest.raises(ValueError):
            media_setup.extract_tools(archive, tmp_path / f"prepared-{index}")


def test_zip_expanded_size_limit_is_enforced_before_writes(tmp_path, monkeypatch):
    archive = tmp_path / "source.zip"
    archive.write_bytes(make_zip())
    monkeypatch.setattr(media_setup, "MAX_UNPACKED", 100)
    with pytest.raises(ValueError, match="大きさ"):
        media_setup.extract_tools(archive, tmp_path / "prepared")
    assert not (tmp_path / "prepared").exists()


class Distributor:
    def __init__(self):
        self.archive = make_zip()
        self.checksum = hashlib.sha256(self.archive).hexdigest()
        self.fault = None
        self.requests = []
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.block_download = False

    async def handle(self, request):
        self.requests.append(str(request.url))
        if str(request.url) == media_setup.DOWNLOAD_URL + ".sha256":
            if self.fault == "checksum_downgrade":
                return httpx.Response(302, headers={"location": "http://checksum.example.invalid/sha256"})
            content = "0" * 64 if self.fault == "checksum_mismatch" else self.checksum
            return httpx.Response(200, content=content.encode())
        if request.url.scheme == "http":
            return httpx.Response(200, content=self.checksum.encode())
        assert str(request.url) == media_setup.DOWNLOAD_URL
        if self.block_download:
            self.entered.set()
            await self.release.wait()
        if self.fault == "offline":
            raise httpx.ConnectError("synthetic offline state", request=request)
        if self.fault == "download_downgrade":
            return httpx.Response(302, headers={"location": "http://download.example.invalid/ffmpeg.zip"})
        return httpx.Response(200, content=self.archive)


@pytest.fixture
def installer(tmp_path, monkeypatch):
    distributor = Distributor()
    original_client = httpx.AsyncClient

    def client_factory(**kwargs):
        return original_client(transport=httpx.MockTransport(distributor.handle), **kwargs)

    monkeypatch.setattr(media_setup.httpx, "AsyncClient", client_factory)
    monkeypatch.setattr(media_setup, "media_available", lambda: False)
    monkeypatch.setattr(media_setup, "configure_media_path", lambda directory: None)
    verifier = AsyncMock()
    monkeypatch.setattr(media_setup, "verify_tools", verifier)
    # Module-local replacement, so pathlib and pytest keep the actual host OS.
    monkeypatch.setattr(media_setup, "os", types.SimpleNamespace(name="nt", replace=os.replace))
    setup = media_setup.MediaSetup(tmp_path)
    return setup, distributor, verifier


async def run_install(setup):
    setup.start()
    await setup.task
    return setup.status()


async def test_successful_install_is_verified_then_promoted(installer, tmp_path):
    setup, distributor, verifier = installer
    status = await run_install(setup)
    assert status["status"] == "ready" and status["progress"] == 1.0
    verifier.assert_awaited_once()
    destination = tmp_path / "tools/ffmpeg"
    assert (destination / "bin/ffmpeg.exe").is_file()
    assert (destination / "bin/ffprobe.exe").is_file()
    assert json.loads((destination / "download.json").read_text())["sha256"] == distributor.checksum
    assert not list((tmp_path / "tools").glob(".download-*"))


@pytest.mark.parametrize("fault", ["checksum_downgrade", "download_downgrade", "checksum_mismatch", "offline"])
async def test_failed_download_is_visible_retryable_and_leaves_no_partial_install(installer, tmp_path, fault):
    setup, distributor, verifier = installer
    distributor.fault = fault
    status = await run_install(setup)
    assert status["status"] == "failed" and status["error"]
    verifier.assert_not_awaited()
    assert not (tmp_path / "tools/ffmpeg").exists()
    assert not list((tmp_path / "tools").glob(".download-*"))
    distributor.fault = None
    retried = await run_install(setup)
    assert retried["status"] == "ready" and retried["error"] is None


async def test_unexpected_installer_failure_leaves_failed_state(installer, monkeypatch):
    setup, _, _ = installer

    def fail_extract(*args):
        raise RuntimeError("unexpected failure must not leak internal details")

    monkeypatch.setattr(media_setup, "extract_tools", fail_extract)
    status = await run_install(setup)
    assert setup.task.done()
    assert status["status"] == "failed" and status["error"]
    assert "unexpected failure" not in status["error"]


async def test_archive_size_limit_prevents_extraction(installer, monkeypatch):
    setup, _, verifier = installer
    monkeypatch.setattr(media_setup, "MAX_DOWNLOAD", 100)
    status = await run_install(setup)
    assert status["status"] == "failed" and "大きさ" in status["error"]
    verifier.assert_not_awaited()


@pytest.mark.parametrize("restore_fails", [False, True])
async def test_failed_promotion_never_deletes_previous_tools(installer, tmp_path, monkeypatch, restore_fails):
    setup, _, _ = installer
    previous = tmp_path / "tools/ffmpeg"
    previous.mkdir(parents=True)
    (previous / "old-tool-marker").write_text("preserve exactly")
    original_replace = os.replace

    def replacement(source, destination):
        name = Path(source).name
        if name == "prepared" or (restore_fails and name.startswith(".previous-")):
            raise OSError("synthetic Windows file lock")
        return original_replace(source, destination)

    monkeypatch.setattr(media_setup.os, "replace", replacement)
    status = await run_install(setup)
    assert status["status"] == "failed"
    markers = list((tmp_path / "tools").rglob("old-tool-marker"))
    assert len(markers) == 1 and markers[0].read_text() == "preserve exactly"
    if restore_fails:
        assert markers[0].parent.name.startswith(".previous-")
    else:
        assert markers[0].parent == previous


async def test_double_click_starts_only_one_download(installer):
    setup, distributor, _ = installer
    distributor.block_download = True
    setup.start()
    await asyncio.wait_for(distributor.entered.wait(), 2)
    first_task = setup.task
    status = setup.start()
    assert setup.task is first_task and status["status"] == "installing"
    distributor.release.set()
    await setup.task
    assert distributor.requests.count(media_setup.DOWNLOAD_URL) == 1


async def test_shutdown_during_extraction_waits_before_removing_staging(installer, tmp_path, monkeypatch):
    setup, _, verifier = installer
    real_extract = media_setup.extract_tools
    entered = threading.Event()
    release = threading.Event()

    def blocked_extract(archive, destination):
        entered.set()
        if not release.wait(3):
            raise RuntimeError("test synchronization timeout")
        real_extract(archive, destination)

    monkeypatch.setattr(media_setup, "extract_tools", blocked_extract)
    setup.start()
    assert await asyncio.to_thread(entered.wait, 2)
    closing = asyncio.create_task(setup.close())
    await asyncio.sleep(0.02)
    assert list((tmp_path / "tools").glob(".download-*"))
    release.set()
    await closing
    assert setup.status()["status"] == "missing"
    assert not list((tmp_path / "tools").glob(".download-*"))
    assert not (tmp_path / "tools/ffmpeg").exists()
    verifier.assert_not_awaited()


def test_portable_data_directory_is_writable_user_location(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENREEL_JP_DATA", raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "利用者のデータ"))
    assert runtime.default_data_dir() == (tmp_path / "利用者のデータ/OpenReelJP").resolve()
    monkeypatch.setenv("OPENREEL_JP_DATA", str(tmp_path / "明示した保存先"))
    assert runtime.default_data_dir() == (tmp_path / "明示した保存先").resolve()


def test_local_ffmpeg_path_is_scoped_to_process_and_not_duplicated(tmp_path, monkeypatch):
    binary = tmp_path / "tools/ffmpeg/bin"
    binary.mkdir(parents=True)
    monkeypatch.setenv("PATH", "original-test-path")
    runtime.configure_media_path(tmp_path)
    runtime.configure_media_path(tmp_path)
    assert os.environ["PATH"] == str(binary.resolve()) + os.pathsep + "original-test-path"


@pytest.mark.parametrize("meipass", [True, False])
def test_frozen_deno_path_handles_japanese_folders_and_is_not_duplicated(tmp_path, monkeypatch, meipass):
    bundle = tmp_path / "日本語を含むアプリ (test)" / "_internal"
    deno = bundle / "tools/deno"
    deno.mkdir(parents=True)
    data = tmp_path / "data"
    ffmpeg = data / "tools/ffmpeg/bin"
    ffmpeg.mkdir(parents=True)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(runtime, "__file__", str(bundle / "openreel/studio/runtime.py"))
    if meipass:
        monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)
    else:
        monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    monkeypatch.setenv("PATH", "existing-tools")
    runtime.configure_media_path(data)
    runtime.configure_media_path(data)
    assert os.environ["PATH"].split(os.pathsep) == [str(ffmpeg), str(deno), "existing-tools"]


def test_source_run_does_not_add_unbundled_deno_directory(tmp_path, monkeypatch):
    (tmp_path / "tools/deno").mkdir(parents=True)
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    monkeypatch.setenv("PATH", "source-environment")
    runtime.configure_media_path(tmp_path)
    assert os.environ["PATH"] == "source-environment"


@pytest.fixture
def deno_distribution(monkeypatch):
    memory = io.BytesIO()
    with zipfile.ZipFile(memory, "w") as archive:
        archive.writestr("deno.exe", b"INERT-DENO-TEST-DATA" + b"0" * 2048)
    assets = {
        bundle_deno.ARCHIVE_URL: memory.getvalue(),
        bundle_deno.LICENSE_URL: b"MIT test license notice",
    }
    notices = []
    for notice in bundle_deno.THIRD_PARTY_LICENSES:
        content = f"Test notice for {notice['name']}".encode()
        assets[notice["url"]] = content
        notices.append({**notice, "sha256": hashlib.sha256(content).hexdigest()})
    monkeypatch.setattr(bundle_deno, "ARCHIVE_SHA256", hashlib.sha256(assets[bundle_deno.ARCHIVE_URL]).hexdigest())
    monkeypatch.setattr(bundle_deno, "LICENSE_SHA256", hashlib.sha256(assets[bundle_deno.LICENSE_URL]).hexdigest())
    monkeypatch.setattr(bundle_deno, "THIRD_PARTY_LICENSES", tuple(notices))
    original_client = httpx.Client

    def handle(request):
        content = assets.get(str(request.url))
        return httpx.Response(200, content=content) if content is not None else httpx.Response(404)

    def client_factory(**kwargs):
        return original_client(transport=httpx.MockTransport(handle), **kwargs)

    monkeypatch.setattr(bundle_deno.httpx, "Client", client_factory)
    verified = []

    def verify(executable):
        assert executable.read_bytes().startswith(b"INERT-DENO-TEST-DATA")
        verified.append(executable)
        return f"deno {bundle_deno.DENO_VERSION} (test)"

    monkeypatch.setattr(bundle_deno, "verify_deno", verify)
    return assets, verified


def test_deno_bundle_promotes_only_after_verification_and_keeps_license(deno_distribution, tmp_path):
    assets, verified = deno_distribution
    destination = tmp_path / "_internal/tools/deno"
    manifest = bundle_deno.bundle_deno(destination)
    assert len(verified) == 1
    assert {path.name for path in destination.iterdir()} == {
        "deno.exe", "LICENSE.md", "MANIFEST.json", "V8-LICENSE.txt", "RUSTY-V8-LICENSE.txt"
    }
    assert (destination / "LICENSE.md").read_bytes() == assets[bundle_deno.LICENSE_URL]
    assert json.loads((destination / "MANIFEST.json").read_text()) == manifest
    assert manifest["third_party_licenses"] == list(bundle_deno.THIRD_PARTY_LICENSES)
    for notice in manifest["third_party_licenses"]:
        assert (destination / notice["file"]).read_bytes() == assets[notice["url"]]
    assert manifest["executable_sha256"] == hashlib.sha256((destination / "deno.exe").read_bytes()).hexdigest()
    assert manifest["version"] == bundle_deno.DENO_VERSION
    assert not list(destination.parent.glob(".deno-build-*"))


@pytest.mark.parametrize("asset", ["archive", "license", "v8_license", "rusty_v8_license"])
def test_changed_deno_assets_are_never_executed_or_promoted(deno_distribution, tmp_path, asset):
    assets, verified = deno_distribution
    url = {
        "archive": bundle_deno.ARCHIVE_URL,
        "license": bundle_deno.LICENSE_URL,
        "v8_license": bundle_deno.THIRD_PARTY_LICENSES[0]["url"],
        "rusty_v8_license": bundle_deno.THIRD_PARTY_LICENSES[1]["url"],
    }[asset]
    assets[url] = b"changed upstream content"
    destination = tmp_path / "deno"
    with pytest.raises(ValueError, match="SHA256"):
        bundle_deno.bundle_deno(destination)
    assert not verified and not destination.exists()
    assert not list(tmp_path.glob(".deno-build-*"))


@pytest.mark.parametrize("notice_index", [0, 1])
def test_missing_deno_notice_blocks_release_bundle(deno_distribution, tmp_path, notice_index):
    assets, verified = deno_distribution
    del assets[bundle_deno.THIRD_PARTY_LICENSES[notice_index]["url"]]
    destination = tmp_path / "deno"
    with pytest.raises(httpx.HTTPStatusError):
        bundle_deno.bundle_deno(destination)
    assert not verified and not destination.exists()
    assert not list(tmp_path.glob(".deno-build-*"))


def test_deno_execution_failure_does_not_leave_partial_bundle(deno_distribution, tmp_path, monkeypatch):
    def fail_verification(executable):
        raise OSError("synthetic unsupported Windows binary")

    monkeypatch.setattr(bundle_deno, "verify_deno", fail_verification)
    destination = tmp_path / "deno"
    with pytest.raises(OSError):
        bundle_deno.bundle_deno(destination)
    assert not destination.exists() and not list(tmp_path.glob(".deno-build-*"))


@pytest.mark.parametrize("failure", ["https_downgrade", "size"])
def test_deno_download_rejects_insecure_redirects_and_oversized_content(tmp_path, failure):
    def handle(request):
        if failure == "https_downgrade" and request.url.scheme == "https":
            return httpx.Response(302, headers={"location": "http://example.invalid/download"})
        return httpx.Response(200, content=b"large content")

    with httpx.Client(transport=httpx.MockTransport(handle), follow_redirects=True) as client:
        with pytest.raises(ValueError, match="HTTPS|上限"):
            bundle_deno.download_verified(
                client, "https://example.invalid/download", tmp_path / "download", "0" * 64, 2
            )


@pytest.mark.parametrize("name", ["../deno.exe", "nested/deno.exe", "C:/deno.exe", "deno.exe:stream"])
def test_deno_zip_paths_cannot_write_outside_bundle(tmp_path, name):
    archive = tmp_path / "deno.zip"
    with zipfile.ZipFile(archive, "w") as source:
        source.writestr(name, b"0" * 2048)
    destination = tmp_path / "extracted.exe"
    with pytest.raises(ValueError, match="ZIP"):
        bundle_deno.extract_binary(archive, destination)
    assert not destination.exists()


def test_deno_version_check_rejects_wrong_executable_version(tmp_path, monkeypatch):
    executable = tmp_path / "日本語 (test)" / "deno.exe"

    def run(command, **kwargs):
        assert command == [str(executable), "--version"]
        assert kwargs["timeout"] == 30 and kwargs["check"]
        assert kwargs["env"]["DENO_NO_UPDATE_CHECK"] == "1"
        return types.SimpleNamespace(stdout="deno 0.0.0 (wrong version)\n")

    monkeypatch.setattr(bundle_deno.subprocess, "run", run)
    with pytest.raises(ValueError, match="バージョン"):
        bundle_deno.verify_deno(executable)


def test_frozen_download_worker_uses_the_same_executable_as_a_list(monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", r"C:\利用者\OpenReel JP\OpenReel JP.exe")
    assert runtime.download_command() == [sys.executable, "--download-worker"]
    monkeypatch.delattr(sys, "frozen", raising=False)
    assert runtime.download_command() == [sys.executable, "-m", "yt_dlp"]


def test_instance_lock_prevents_duplicate_server_and_is_released(tmp_path):
    first = desktop.InstanceLock(tmp_path)
    second = desktop.InstanceLock(tmp_path)
    try:
        assert first.acquire()
        assert not second.acquire()
        first.close()
        first = None
        assert second.acquire()
    finally:
        if first:
            first.close()
        second.close()


def test_busy_port_uses_another_local_port_without_touching_other_app():
    first = desktop.bind_listener(0)
    second = None
    try:
        port = first.getsockname()[1]
        second = desktop.bind_listener(port)
        assert first.getsockname() == ("127.0.0.1", port)
        assert second.getsockname()[0] == "127.0.0.1"
        assert second.getsockname()[1] != port
    finally:
        first.close()
        if second:
            second.close()


@pytest.mark.parametrize("wrong", [None, "name", "data", "port", "json"])
def test_existing_instance_requires_expected_app_and_data_folder(tmp_path, monkeypatch, wrong):
    metadata = {"port": 8765}
    response = {"name": "OpenReel JP", "data_dir": str(tmp_path)}
    if wrong == "name":
        response["name"] = "another app"
    elif wrong == "data":
        response["data_dir"] = str(tmp_path / "another installation")
    elif wrong == "port":
        metadata["port"] = "8765/evil"
    (tmp_path / "instance.json").write_text("invalid json" if wrong == "json" else json.dumps(metadata))

    def make_opener(handler):
        assert handler.proxies == {}

        class Opener:
            def open(self, url, timeout):
                assert url == "http://127.0.0.1:8765/api/system" and timeout <= 1
                return io.BytesIO(json.dumps(response).encode())

        return Opener()

    monkeypatch.setattr(desktop.urllib.request, "build_opener", make_opener)
    assert desktop.existing_url(tmp_path) == ("http://127.0.0.1:8765" if wrong is None else None)


def test_download_worker_does_not_launch_the_browser_or_server(monkeypatch):
    called = []
    monkeypatch.setattr(sys, "argv", ["OpenReel JP.exe", "--download-worker", "--version"])
    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(main=lambda args: called.append(args)))
    monkeypatch.setattr(desktop, "run_desktop", lambda *a, **k: pytest.fail("worker started UI"))
    monkeypatch.setattr(desktop.webbrowser, "open", lambda *a, **k: pytest.fail("worker opened browser"))
    desktop.main()
    assert called == [["--version"]]
