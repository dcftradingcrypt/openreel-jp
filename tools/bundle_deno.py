"""Bundle the pinned official Deno Windows x64 release for yt-dlp's JS runtime.

Run only while building a release. Nothing is installed in the user's PATH.
The archive digest was checked against both the official release API's digest
and its .zip.sha256sum asset. Updating Deno requires reviewing these pins.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import tempfile
import zipfile
from pathlib import Path

import httpx

DENO_VERSION = "2.9.8"
SOURCE_URL = f"https://github.com/denoland/deno/releases/tag/v{DENO_VERSION}"
ARCHIVE_URL = (
    f"https://github.com/denoland/deno/releases/download/v{DENO_VERSION}/deno-x86_64-pc-windows-msvc.zip"
)
ARCHIVE_SHA256 = "cba84b26e0df5ae7f74fc66b86a95b866872a86292ebd84fa1e959927edd93bf"
LICENSE_URL = f"https://raw.githubusercontent.com/denoland/deno/v{DENO_VERSION}/LICENSE.md"
LICENSE_SHA256 = "f62497fffecc0852960c8d3e6934b9db86d16396e9b604072e923892cae3a588"
MAX_ARCHIVE_SIZE = 128 * 1024**2
MAX_BINARY_SIZE = 512 * 1024**2


def download_verified(
    client: httpx.Client, url: str, destination: Path, expected_sha256: str, maximum: int
) -> None:
    """Reject insecure redirects, oversized files and changed release assets."""
    if httpx.URL(url).scheme != "https":
        raise ValueError("Deno の取得には HTTPS が必要です。")
    with client.stream("GET", url) as response:
        response.raise_for_status()
        if any(item.url.scheme != "https" for item in [*response.history, response]):
            raise ValueError("Deno の取得先が HTTPS ではありません。")
        digest = hashlib.sha256()
        total = 0
        with destination.open("wb") as output:
            for block in response.iter_bytes(1024 * 1024):
                total += len(block)
                if total > maximum:
                    raise ValueError("Deno の配布ファイルが上限サイズを超えています。")
                digest.update(block)
                output.write(block)
    if digest.hexdigest() != expected_sha256:
        raise ValueError("Deno の SHA256 が固定した公式配布ファイルと一致しません。")


def extract_binary(archive: Path, destination: Path) -> None:
    """The official ZIP contains one deno.exe; never use extractall on an archive."""
    with zipfile.ZipFile(archive) as source:
        members = source.infolist()
        if len(members) != 1 or members[0].filename != "deno.exe":
            raise ValueError("Deno の ZIP の構成が公式配布の想定と異なります。")
        member = members[0]
        mode = member.external_attr >> 16
        if member.is_dir() or stat.S_ISLNK(mode) or not 1024 <= member.file_size <= MAX_BINARY_SIZE:
            raise ValueError("Deno の実行ファイルが不正です。")
        with source.open(member) as input_file, destination.open("xb") as output:
            shutil.copyfileobj(input_file, output, length=1024 * 1024)


def verify_deno(executable: Path) -> str:
    environment = os.environ.copy()
    environment.update(DENO_NO_UPDATE_CHECK="1", NO_COLOR="1")
    completed = subprocess.run(
        [str(executable), "--version"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        env=environment,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    first_line = completed.stdout.splitlines()[0] if completed.stdout else ""
    if first_line.split()[:2] != ["deno", DENO_VERSION]:
        raise ValueError("Deno の起動結果が固定したバージョンと一致しません。")
    return completed.stdout.strip()


def bundle_deno(destination: Path) -> dict:
    """Verify completely in a temporary directory before publishing bundle files."""
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f"Deno の同梱先が既に存在します: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".deno-build-", dir=destination.parent) as work:
        staging = Path(work)
        prepared = staging / "prepared"
        prepared.mkdir()
        archive = staging / "deno.zip"
        with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(60, connect=15)) as client:
            download_verified(client, ARCHIVE_URL, archive, ARCHIVE_SHA256, MAX_ARCHIVE_SIZE)
            download_verified(client, LICENSE_URL, prepared / "LICENSE.md", LICENSE_SHA256, 1024 * 1024)
        executable = prepared / "deno.exe"
        extract_binary(archive, executable)
        version_output = verify_deno(executable)
        with executable.open("rb") as binary:
            binary_sha256 = hashlib.file_digest(binary, "sha256").hexdigest()
        manifest = {
            "name": "Deno",
            "version": DENO_VERSION,
            "license": "MIT",
            "source_url": SOURCE_URL,
            "archive_url": ARCHIVE_URL,
            "archive_sha256": ARCHIVE_SHA256,
            "executable_sha256": binary_sha256,
            "license_url": LICENSE_URL,
            "license_sha256": LICENSE_SHA256,
            "version_output": version_output,
        }
        (prepared / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        prepared.rename(destination)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if os.name != "nt":
        raise SystemExit("Deno の実行確認のため Windows x64 でビルドしてください。")
    manifest = bundle_deno(args.destination)
    print(f"Deno {manifest['version']} verified and bundled: {args.destination}")


if __name__ == "__main__":
    main()
