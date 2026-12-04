"""Build a Windows x64 folder distribution; run on a Windows x64 host."""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from bundle_deno import bundle_deno

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    if os.name != "nt":
        raise SystemExit("Windows x64で実行してください。")
    # The default yt-dlp extra supplies the matching local challenge scripts.
    # Fail before building if the package was installed without that extra.
    importlib.import_module("yt_dlp_ejs")
    solver = importlib.import_module("yt_dlp_ejs.yt.solver")
    if not solver.core() or not solver.lib():
        raise RuntimeError("yt-dlp-ejs の JavaScript ファイルが見つかりません。")
    command = [
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onedir", "--windowed",
        "--name", "OpenReelJP", "--paths", str(ROOT / "src"),
        "--add-data", str(ROOT / "src/openreel/studio/frontend") + ":openreel/studio/frontend",
        "--collect-submodules", "openreel.studio",
        "--collect-all", "google.genai",
        "--collect-all", "keyring",
        "--collect-all", "yt_dlp",
        "--collect-all", "yt_dlp_ejs",
        "--collect-submodules", "jwt",
        "--recursive-copy-metadata", "fastapi",
        "--recursive-copy-metadata", "google-genai",
        "--recursive-copy-metadata", "keyring",
        "--recursive-copy-metadata", "yt-dlp",
        "--recursive-copy-metadata", "yt-dlp-ejs",
        "--recursive-copy-metadata", "openreel-jp",
        "--distpath", str(ROOT / "dist"),
        "--workpath", str(ROOT / "build/portable"),
        "--specpath", str(ROOT / "build"),
        str(ROOT / "tools/portable_entry.py"),
    ]
    subprocess.run(command, cwd=ROOT, check=True)
    directory = ROOT / "dist/OpenReelJP"
    deno_directory = directory / "_internal/tools/deno"
    deno_manifest = bundle_deno(deno_directory)
    for filename in ("LICENSE", "UPSTREAM.md", "GETTING_STARTED_JA.md"):
        shutil.copy2(ROOT / filename, directory / filename)
    packages = sorted(
        ({"name": dist.metadata["Name"], "version": dist.version} for dist in importlib.metadata.distributions()),
        key=lambda item: item["name"].lower(),
    )
    (directory / "BUILD_PACKAGES.json").write_text(json.dumps(packages, indent=2), encoding="utf-8")
    (directory / "はじめに.txt").write_text(
        "OpenReel JP\n\n"
        "ZIPを『すべて展開』し、OpenReelJP.exeを開いてください。\n"
        "Pythonの導入は不要です。初回は画面の『動画処理の準備』を押してください。\n"
        "ChatGPTでログイン／Geminiで接続／AIなしで区間を指定、から選べます。\n"
        "終了するときは画面の『アプリを終了』を押します。\n\n"
        "作業は %LOCALAPPDATA%\\OpenReelJP に保存されます。\n"
        "このアプリのフォルダを更新しても、作業と接続設定は同じPCに残ります。\n"
        "詳しい説明: GETTING_STARTED_JA.md\n"
        "ソースコード: https://github.com/dcftradingcrypt/openreel-jp\n"
        "ライセンス: GPL-3.0-or-later（LICENSE参照）\n"
        "依存パッケージのライセンスは _internal 内の各 dist-info に含まれます。\n"
        "YouTube 取得用の Deno を同梱しています。ライセンスは _internal/tools/deno にあります。\n"
        "FFmpegは同梱せず、画面で準備を選んだとき配布元から取得します。\n",
        encoding="utf-8-sig",
    )
    notices = directory / "THIRD_PARTY_LICENSES"
    notices.mkdir(exist_ok=True)
    python_license = next(
        (path for path in (Path(sys.base_prefix) / "LICENSE.txt", Path(sys.base_prefix) / "LICENSE") if path.is_file()),
        None,
    )
    if python_license is None:
        raise RuntimeError("同梱するPythonのライセンス文書が見つかりません。")
    python_notices = notices / "Python"
    python_notices.mkdir(exist_ok=True)
    shutil.copy2(python_license, python_notices / "LICENSE.txt")
    deno_notices = notices / "deno"
    deno_notices.mkdir(exist_ok=True)
    for filename in ("LICENSE.md", "MANIFEST.json", *(item["file"] for item in deno_manifest["third_party_licenses"])):
        shutil.copy2(deno_directory / filename, deno_notices / filename)
    for dist in importlib.metadata.distributions():
        name = dist.metadata["Name"]
        for entry in dist.files or []:
            if any(part.lower() in {"licenses", "license", "copying"} for part in entry.parts) or (
                entry.name.lower().startswith(("license", "copying", "notice"))
            ):
                source = Path(dist.locate_file(entry))
                if source.is_file() and source.stat().st_size < 5 * 1024**2:
                    destination = notices / name / entry.name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, destination)
    version = importlib.metadata.version("openreel-jp")
    archive_base = ROOT / f"dist/OpenReelJP-{version}-Windows-x64"
    shutil.make_archive(str(archive_base), "zip", ROOT / "dist", "OpenReelJP")
    source_zip = ROOT / f"dist/OpenReelJP-{version}-source.zip"
    subprocess.run(["git", "archive", "--format=zip", f"--output={source_zip}", "HEAD"], cwd=ROOT, check=True)
    print(str(archive_base) + ".zip")


if __name__ == "__main__":
    main()
