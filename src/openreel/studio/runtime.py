"""Paths and child commands shared by source and portable installations."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def default_data_dir() -> Path:
    configured = os.environ.get("OPENREEL_JP_DATA")
    if configured:
        return Path(configured).expanduser().resolve()
    if getattr(sys, "frozen", False):
        base = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
        return (base / "OpenReelJP").resolve()
    return Path("openreel_jp_data").resolve()


def configure_media_path(data_dir: Path) -> None:
    """Only this process and its children see the locally installed tools."""
    directories = [data_dir.resolve() / "tools" / "ffmpeg" / "bin"]
    if getattr(sys, "frozen", False):
        # PyInstaller's onedir bundle keeps this module and its tools in _internal.
        bundle = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2]))
        directories.append(bundle / "tools" / "deno")
    entries = os.environ.get("PATH", "").split(os.pathsep)
    additions = [str(path) for path in directories if path.is_dir() and str(path) not in entries]
    if additions:
        os.environ["PATH"] = os.pathsep.join(additions + entries)


def download_command() -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, "--download-worker"]
    return [sys.executable, "-m", "yt_dlp"]
