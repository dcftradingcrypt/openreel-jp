"""Timestamped image inputs for providers that cannot receive video or audio.

Sampling is performed by FFmpeg on the displayed (autorotated, square-pixel)
picture. Every output image is retained. Times refer to the zero-based analysis
clip, so the analysis layer remains responsible for its one absolute-time offset.
"""

from __future__ import annotations

import asyncio
import math
import struct
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .media import _SQUARE_PIXELS, MediaError, _ffmpeg, _inspect, _run_command

# Keep the whole picture. This is image resolution, not temporal subsampling.
IMAGE_MAX_EDGE = 768
FRAME_FORMAT_VERSION = "timestamped-jpeg-1"


class FrameError(RuntimeError):
    """An actionable failure before an incomplete image sequence can be used."""


@dataclass(frozen=True)
class FrameSample:
    index: int
    time: float
    path: Path


@dataclass(frozen=True)
class FrameSequence:
    duration: float
    requested_fps: float
    effective_fps: float
    width: int
    height: int
    source_has_audio: bool
    samples: tuple[FrameSample, ...]

    def metadata(self) -> dict:
        return {
            "input_type": "timestamped_images",
            "duration": self.duration,
            "requested_fps": self.requested_fps,
            "effective_fps": self.effective_fps,
            "frame_count": len(self.samples),
            "first_image_time": self.samples[0].time,
            "last_image_time": self.samples[-1].time,
            "width": self.width,
            "height": self.height,
            "audio_sent": False,
            "source_has_audio": self.source_has_audio,
        }


def expected_frame_count(duration: float, fps: float) -> int:
    if not math.isfinite(duration) or not math.isfinite(fps) or duration <= 0 or fps <= 0:
        raise FrameError("動画の長さと確認密度には、0より大きい有限の数が必要です。")
    # Frames are at 0, 1/fps, ... strictly before the excluded end time.
    return max(1, math.ceil(duration * fps - 1e-8))


def _check_cancelled(cancelled: Callable[[], bool]) -> None:
    if cancelled():
        raise asyncio.CancelledError("画像の準備を停止しました。")


def _jpeg_dimensions(path: Path) -> tuple[int, int]:
    """Read FFmpeg's JPEG header without adding a production imaging dependency."""
    with path.open("rb") as stream:
        if stream.read(2) != b"\xff\xd8":
            raise FrameError("解析用の画像を読み取れませんでした。")
        while True:
            marker = stream.read(1)
            if not marker:
                break
            if marker != b"\xff":
                continue
            while marker == b"\xff":
                marker = stream.read(1)
            if not marker or marker in (b"\xd9", b"\xda"):
                break
            if marker in (b"\x00", b"\xd8") or 0xD0 <= marker[0] <= 0xD7:
                continue
            raw_length = stream.read(2)
            if len(raw_length) != 2:
                break
            length = struct.unpack(">H", raw_length)[0]
            if length < 2:
                break
            if marker[0] in {0xC0, 0xC1, 0xC2}:
                header = stream.read(5)
                if len(header) != 5:
                    break
                height, width = struct.unpack(">HH", header[1:])
                if width and height:
                    return width, height
                break
            stream.seek(length - 2, 1)
    raise FrameError("解析用画像の画面サイズを確認できませんでした。")


async def extract_frames(
    source: Path,
    directory: Path,
    fps: float,
    cancelled: Callable[[], bool],
    *,
    max_frames: int | None = None,
) -> FrameSequence:
    """Extract every sample at the requested density, capped only by source FPS.

    ``directory`` must be an empty dedicated temporary directory. The caller owns
    its cleanup, including failures/cancellation. A limit fails before extraction;
    it never silently drops or renumbers samples to fit a request.
    """
    _check_cancelled(cancelled)
    if not math.isfinite(fps) or fps <= 0:
        raise FrameError("確認するフレーム数には0より大きい有限の数を指定してください。")
    try:
        inspection = await _inspect(source)
        info = inspection.info
        effective_fps = min(fps, info.fps)
        count = expected_frame_count(info.duration, effective_fps)
        if max_frames is not None and count > max_frames:
            raise FrameError(
                f"{info.duration:g}秒を{effective_fps:g}fpsで確認するには{count}枚必要です。"
                f"この処理の上限{max_frames}枚を超えます。解析区間を短くするか、"
                "確認密度を自分で変更してください。画像は間引いていません。"
            )
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if any(directory.iterdir()):
            raise FrameError("解析用画像の作成先は空の専用フォルダーにしてください。")
        filters = (
            "setpts=PTS-STARTPTS,"
            + _SQUARE_PIXELS
            + f",fps={effective_fps:.12f}:start_time=0:round=up"
            + f",trim=end_frame={count}"
            + f",scale=w='min({IMAGE_MAX_EDGE},iw)':h='min({IMAGE_MAX_EDGE},ih)'"
            ":force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1"
        )
        command = _ffmpeg() + [
            "-i",
            info.path,
            "-map",
            f"0:{inspection.video_index}",
            "-an",
            "-vf",
            filters,
            "-fps_mode",
            "passthrough",
            "-frames:v",
            str(count + 1),
            "-q:v",
            "3",
            "-start_number",
            "0",
            str(directory / "frame-%08d.jpg"),
        ]
        task = asyncio.create_task(
            _run_command(
                command,
                timeout=max(120, min(3600, info.duration * 10)),
                label="ChatGPTへ渡す時刻付き画像の作成",
            )
        )
        try:
            while not task.done():
                await asyncio.wait({task}, timeout=0.25)
                _check_cancelled(cancelled)
            await task
        finally:
            if not task.done():
                task.cancel()
                try:
                    await task
                except BaseException:
                    pass
        _check_cancelled(cancelled)
        paths = sorted(directory.glob("frame-*.jpg"))
        if len(paths) != count:
            raise FrameError(
                f"{info.duration:g}秒・{effective_fps:g}fpsで必要な{count}枚に対し、"
                f"{len(paths)}枚しか確認できませんでした。全区間を確認済みとは扱わず停止しました。"
            )
        width, height = _jpeg_dimensions(paths[0])
        samples = tuple(FrameSample(index, index / effective_fps, path) for index, path in enumerate(paths))
        return FrameSequence(
            info.duration,
            fps,
            effective_fps,
            width,
            height,
            info.has_audio,
            samples,
        )
    except MediaError:
        # FFmpeg may echo local file contents/arguments in diagnostics. The UI
        # only needs the actionable message, never the raw process output.
        raise FrameError("解析用画像を作成できません。FFmpegと元動画の再生状態を確認してください。") from None
