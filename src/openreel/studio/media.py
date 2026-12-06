"""Local media operations for the Japanese visual editor.

Times are seconds on the source timeline, never decoded-frame indexes.  No
operation changes the source, removes pauses, or normalises the soundtrack.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import shutil
import signal
import subprocess
import uuid
import wave
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Sequence

from .models import Candidate, MediaInfo, StudioSettings


class MediaError(RuntimeError):
    """An actionable error safe to display in the local editor."""


@dataclass(frozen=True)
class _Inspection:
    info: MediaInfo
    video_index: int
    audio_index: int | None


def _binary(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise MediaError(f"{name} が見つかりません。FFmpeg をインストールし、起動し直してください。")
    return path


async def _stop_process(process: asyncio.subprocess.Process) -> None:
    """Stop the process and its children, and reap it before returning."""
    if process.returncode is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
    except ProcessLookupError:
        await process.wait()
        return
    try:
        await asyncio.wait_for(process.wait(), timeout=2)
    except asyncio.TimeoutError:
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        except ProcessLookupError:
            pass
        await process.wait()


async def _run_command(args: Sequence[str], *, timeout: float, label: str) -> bytes:
    """Use argument arrays, bounded time, and cancellation that stops FFmpeg."""
    options: dict = {"start_new_session": True} if os.name == "posix" else {
        "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW,
    }
    spawning = asyncio.create_task(asyncio.create_subprocess_exec(
        *args,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        **options,
    ))
    try:
        process = await asyncio.shield(spawning)
    except asyncio.CancelledError:
        # Shielding the spawn prevents cancellation between creating the OS
        # process and obtaining its handle from leaving an orphan behind.
        try:
            process = await spawning
        except OSError:
            raise
        await _stop_process(process)
        raise
    except OSError as exc:
        raise MediaError(f"{label}を開始できませんでした: {exc}") from exc
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
    except asyncio.CancelledError:
        await _stop_process(process)
        raise
    except asyncio.TimeoutError as exc:
        await _stop_process(process)
        raise MediaError(f"{label}が制限時間を超えました。短い区間でやり直してください。") from exc
    if process.returncode:
        detail = stderr.decode("utf-8", errors="replace").strip()[-5000:]
        raise MediaError(f"{label}に失敗しました。動画を再生できるか確認してください。\n{detail}")
    return stdout


def _positive_number(value: object, default: float | None = None) -> float | None:
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) and result > 0 else default


def _rate(value: object, default: float = 1.0) -> float:
    try:
        result = float(Fraction(str(value).replace(":", "/")))
    except (ValueError, ZeroDivisionError):
        return default
    return result if math.isfinite(result) and result > 0 else default


async def _inspect(source: Path) -> _Inspection:
    source = Path(source).resolve()
    if not source.is_file() or source.stat().st_size == 0:
        raise MediaError("動画ファイルが見つからないか、空です。元の動画を選び直してください。")
    raw = await _run_command(
        [_binary("ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json", str(source)],
        timeout=60,
        label="動画情報の確認",
    )
    try:
        data = json.loads(raw)
        streams = data.get("streams", [])
        video = next(stream for stream in streams if stream.get("codec_type") == "video"
                     and not stream.get("disposition", {}).get("attached_pic"))
        audio = next((stream for stream in streams if stream.get("codec_type") == "audio"), None)
        duration = _positive_number(video.get("duration")) or _positive_number(data.get("format", {}).get("duration"))
        if duration is None:
            raise ValueError("duration")
        width, height = int(video["width"]), int(video["height"])
        width = max(1, round(width * _rate(video.get("sample_aspect_ratio"))))
        rotation = 0.0
        for item in video.get("side_data_list", []):
            if "rotation" in item:
                rotation = float(item["rotation"])
                break
        else:
            rotation = float(video.get("tags", {}).get("rotate", 0))
        if math.isfinite(rotation) and round(rotation / 90) % 2:
            width, height = height, width
        fps = _rate(video.get("avg_frame_rate"), default=0) or _rate(video.get("r_frame_rate"), default=30)
        info = MediaInfo(path=str(source), duration=duration, width=width, height=height,
                         fps=fps, has_audio=audio is not None)
        return _Inspection(info, int(video["index"]), int(audio["index"]) if audio is not None else None)
    except (KeyError, TypeError, ValueError, StopIteration) as exc:
        raise MediaError("動画の長さや画面サイズを読み取れません。MP4 などの動画ファイルを選んでください。") from exc


async def probe(source: Path) -> MediaInfo:
    """Return display dimensions (including pixel aspect and rotation)."""
    return (await _inspect(source)).info


def _validate_span(start: float, end: float, duration: float) -> tuple[float, float]:
    if not all(math.isfinite(value) for value in (start, end)):
        raise MediaError("開始・終了時刻には有限の秒数を指定してください。")
    if start < 0 or end <= start:
        raise MediaError("開始は 0 秒以上、終了は開始より後にしてください。")
    if end > duration + 0.001:
        raise MediaError(f"終了時刻 {end:.3f} 秒が元動画の長さ {duration:.3f} 秒を超えています。")
    return start, min(end, duration)


def _output_paths(source: Path, output: Path) -> tuple[Path, Path]:
    output = Path(output).resolve()
    if output == Path(source).resolve():
        raise MediaError("元動画と同じ場所には書き出せません。別のファイル名を指定してください。")
    output.parent.mkdir(parents=True, exist_ok=True)
    # The output stem may already describe several nested analysis stages.
    # Repeating it here pushed normal Windows data paths beyond MAX_PATH.
    temporary = output.with_name(f".{uuid.uuid4().hex}.partial.mp4")
    return output, temporary


def _ffmpeg() -> list[str]:
    return [_binary("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
            "-threads", "2", "-filter_threads", "2", "-filter_complex_threads", "2"]


def _seconds(value: float) -> str:
    return f"{value:.9f}"


# FFmpeg autorotates before this filter. Normalise non-square input pixels
# before fitting them into a square-pixel canvas, so the picture is not warped.
_SQUARE_PIXELS = "scale=w='max(2,trunc(iw*sar/2)*2)':h='max(2,trunc(ih/2)*2)',setsar=1"


async def make_analysis_clip(source: Path, output: Path, start: float, end: float, fps: float) -> Path:
    """Make a bounded, <=720p proxy with audio for content analysis."""
    inspection = await _inspect(source)
    info = inspection.info
    start, end = _validate_span(start, end, info.duration)
    if not math.isfinite(fps) or fps <= 0:
        raise MediaError("解析フレーム数には 0 より大きい有限の数を指定してください。")
    effective_fps = min(fps, info.fps)
    output, temporary = _output_paths(source, output)
    command = _ffmpeg() + ["-ss", _seconds(start), "-t", _seconds(end - start), "-i", info.path,
                          "-map", f"0:{inspection.video_index}"]
    if inspection.audio_index is not None:
        command += [
            "-map", f"0:{inspection.audio_index}", "-af",
            f"atrim=start=0:duration={_seconds(end - start)},"
            "aresample=48000:async=1:first_pts=0,"
            f"apad=whole_dur={_seconds(end - start)},atrim=duration={_seconds(end - start)}",
        ]
    command += ["-vf", _SQUARE_PIXELS + ",scale=w='min(1280,iw)':h='min(720,ih)'"
                f":force_original_aspect_ratio=decrease:force_divisible_by=2,fps={effective_fps:.9f}:round=up",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p",
                "-threads", "2", "-c:a", "aac", "-b:a", "128k", "-map_metadata", "-1",
                "-metadata:s:v:0", "rotate=0", "-movflags", "+faststart", str(temporary)]
    try:
        await _run_command(command, timeout=max(120, min(3600, (end - start) * 10)), label="解析用動画の作成")
        result = await probe(temporary)
        # A sparse proxy may extend by one output frame at its tail. Anything
        # beyond that would invalidate the local-to-source timestamp mapping.
        tolerance = max(0.05, 1 / effective_fps + 0.01)
        if abs(result.duration - (end - start)) > tolerance:
            raise MediaError(
                f"解析用動画の長さが一致しません（予定 {end - start:.3f} 秒、"
                f"実際 {result.duration:.3f} 秒）。この区間は解析へ送信しませんでした。"
            )
        if result.has_audio != info.has_audio:
            raise MediaError("解析用動画の音声を保持できませんでした。")
        os.replace(temporary, output)
        return output
    finally:
        temporary.unlink(missing_ok=True)


async def make_analysis_audio_clip(source: Path, output: Path, start: float, end: float) -> Path:
    """Extract a time-aligned mono WAV without encoding or transmitting picture frames."""
    inspection = await _inspect(source)
    info = inspection.info
    start, end = _validate_span(start, end, info.duration)
    if inspection.audio_index is None:
        raise MediaError("音声だけの判定を選びましたが、この動画に音声がありません。映像だけを選んでください。")
    output = output.with_suffix(".wav").resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{uuid.uuid4().hex}.partial.wav")
    duration = _seconds(end - start)
    audio_filter = (
        "aresample=16000:async=1:first_pts=0,"
        f"apad=whole_dur={duration},atrim=duration={duration}"
    )
    try:
        await _run_command(
            _ffmpeg() + ["-ss", _seconds(start), "-t", duration, "-i", info.path,
                         "-map", f"0:{inspection.audio_index}", "-vn", "-af", audio_filter,
                         "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-map_metadata", "-1", str(temporary)],
            timeout=max(60, min(600, (end - start) * 4)), label="分析用音声の抽出",
        )
        with wave.open(str(temporary), "rb") as stream:
            actual = stream.getnframes() / stream.getframerate()
            if abs(actual - (end - start)) > 0.05:
                raise MediaError("抽出した音声の長さが元の確認区間と一致しません。")
        os.replace(temporary, output)
        return output
    finally:
        temporary.unlink(missing_ok=True)


async def select_analysis_media(source: Path, directory: Path, mode: str) -> Path:
    """Only prepare the modality explicitly requested; never alter the source."""
    if mode == "mixed":
        return source
    inspection = await _inspect(source)
    info = inspection.info
    if mode == "speech":
        return await make_analysis_audio_clip(source, directory / "audio.wav", 0, info.duration)
    if mode != "visual":
        raise MediaError("分析方法が正しくありません。")
    if not info.has_audio:
        return source
    output = directory / "visual.mp4"
    await _run_command(
        _ffmpeg() + ["-i", info.path, "-map", f"0:{inspection.video_index}", "-an",
                     "-c:v", "copy", "-map_metadata", "-1", "-movflags", "+faststart", str(output)],
        timeout=max(60, min(600, info.duration * 4)), label="音声を除いた分析用映像の作成",
    )
    result = await probe(output)
    if result.has_audio or abs(result.duration - info.duration) > max(0.05, 1 / info.fps + 0.01):
        raise MediaError("音声を除いた映像の長さまたは形式を確認できませんでした。")
    return output


def _layout_filter(layout: str, width: int, height: int, index: int) -> str:
    prefix = f"[part{index}]"
    suffix = f"[v{index}]"
    fit = f"scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2"
    fill = f"scale={width}:{height}:force_original_aspect_ratio=increase:force_divisible_by=2"
    if layout == "fit":
        return f"{prefix}{fit},pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=0x111827,setsar=1{suffix}"
    if layout == "center":
        return f"{prefix}{fill},crop={width}:{height},setsar=1{suffix}"
    if layout == "blur":
        return (
            f"{prefix}split=2[fg{index}][bg{index}];"
            f"[bg{index}]{fill},crop={width}:{height},boxblur=20:1[blur{index}];"
            f"[fg{index}]{fit}[fit{index}];"
            f"[blur{index}][fit{index}]overlay=(W-w)/2:(H-h)/2:shortest=1,setsar=1{suffix}"
        )
    raise MediaError("画面の配置は全景・背景ぼかし・中央切り抜きから選んでください。")


async def render_candidate(source: Path, output: Path, candidate: Candidate, settings: StudioSettings) -> dict:
    """Render only validated complete ranges; never cut off to meet a limit.

    The returned QC is mechanical. Whether the setup, action and result still
    make sense is checked separately by the analysis/review layer.
    """
    inspection = await _inspect(source)
    info = inspection.info
    if not 1 <= len(candidate.segments) <= 3:
        raise MediaError("書き出す区間は 1～3 個にしてください。")
    spans = [_validate_span(span.start, span.end, info.duration) for span in candidate.segments]
    for previous, following in zip(spans, spans[1:]):
        if following[0] < previous[1]:
            raise MediaError("区間は元動画の順番に並べ、重複しないようにしてください。")
    duration = sum(end - start for start, end in spans)
    if duration > settings.max_seconds + 0.000001:
        raise MediaError(f"選んだ区間は合計 {duration:.2f} 秒です。上限 {settings.max_seconds:g} 秒を超えています。"
                         "結果の途中で切らず、区間または上限を変更してください。")
    if duration < settings.min_seconds - 0.000001:
        raise MediaError(f"選んだ区間は合計 {duration:.2f} 秒です。最短 {settings.min_seconds:g} 秒より短いため、"
                         "区間または最短の長さを変更してください。")
    dimensions = {"9:16": (1080, 1920), "16:9": (1280, 720), "1:1": (1080, 1080)}
    try:
        width, height = dimensions[settings.aspect_ratio]
    except KeyError as exc:
        raise MediaError("画面の比率は 9:16・16:9・1:1 から選んでください。") from exc
    frame_rate = 60 if info.fps > 30.5 else 30
    filters: list[str] = []
    for index, (start, end) in enumerate(spans):
        # Each input is independently sought to its selected source interval.
        # Its clock already starts at zero; subtracting source time again here
        # would lose the picture or move delayed audio ahead of its action.
        filters.append(f"[{index}:{inspection.video_index}]trim=start=0:duration={_seconds(end - start)},"
                       f"setpts=PTS-STARTPTS,{_SQUARE_PIXELS},fps={frame_rate},format=yuv420p[part{index}]")
        filters.append(_layout_filter(settings.layout, width, height, index))
        if inspection.audio_index is not None:
            filters.append(f"[{index}:{inspection.audio_index}]atrim=start=0:duration={_seconds(end - start)},"
                           "asetpts=PTS,aresample=48000:async=1:first_pts=0,"
                           f"apad=whole_dur={_seconds(end - start)},atrim=duration={_seconds(end - start)}[a{index}]")
    inputs = "".join(f"[v{index}]" + (f"[a{index}]" if info.has_audio else "") for index in range(len(spans)))
    filters.append(f"{inputs}concat=n={len(spans)}:v=1:a={int(info.has_audio)}[video]"
                   + ("[audio]" if info.has_audio else ""))
    output, temporary = _output_paths(source, output)
    command = _ffmpeg()
    for start, end in spans:
        command += ["-threads", "2", "-ss", _seconds(start), "-t", _seconds(end - start), "-i", info.path]
    command += ["-filter_complex", ";".join(filters), "-map", "[video]"]
    if info.has_audio:
        command += ["-map", "[audio]", "-c:a", "aac", "-b:a", "192k"]
    command += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                "-threads", "2", "-fps_mode", "cfr", "-r", str(frame_rate), "-map_metadata", "-1",
                "-metadata:s:v:0", "rotate=0", "-movflags", "+faststart", str(temporary)]
    try:
        await _run_command(command, timeout=max(120, min(3600, duration * 12)), label="動画の書き出し")
        result = await probe(temporary)
        tolerance = max(0.15, len(spans) / frame_rate + 0.05)
        if (result.width, result.height) != (width, height):
            raise MediaError("書き出した動画の画面サイズが指定と異なります。完成品として保存しませんでした。")
        if abs(result.duration - duration) > tolerance:
            raise MediaError(f"書き出した動画の長さが一致しません（予定 {duration:.3f} 秒、"
                             f"実際 {result.duration:.3f} 秒）。完成品として保存しませんでした。")
        if result.has_audio != info.has_audio:
            raise MediaError("書き出した動画の音声を保持できませんでした。完成品として保存しませんでした。")
        await _run_command(
            _ffmpeg() + ["-xerror", "-err_detect", "explode", "-i", str(temporary),
                         "-map", "0:v:0", "-map", "0:a:0?", "-f", "null", "-"],
            timeout=max(90, min(1800, duration * 6)),
            label="完成動画の全編確認",
        )
        os.replace(temporary, output)
        warnings = ["映像の意味や展開の確認は別工程です。機械検査だけでは採否を決めません。"]
        if settings.layout == "center":
            warnings.append("中央切り抜きのため画面の端が除かれています。原因と結果が両方見えるか確認してください。")
        return {
            "ok": True,
            "path": str(output),
            "duration": result.duration,
            "expected_duration": duration,
            "width": result.width,
            "height": result.height,
            "fps": result.fps,
            "has_audio": result.has_audio,
            "full_decode": True,
            "layout": settings.layout,
            "aspect_ratio": settings.aspect_ratio,
            "segments": [{"start": start, "end": end} for start, end in spans],
            "warnings": warnings,
        }
    finally:
        temporary.unlink(missing_ok=True)


async def make_analysis_montage(
    source: Path, output: Path, candidate: Candidate, settings: StudioSettings,
) -> Path:
    """Join the chosen real source ranges while preserving the complete picture.

    This checks story continuity before auto-accepting a long-context proposal.
    The user's final crop and layout are checked separately on the final export.
    """
    await render_candidate(
        source, output, candidate, settings.model_copy(update={"layout": "fit", "aspect_ratio": "16:9"}),
    )
    return Path(output)
