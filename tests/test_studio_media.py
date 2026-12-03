"""Exercise actual encoded media, timestamps, sound and cancellation."""

from __future__ import annotations

import asyncio
import hashlib
import io
import math
import shutil
import struct
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from openreel.studio import media
from openreel.studio.models import Candidate, Span, StudioSettings

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "2", "-filter_threads", "2",
                    "-filter_complex_threads", "2", *args], check=True, capture_output=True, timeout=30)


@pytest.fixture(scope="module")
def sources(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    folder = tmp_path_factory.mktemp("日本語 動画")
    silent = folder / "動きだけ 左右確認.mp4"
    sound = folder / "音と間を残す.mp4"
    vfr = folder / "可変フレーム 縦.mp4"
    temporary = folder / "横の素材.mp4"
    _ffmpeg("-f", "lavfi", "-i", "color=c=0x223344:s=320x180:r=12:d=5,"
            "drawbox=x=0:y=0:w=40:h=ih:color=red:t=fill,"
            "drawbox=x=280:y=0:w=40:h=ih:color=blue:t=fill",
            "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", str(silent))
    audio = "aevalsrc=if(between(t\\,1\\,1.5)\\,0\\,sin(2*PI*if(lt(t\\,2.5)\\,440\\,880)*t)):s=48000:d=5"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=5",
            "-f", "lavfi", "-i", audio, "-c:v", "libx264", "-threads", "2",
            "-c:a", "aac", "-b:a", "192k", str(sound))
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=5",
            "-vf", "select='if(lt(t,2),not(mod(n,3)),1)',setsar=3/2", "-fps_mode", "vfr",
            "-c:v", "libx264", "-threads", "2", str(temporary))
    _ffmpeg("-display_rotation", "90", "-i", str(temporary), "-c", "copy", str(vfr))
    return {"silent": silent, "sound": sound, "vfr": vfr}


def _candidate(*segments: tuple[float, float]) -> Candidate:
    return Candidate(id="visual_candidate", title="準備から結果まで", reason="映像で確認", main_relevance=1,
                     complete=True, confidence=0.9, status="accepted",
                     segments=[Span(start=start, end=end) for start, end in segments])


async def _frame(path: Path, at: float = 0.5) -> Image.Image:
    data = await media._run_command(["ffmpeg", "-v", "error", "-threads", "2", "-ss", str(at),
                                    "-i", str(path), "-frames:v", "1", "-f", "image2pipe",
                                    "-c:v", "png", "-threads", "2", "-"], timeout=15, label="試験画像取得")
    return Image.open(io.BytesIO(data)).convert("RGB")


async def _samples(path: Path, start: float) -> tuple[float, ...]:
    raw = await media._run_command(["ffmpeg", "-v", "error", "-threads", "2", "-ss", str(start),
                                   "-i", str(path), "-t", "0.1", "-vn", "-ac", "1", "-ar", "48000",
                                   "-f", "f32le", "-"], timeout=15, label="試験音声取得")
    return struct.unpack(f"<{len(raw) // 4}f", raw)


def _frequency(samples: tuple[float, ...]) -> float:
    crossings = sum(left <= 0 < right for left, right in zip(samples, samples[1:]))
    return crossings / (len(samples) / 48000)


async def test_silent_japanese_path_fit_keeps_both_edges(sources, tmp_path):
    original = hashlib.sha256(sources["silent"].read_bytes()).hexdigest()
    output = tmp_path / "日本語の完成動画.mp4"
    qc = await media.render_candidate(sources["silent"], output, _candidate((0.5, 1.7)),
                                      StudioSettings(min_seconds=1, max_seconds=2))
    assert qc["ok"] and qc["full_decode"]
    assert (qc["width"], qc["height"]) == (1080, 1920)
    assert not qc["has_audio"]
    assert qc["duration"] == pytest.approx(1.2, abs=0.12)
    frame = await _frame(output)
    left, right, padding = frame.getpixel((20, 960)), frame.getpixel((1060, 960)), frame.getpixel((540, 100))
    assert left[0] > 200 and left[2] < 50  # Entire left edge survives the vertical fit.
    assert right[2] > 200 and right[0] < 50  # Entire right edge survives too.
    assert max(padding) < 70
    assert hashlib.sha256(sources["silent"].read_bytes()).hexdigest() == original
    assert not list(tmp_path.glob("*.partial.mp4"))


async def test_multiple_ranges_keep_audio_and_the_quiet_pause(sources, tmp_path):
    output = tmp_path / "繋いでも間と音は残す.mp4"
    qc = await media.render_candidate(sources["sound"], output, _candidate((0.5, 2), (3, 4)),
                                      StudioSettings(min_seconds=1, max_seconds=3, aspect_ratio="16:9"))
    assert (qc["width"], qc["height"]) == (1280, 720)
    assert qc["has_audio"] and qc["duration"] == pytest.approx(2.5, abs=0.12)
    first, quiet, last = await asyncio.gather(_samples(output, 0.2), _samples(output, 0.7), _samples(output, 2))
    assert _frequency(first) == pytest.approx(440, abs=20)
    assert math.sqrt(sum(value * value for value in quiet) / len(quiet)) < 0.01
    assert _frequency(last) == pytest.approx(880, abs=20)


async def test_delayed_audio_stays_delayed_instead_of_moving_to_start(sources, tmp_path):
    delayed = tmp_path / "音声が遅れて始まる.mp4"
    _ffmpeg("-i", str(sources["sound"]), "-itsoffset", "0.35", "-i", str(sources["sound"]),
            "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", str(delayed))
    output = tmp_path / "音のタイミングを保持.mp4"
    await media.render_candidate(delayed, output, _candidate((0, 1)),
                                 StudioSettings(min_seconds=0.5, max_seconds=2, aspect_ratio="16:9"))
    quiet, audible = await asyncio.gather(_samples(output, 0.05), _samples(output, 0.5))
    assert math.sqrt(sum(value * value for value in quiet) / len(quiet)) < 0.01
    assert _frequency(audible) == pytest.approx(440, abs=20)


@pytest.mark.parametrize("layout", ["blur", "center"])
async def test_explicit_layouts_render_square(sources, tmp_path, layout):
    qc = await media.render_candidate(sources["silent"], tmp_path / f"{layout}.mp4", _candidate((1, 2)),
                                      StudioSettings(min_seconds=0.5, max_seconds=2, aspect_ratio="1:1", layout=layout))
    assert (qc["width"], qc["height"]) == (1080, 1080)
    assert qc["layout"] == layout


async def test_analysis_proxy_caps_fps_without_upscaling_and_retains_audio(sources, tmp_path):
    silent = await media.make_analysis_clip(sources["silent"], tmp_path / "確認用.mp4", 1, 3, fps=30)
    info = await media.probe(silent)
    assert info.fps <= 12.01
    assert info.width <= 320 and info.height <= 180
    sound = await media.make_analysis_clip(sources["sound"], tmp_path / "音あり確認.mp4", 1, 3, fps=2)
    sound_info = await media.probe(sound)
    assert sound_info.fps == pytest.approx(2)
    assert sound_info.has_audio


async def test_vfr_rotated_nonsquare_pixels_use_time_not_frame_number(sources, tmp_path):
    info = await media.probe(sources["vfr"])
    assert (info.width, info.height) == (180, 480)
    assert 12 < info.fps < 29
    qc = await media.render_candidate(sources["vfr"], tmp_path / "可変フレーム完成.mp4", _candidate((1.2, 3.2)),
                                      StudioSettings(min_seconds=1, max_seconds=3, aspect_ratio="16:9"))
    assert qc["duration"] == pytest.approx(2, abs=0.15)
    frame = await _frame(Path(qc["path"]))
    # A rotated 3:8 scene fitted into 1280x720 is 270px wide, not stretched.
    padding = frame.getpixel((400, 360))
    assert max(padding) < 70
    assert max(frame.getpixel((640, 360))) > 70


@pytest.mark.parametrize("ranges", [[], [(0, 7)], [(2, 3), (1, 2)], [(0, 2), (1, 3)], [(0, 4)]])
async def test_invalid_or_excessive_ranges_are_rejected_not_truncated(sources, tmp_path, ranges):
    output = tmp_path / "保存してはいけない.mp4"
    with pytest.raises(media.MediaError):
        await media.render_candidate(sources["silent"], output, _candidate(*ranges),
                                     StudioSettings(min_seconds=1, max_seconds=3))
    assert not output.exists()


async def test_nonfinite_timing_is_rejected(sources, tmp_path):
    with pytest.raises(media.MediaError, match="有限"):
        await media.make_analysis_clip(sources["silent"], tmp_path / "bad.mp4", float("nan"), 2, 1)


async def test_cancel_render_stops_actual_ffmpeg_and_removes_partial(sources, tmp_path, monkeypatch):
    original_spawn = asyncio.create_subprocess_exec
    original_command = media._ffmpeg
    running = asyncio.get_running_loop().create_future()

    async def capture_spawn(*args, **kwargs):
        process = await original_spawn(*args, **kwargs)
        if "-filter_complex" in args and not running.done():
            running.set_result(process)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", capture_spawn)
    # Realtime input ensures there is a live encode to cancel even on fast CPUs.
    monkeypatch.setattr(media, "_ffmpeg", lambda: original_command() + ["-re"])
    output = tmp_path / "中断した完成動画.mp4"
    task = asyncio.create_task(media.render_candidate(sources["silent"], output, _candidate((0, 5)),
                                                      StudioSettings(min_seconds=1, max_seconds=5)))
    process = await asyncio.wait_for(running, timeout=5)
    await asyncio.sleep(0.2)
    assert process.returncode is None
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)
    assert process.returncode is not None
    assert not output.exists()
    assert not list(tmp_path.glob("*.partial.mp4"))
