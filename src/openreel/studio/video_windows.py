"""Bound real video requests without discarding time or lowering frame rate.

The frame bound is a planning limit, not a claim about a model's tokenization.
Providers check the actual request; a confirmed token overflow splits only the
affected interval again. The partition is saved before proceeding so a resume
does not upload the same known oversized input repeatedly.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from .errors import StudioInputTooLarge
from .models import Span

ResponseT = TypeVar("ResponseT", bound=BaseModel)
MAX_VIDEO_FRAMES = 1536
MAX_VIDEO_SECONDS = 180.0
WINDOW_PLAN_VERSION = 1


def video_window_seconds(fps: float) -> float:
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("解析フレーム数は正の有限の数で指定してください。")
    # Leave one frame for the proxy's rounding at its trailing boundary.
    return min(MAX_VIDEO_SECONDS, (MAX_VIDEO_FRAMES - 1) / fps)


def bounded_video_windows(context: Span, fps: float, overlap: float = 20.0) -> list[Span]:
    limit = video_window_seconds(fps)
    overlap = min(max(0.0, overlap), limit / 4)
    windows = []
    start = context.start
    while start < context.end:
        end = min(context.end, start + limit)
        windows.append(Span(start=start, end=end))
        if end >= context.end:
            break
        start = end - overlap
    return windows


def _key(value: Any, *, length: int = 20) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()[:length]


def _write_partition(path: Path, windows: list[Span]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    ordered = sorted(windows, key=lambda window: (window.start, window.end))
    temporary.write_text(json.dumps([window.model_dump() for window in ordered]), encoding="utf-8")
    temporary.replace(path)


def _read_partition(path: Path, context: Span, fps: float) -> list[Span] | None:
    try:
        windows = [Span.model_validate(item) for item in json.loads(path.read_text(encoding="utf-8"))]
        windows.sort(key=lambda window: (window.start, window.end))
        if not windows or min(w.start for w in windows) != context.start or max(w.end for w in windows) != context.end:
            return None
        covered_end = context.start
        for window in windows:
            if (window.start < context.start or window.start > covered_end or window.end > context.end
                    or window.end - window.start > video_window_seconds(fps) + 1e-6):
                return None
            covered_end = max(covered_end, window.end)
        return windows
    except (OSError, ValueError, TypeError):
        return None


async def request_video_windows(
    session: Any,
    *,
    source: Path,
    context: Span,
    fps: float,
    stage: str,
    schema: type[ResponseT],
    prompt: Callable[[Span], str],
    message: str,
    fraction: float,
    overlap: float = 20.0,
    preserve_single_stage: bool = False,
    force_split: bool = False,
) -> list[tuple[ResponseT, Span, bool, dict]]:
    """Inspect every overlapping interval using the session's cache and budget."""
    from .media import make_analysis_audio_clip, make_analysis_clip

    plan_key = _key({"context": context.model_dump(), "fps": fps, "version": WINDOW_PLAN_VERSION})
    plan_name = _key({"stage": stage, "plan": plan_key}, length=32)
    plan_path = session.cache_dir / f"p-{plan_name}.json"
    legacy_plan_path = session.cache_dir / f"{stage}-windows-{plan_key}.json"
    saved_windows = _read_partition(plan_path, context, fps) or _read_partition(legacy_plan_path, context, fps)
    windows = saved_windows or bounded_video_windows(context, fps, overlap)
    if not saved_windows and force_split and len(windows) == 1:
        if context.end - context.start <= max(1.0, 2 / fps):
            raise StudioInputTooLarge(
                "この短い映像と編集希望でもAIの入力上限を超えています。編集希望を短くしてください。"
            )
        middle = (context.start + context.end) / 2
        half_overlap = min(5.0, (context.end - context.start) / 10)
        windows = [Span(start=context.start, end=middle + half_overlap),
                   Span(start=middle - half_overlap, end=context.end)]
        _write_partition(plan_path, windows)
    results = []
    index = 0
    while index < len(windows):
        if session.cancelled():
            raise asyncio.CancelledError("解析を停止しました。保存済みの区間から再開できます。")
        window = windows[index]
        single = len(windows) == 1 and window == context
        # Keep the logical stage stable for legacy response-cache reads, while
        # avoiding long Windows filenames for newly generated video files.
        part_stage = stage if single and preserve_single_stage else f"{stage}-window-{_key(window.model_dump())}"
        video_name = _key({"stage": part_stage, "window": window.model_dump()}, length=32)
        output = session.cache_dir / f"v-{video_name}.mp4"

        async def make_video(w: Span = window, path: Path = output) -> Path:
            if session.settings.mode == "speech":
                return await make_analysis_audio_clip(source, path, w.start, w.end)
            return await make_analysis_clip(source, path, w.start, w.end, fps)

        try:
            response, cached = await session.request(
                part_stage, schema, prompt(window), make_video, fps,
                message if single else f"{message}（{index + 1}/{len(windows)}区間）", fraction,
            )
        except StudioInputTooLarge:
            duration = window.end - window.start
            # A tiny input cannot be made meaningful by splitting indefinitely.
            # Preserve the provider's actual error rather than lowering quality.
            if duration <= max(1.0, 2 / fps):
                raise
            middle = (window.start + window.end) / 2
            half_overlap = min(5.0, duration / 10)
            windows[index:index + 1] = [
                Span(start=window.start, end=middle + half_overlap),
                Span(start=middle - half_overlap, end=window.end),
            ]
            # With overlapping windows, a newly split right half can begin
            # after the next pending window. Keep both first-run and resumed
            # observations in the same source-time order.
            windows[index:] = sorted(windows[index:], key=lambda part: (part.start, part.end))
            _write_partition(plan_path, windows)
            continue
        results.append((response, window, cached, dict(session.last_input_metadata)))
        index += 1
    return results
