"""Shared DTOs for the Japanese, content-based video editor.

Every time in these public models is an absolute second in the original video.
Provider responses use separate private models in ``analysis.py``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .gemini_catalog import DEFAULT_GEMINI_MODEL


class StudioModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class StudioSettings(StudioModel):
    provider: Literal["gemini", "chatgpt", "manual"] = "gemini"
    mode: Literal["visual", "speech", "mixed"] = "visual"
    structure: Literal["whole", "intro_conclusion", "highlights"] = "whole"
    instructions: str = Field(default="", max_length=12000)
    model: str = Field(default=DEFAULT_GEMINI_MODEL, min_length=1, max_length=200)
    gemini_model_recovery: bool = True
    min_seconds: float = Field(default=8, gt=0, le=180)
    max_seconds: float = Field(default=60, gt=0, le=180)
    max_clips: int = Field(default=3, ge=1, le=8)
    scan_fps: float = Field(default=1, ge=0.1, le=24)
    detail_fps: float = Field(default=8, ge=0.1, le=24)
    window_seconds: float = Field(default=180, ge=10, le=1800)
    overlap_seconds: float = Field(default=20, ge=0, le=600)
    layout: Literal["fit", "blur", "center"] = "fit"
    aspect_ratio: Literal["9:16", "16:9", "1:1"] = "9:16"
    review_export: bool = True
    max_model_calls: int = Field(default=80, ge=1, le=200)

    @model_validator(mode="after")
    def check_intervals(self) -> StudioSettings:
        if self.provider == "chatgpt" and self.mode != "visual":
            raise ValueError(
                "ChatGPT接続は時刻付き画像だけを確認し、音声は受け取りません。"
                "「映像を中心に判断」を選ぶか、音声も扱えるGeminiを選んでください。"
            )
        if self.provider == "manual" and self.review_export:
            raise ValueError("手動で切り出す場合は、完成動画のAI確認をオフにしてください。")
        if self.min_seconds > self.max_seconds:
            raise ValueError("最短の長さは最長の長さ以下にしてください。")
        if self.overlap_seconds >= self.window_seconds:
            raise ValueError("重複時間は解析区間の長さより短くしてください。")
        if self.detail_fps < self.scan_fps:
            raise ValueError("詳しく確認するフレーム数は全体確認のフレーム数以上にしてください。")
        if not self.model.strip() or any(ord(char) < 32 for char in self.model):
            raise ValueError("有効なモデル名を指定してください。")
        self.model = self.model.strip()
        return self


class MediaInfo(StudioModel):
    path: str
    duration: float = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fps: float = Field(gt=0)
    has_audio: bool


class Span(StudioModel):
    start: float = Field(ge=0)
    end: float = Field(gt=0)

    @model_validator(mode="after")
    def check_order(self) -> Span:
        if self.end <= self.start:
            raise ValueError("終了時刻は開始時刻より後にしてください。")
        return self


class Evidence(StudioModel):
    time: float = Field(ge=0)
    description: str
    phase: Literal["setup", "action", "result"]


class Candidate(StudioModel):
    id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,96}$")
    title: str
    reason: str
    segments: list[Span] = Field(default_factory=list)
    setup: str = ""
    action: str = ""
    result: str = ""
    main_relevance: float = Field(ge=0, le=1)
    complete: bool
    confidence: float = Field(ge=0, le=1)
    evidence: list[Evidence] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    status: Literal["accepted", "needs_review", "rejected"]
    selected: bool = False


class AnalysisReport(StudioModel):
    theme: str
    summary: str
    candidates: list[Candidate] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    coverage: list[dict] = Field(default_factory=list)
    model_calls: int = Field(default=0, ge=0)
    models_used: list[str] = Field(default_factory=list)
    recovery_events: list[dict] = Field(default_factory=list)
