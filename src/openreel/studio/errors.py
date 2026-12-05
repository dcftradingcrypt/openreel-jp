"""Safe analysis failures shared by providers and the video window planner."""

from __future__ import annotations


class StudioAnalysisError(RuntimeError):
    """A user-facing failure; never contains credentials or raw responses."""

    def __init__(self, message: str, *, diagnostic: dict | None = None):
        super().__init__(message)
        self.diagnostic = diagnostic


class StudioInputTooLargeError(StudioAnalysisError):
    """The actual input exceeds the model limit; split time, not frame rate."""


StudioInputTooLarge = StudioInputTooLargeError
