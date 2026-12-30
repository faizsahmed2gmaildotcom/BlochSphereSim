"""Shared real-time sigmoid easing for UI height and collapse animations."""

from __future__ import annotations

import math

from .theme import UI_ANIMATION_STEEPNESS, UI_ANIMATION_TIME


def animationStep(ui_framerate: int) -> float:
    """Return the normalized progress added by one UI tick at this framerate."""
    ticks = max(1, round(UI_ANIMATION_TIME * max(1, int(ui_framerate))))
    return 1.0 / ticks


def easeSigmoid(progress: float) -> float:
    """Map linear 0..1 progress through a normalized logistic sigmoid."""
    progress = max(0.0, min(1.0, float(progress)))
    steepness = UI_ANIMATION_STEEPNESS

    def logistic(value: float) -> float:
        """Evaluate the logistic curve centered at 0.5."""
        return 1.0 / (1.0 + math.exp(-steepness * (value - 0.5)))

    low = logistic(0.0)
    high = logistic(1.0)
    return (logistic(progress) - low) / (high - low)
