"""Small drawing helpers shared by the UI shell."""

from __future__ import annotations

import math

import pygame


def drawArrow(
    surface: pygame.Surface,
    center: tuple[int, int],
    angle_degrees: float,
    color: tuple[int, int, int, int],
    size: int = 6,
    thickness: int = 2,
) -> None:
    """Draw a two-line chevron pointing at the requested angle."""
    angle = math.radians(angle_degrees)
    tip = (
        center[0] + math.cos(angle) * size,
        center[1] + math.sin(angle) * size,
    )
    arm = math.radians(angle_degrees - 135.0)
    other = math.radians(angle_degrees + 135.0)
    first = (
        tip[0] + math.cos(arm) * size,
        tip[1] + math.sin(arm) * size,
    )
    second = (
        tip[0] + math.cos(other) * size,
        tip[1] + math.sin(other) * size,
    )
    pygame.draw.lines(surface, color, False, (first, tip, second), thickness)
