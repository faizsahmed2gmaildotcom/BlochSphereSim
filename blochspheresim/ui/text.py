"""Matplotlib mathtext rendering and numeric formatting for the UI."""

from __future__ import annotations

import math
import re

import matplotlib

matplotlib.rcParams["mathtext.fontset"] = "cm"
import numpy as np
import pygame
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import MathTextParser

_MATH_PARSER = MathTextParser("agg")
_MATH_CACHE: dict[tuple[str, int, tuple[int, int, int, int]], pygame.Surface] = {}
_PLAIN_CACHE: dict[tuple[str, int, tuple[int, int, int, int]], pygame.Surface] = {}
_BLOCK_CACHE: dict[tuple[str, int, int, tuple[int, int, int, int]], pygame.Surface] = {}
_TOOLTIP_CACHE: dict[tuple[str, int, int], pygame.Surface] = {}
_FONT_CACHE: dict[tuple[str, int], pygame.font.Font] = {}
_INLINE_MATH = re.compile(r"(\$[^$]*\$)")

ColorType = tuple[int, int, int, int]
UI_FONT_NAME = "dejavusans"


def formatSig(value: float | int, sf: int = 3) -> str:
    """Format a number with the requested number of significant figures."""
    if isinstance(value, int):
        if value == 0:
            return "0"
        return f"{round(value, sf - int(math.log10(abs(value))) - 1)}"

    if value == 0:
        return f"{0:.{sf - 1}f}"

    decimals = sf - int(math.floor(math.log10(abs(value)))) - 1
    if decimals > 0:
        return f"{value:.{decimals}f}"

    return f"{round(value, decimals):.0f}"


def formatDec(value: float, dp: int = 3) -> str:
    """Format a number with the requested number of decimal places."""
    return f"{value:.{dp}f}"


def formatDisplay(value: float | int, dtype: str = "float", display: str = "standard",
                  dp: int = 3) -> str:
    """Format a slider value according to its configured dtype and display mode."""
    if dtype == "int":
        if display == "scientific":
            return _formatScientificInt(int(value))
        return str(int(value))
    if display == "scientific":
        return f"{float(value):.3e}"
    return formatDec(float(value), dp)


def _formatScientificInt(value: int) -> str:
    """Format an integer-valued power of ten as compact scientific e-notation."""
    if value == 0:
        return "0"
    digits = str(abs(value))
    sign = "-" if value < 0 else ""
    return f"{sign}{digits[0]}e{len(digits) - 1}"


def mathSurface(text: str, font_size: int, color: ColorType) -> pygame.Surface:
    """Render one mathtext expression to an RGBA surface."""
    key = (text, font_size, color)
    if key in _MATH_CACHE:
        return _MATH_CACHE[key]

    try:
        surface = _mathtextSurface(text, font_size, color)
    except Exception:
        surface = _placeholderSurface(font_size, color)

    _MATH_CACHE[key] = surface
    return surface


def _mathtextSurface(text: str, font_size: int, color: ColorType) -> pygame.Surface:
    """Parse and rasterize one mathtext expression without error handling."""
    prop = FontProperties(size=font_size)
    parse = _MATH_PARSER.parse(f"${text}$", dpi=72, prop=prop)
    height, width = parse.image.shape

    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    rgba[..., 0] = color[0]
    rgba[..., 1] = color[1]
    rgba[..., 2] = color[2]
    rgba[..., 3] = parse.image

    return pygame.image.frombuffer(rgba.tobytes(), (width, height), "RGBA").convert_alpha()


def _placeholderSurface(font_size: int, color: ColorType) -> pygame.Surface:
    """Render the mathtext error placeholder, falling back to pygame font if needed."""
    try:
        return _mathtextSurface(r"\\mathrm{[math\\ error]}", font_size, color)
    except Exception:
        return uiFont(font_size).render("[math error]", True, color)


def plainSurface(text: str, font_size: int, color: ColorType) -> pygame.Surface:
    """Render a plain text run to a surface."""
    key = (text, font_size, color)
    cached = _PLAIN_CACHE.get(key)
    if cached is not None:
        return cached

    font = _font(font_size)
    surface = font.render(text, True, color)
    _PLAIN_CACHE[key] = surface
    return surface


def renderInline(text: str, font_size: int, color: ColorType) -> pygame.Surface:
    """Render text that may contain `$...$` math segments."""
    parts = [part for part in _INLINE_MATH.split(text) if part]
    if not parts:
        return mathSurface(r"\mathrm{\ }", font_size, color)

    surfaces: list[pygame.Surface] = []
    for part in parts:
        try:
            if part.startswith("$") and part.endswith("$"):
                surfaces.append(mathSurface(part[1:-1].rstrip("\\"), font_size, color))
            else:
                surfaces.append(mathSurface(r"\mathrm{" + part.rstrip("\\") + "}", font_size, color))
        except Exception:
            surfaces.append(_placeholderSurface(font_size, color))

    width = sum(surface.get_width() for surface in surfaces)
    height = max(surface.get_height() for surface in surfaces)
    result = pygame.Surface((max(1, width), max(1, height)), pygame.SRCALPHA)
    x = 0
    for surface in surfaces:
        result.blit(surface, (x, height - surface.get_height()))
        x += surface.get_width()
    return result


def wrapInline(
        text: str,
        max_width: int,
        font_size: int,
        color: ColorType,
) -> list[pygame.Surface]:
    """Wrap rich text at word boundaries and return one surface per line."""
    tokens = [token if not token.isspace() else r"\ "
              for token in re.split(r"(\$[^$]*\$|\s+)", text) if token]
    lines: list[str] = []
    current = ""

    for token in tokens:
        candidate = current + token
        if current and renderInline(candidate, font_size, color).get_width() > max_width:
            lines.append(current.rstrip())
            current = token
        else:
            current = candidate

    if current.strip():
        lines.append(current.rstrip())
    if not lines:
        lines.append("")

    return [renderInline(line, font_size, color) for line in lines]


def renderBlock(
        text: str,
        width: int,
        font_size: int,
        color: ColorType,
) -> pygame.Surface:
    """Render a wrapped rich-text block, honoring explicit newlines."""
    key = (text, width, font_size, color)
    cached = _BLOCK_CACHE.get(key)
    if cached is not None:
        return cached

    line_surfaces: list[pygame.Surface] = []
    for paragraph in text.split("\n"):
        if not paragraph.strip():
            line_surfaces.append(pygame.Surface((1, max(1, font_size // 2)), pygame.SRCALPHA))
            continue
        line_surfaces.extend(wrapInline(paragraph, width, font_size, color))

    if not line_surfaces:
        line_surfaces.append(pygame.Surface((1, 1), pygame.SRCALPHA))

    height = sum(surface.get_height() for surface in line_surfaces)
    result = pygame.Surface((max(1, width), max(1, height)), pygame.SRCALPHA)
    y = 0
    for surface in line_surfaces:
        result.blit(surface, (0, y))
        y += surface.get_height()

    _BLOCK_CACHE[key] = result
    return result


def tooltipSurface(text: str, max_width: int, font_size: int) -> pygame.Surface:
    """Render a cached tooltip panel with background, border, and wrapped text."""
    key = (text, max_width, font_size)
    cached = _TOOLTIP_CACHE.get(key)
    if cached is not None:
        return cached

    from .theme import (
        UI_PADDING,
        UI_TOOLTIP_BACKGROUND,
        UI_TOOLTIP_BORDER,
        UI_TEXT,
    )

    inner_width = max(1, max_width - 2 * UI_PADDING)
    content = renderBlock(text, inner_width, font_size, UI_TEXT)
    width = content.get_width() + 2 * UI_PADDING
    height = content.get_height() + 2 * UI_PADDING

    surface = pygame.Surface((max(1, width), max(1, height)), pygame.SRCALPHA)
    pygame.draw.rect(surface, UI_TOOLTIP_BACKGROUND, surface.get_rect(), border_radius=6)
    pygame.draw.rect(surface, UI_TOOLTIP_BORDER, surface.get_rect(), width=1, border_radius=6)
    surface.blit(content, (UI_PADDING, UI_PADDING))

    _TOOLTIP_CACHE[key] = surface
    return surface


def plainWidth(text: str, font_size: int) -> int:
    """Return the pixel width of a plain text run."""
    return _font(font_size).size(text)[0]


def uiFont(font_size: int) -> pygame.font.Font:
    """Return a cached UI font that works with pygame-ce."""
    key = (UI_FONT_NAME, font_size)
    if key not in _FONT_CACHE:
        font = pygame.font.SysFont(UI_FONT_NAME, font_size)
        _FONT_CACHE[key] = font
    return _FONT_CACHE[key]


def _font(font_size: int) -> pygame.font.Font:
    """Return a cached UI font."""
    return uiFont(font_size)
