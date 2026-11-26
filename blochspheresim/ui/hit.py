"""Screen-space hit regions and scrollbar geometry for the UI overlay."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pygame


@dataclass
class HitRegion:
    """One clickable or hoverable rectangle in window coordinates."""

    rect: pygame.Rect
    layer: int
    kind: str
    target: Any


class HitMap:
    """A top-down collection of UI hit regions."""

    def __init__(self) -> None:
        """Create an empty hit map."""
        self.regions: list[HitRegion] = []

    def clear(self) -> None:
        """Remove every region."""
        self.regions.clear()

    def add(self, rect: pygame.Rect, layer: int, kind: str, target: Any) -> None:
        """Add one screen-space region."""
        if rect.width > 0 and rect.height > 0:
            self.regions.append(HitRegion(pygame.Rect(rect), layer, kind, target))

    def topmost(self, position: tuple[int, int]) -> HitRegion | None:
        """Return the highest-layer region containing a point."""
        for region in sorted(self.regions, key=lambda item: item.layer, reverse=True):
            if region.rect.collidepoint(position):
                return region
        return None

    def anyAt(self, position: tuple[int, int]) -> bool:
        """Return whether any region contains a point."""
        return self.topmost(position) is not None


def valueTextRect(widget: Any) -> pygame.Rect | None:
    """Return the numeric value-label rectangle for a pygame-menu slider."""
    try:
        surfaces = widget._slider_text_value_surfaces
        positions = widget._slider_text_value_surfaces_pos
        if not surfaces or not positions:
            return None
        x, y = positions[0]
        width, height = surfaces[0].get_size()
        widget_rect = widget.get_rect(to_real_position=True, apply_padding=False)
        return pygame.Rect(widget_rect.x + int(x), widget_rect.y + int(y), width, height)
    except Exception:
        return None


def editorRect(widget: Any, anchor: str, offset: tuple[int, int], size: tuple[int, int]) -> pygame.Rect:
    """Return the inline-editor rectangle for a widget."""
    if anchor == "value":
        anchor_rect = valueTextRect(widget)
        if anchor_rect is None:
            anchor_rect = widget.get_rect(to_real_position=True, apply_padding=False)
        x = anchor_rect.x + offset[0]
        y = anchor_rect.y + offset[1]
    else:
        anchor_rect = widget.get_rect(to_real_position=True, apply_padding=False)
        x = anchor_rect.right + offset[0]
        y = anchor_rect.y + offset[1]
    return pygame.Rect(x, y, size[0], size[1])


def scrollbarThumb(
    track: pygame.Rect,
    content_height: int,
    viewport_height: int,
    scroll_percent: float,
    minimum: int,
) -> pygame.Rect:
    """Return the thumb rectangle for a track and content ratio."""
    if content_height <= viewport_height or viewport_height <= 0:
        return pygame.Rect(track.x, track.y, track.width, track.height)

    ratio = viewport_height / max(content_height, 1)
    thumb_height = max(minimum, int(track.height * ratio))
    thumb_height = min(track.height, thumb_height)
    travel = max(0, track.height - thumb_height)
    top = track.y + int(round(travel * max(0.0, min(1.0, scroll_percent))))
    return pygame.Rect(track.x, top, track.width, thumb_height)


def scrollPercentFromThumb(track: pygame.Rect, thumb: pygame.Rect, mouse_y: int, grab_offset: int) -> float:
    """Return the scroll percentage implied by dragging a thumb."""
    travel = max(1, track.height - thumb.height)
    top = mouse_y - grab_offset - track.y
    return max(0.0, min(1.0, top / travel))
