"""Centered tutorial panels with rich text, scrolling, and collapse animation."""

from __future__ import annotations

import pygame

from ..config import Tutorials
from .animation import easeSigmoid
from .draw import drawArrow
from .hit import scrollPercentFromThumb, scrollbarThumb
from .specs import TutorialSpec
from .text import renderBlock, uiFont
from .theme import (
    UI_BACKGROUND,
    UI_BORDER,
    UI_HEADER_BACKGROUND,
    UI_HEADER_FONT_SIZE,
    UI_HEADER_HEIGHT,
    UI_MARGIN,
    UI_MUTED_TEXT,
    UI_PADDING,
    UI_SCROLLBAR_MIN_THUMB,
    UI_SCROLLBAR_THUMB,
    UI_SCROLLBAR_TRACK,
    UI_SCROLLBAR_WIDTH,
    UI_TEXT,
    UI_TUTORIAL_FONT_SIZE,
)


class Tutorial:
    """One modal tutorial panel driven by a tutorial specification."""

    def __init__(self, spec: TutorialSpec) -> None:
        """Create a closed tutorial panel for one specification."""
        self.spec = spec
        self.active = False
        self.target = 0.0
        self.progress = 0.0
        self._from = 0.0
        self._anim = 1.0
        self.scroll = 0.0
        self._body_surface: pygame.Surface | None = None
        self._body_key: tuple[int, int] | None = None
        self._geometry: tuple[int, int, int, int, int] | None = None
        self._dragging = False
        self._grab_offset = 0

    def open(self) -> None:
        """Show the tutorial and expand it from the current progress."""
        self.active = True
        self._startAnimation(1.0)

    def close(self) -> None:
        """Begin collapsing the tutorial from the current progress."""
        if self.active:
            self._startAnimation(0.0)

    def toggle(self) -> None:
        """Tutorials must be re-opened from the menu once toggled closed."""
        self.close()

    def updateTick(self, step: float) -> None:
        """Advance the collapse sigmoid animation by one UI tick."""
        self._anim = min(1.0, self._anim + step)
        if self._anim >= 1.0:
            self.progress = self.target
        else:
            self.progress = self._from + (self.target - self._from) * easeSigmoid(self._anim)

        if self.progress <= 0.0 and self.target <= 0.0:
            self.active = False
            self.scroll = 0.0

    def _startAnimation(self, target: float) -> None:
        """Retarget the open/close animation from the current progress."""
        self._from = self.progress
        self.target = target
        self._anim = 0.0

    def layout(self, window_size: tuple[int, int], settings: Tutorials) -> None:
        """Compute and cache the panel geometry for the window and settings."""
        window_width, window_height = window_size
        panel_width = max(220, min(settings.width, window_width - 2 * UI_MARGIN))
        panel_max_height = max(80, min(settings.max_height, window_height - 2 * UI_MARGIN))

        body_width = max(80, panel_width - 2 * UI_PADDING - UI_SCROLLBAR_WIDTH)
        body_surface = self._getBodySurface(body_width)
        content_height = body_surface.get_height() + 2 * UI_PADDING
        body_view = max(UI_HEADER_HEIGHT, min(content_height, panel_max_height - UI_HEADER_HEIGHT))
        full_height = UI_HEADER_HEIGHT + body_view

        x = int(round(window_width * settings.center_x - panel_width / 2))
        y = int(round(window_height * settings.center_y - full_height / 2))
        x = max(UI_MARGIN, min(window_width - UI_MARGIN - panel_width, x))
        y = max(UI_MARGIN, min(window_height - UI_MARGIN - full_height, y))

        self._geometry = (x, y, panel_width, body_view, content_height)
        self._body_surface = body_surface
        self.scroll = self._clampScroll(self.scroll)

    def headerRect(self) -> pygame.Rect:
        """Return the clickable header rectangle."""
        x, y, width, _body_view, _content = self._requireGeometry()
        return pygame.Rect(x, y, width, UI_HEADER_HEIGHT)

    def bodyRect(self) -> pygame.Rect:
        """Return the visible body rectangle after the collapse animation."""
        x, y, width, body_view, _content = self._requireGeometry()
        height = int(round(body_view * self.progress))
        return pygame.Rect(x, y + UI_HEADER_HEIGHT, width, height)

    def fullRect(self) -> pygame.Rect:
        """Return the full panel rectangle including the visible body."""
        header = self.headerRect()
        body = self.bodyRect()
        return pygame.Rect(header.x, header.y, header.width, header.height + body.height)

    def contentHeight(self) -> int:
        """Return the full wrapped body height including padding."""
        return self._requireGeometry()[4]

    def bodyViewHeight(self) -> int:
        """Return the maximum body height when fully expanded."""
        return self._requireGeometry()[3]

    def maxScroll(self) -> float:
        """Return the largest legal scroll offset."""
        return float(max(0, self.contentHeight() - self.bodyViewHeight()))

    def hasScrollbar(self) -> bool:
        """Return whether the body overflows its visible area."""
        return self.maxScroll() > 0.0 and self.progress > 0.0

    def scrollTrack(self) -> pygame.Rect:
        """Return the scrollbar track rectangle."""
        body = self.bodyRect()
        return pygame.Rect(
            body.right - UI_PADDING - UI_SCROLLBAR_WIDTH,
            body.y + UI_PADDING,
            UI_SCROLLBAR_WIDTH,
            max(1, body.height - 2 * UI_PADDING),
        )

    def scrollThumb(self) -> pygame.Rect:
        """Return the scrollbar thumb rectangle."""
        track = self.scrollTrack()
        percent = self.scroll / self.maxScroll() if self.maxScroll() > 0 else 0.0
        return scrollbarThumb(track, self.contentHeight(), self.bodyViewHeight(), percent, UI_SCROLLBAR_MIN_THUMB)

    def scrollBy(self, delta: float) -> None:
        """Scroll the body by a pixel delta."""
        self.scroll = self._clampScroll(self.scroll + delta)

    def scrollToPercent(self, percent: float) -> None:
        """Scroll to a normalized position."""
        self.scroll = self._clampScroll(percent * self.maxScroll())

    def beginScrollDrag(self, position: tuple[int, int]) -> bool:
        """Start dragging the thumb when the pointer is on it."""
        thumb = self.scrollThumb()
        if not (self.hasScrollbar() and thumb.collidepoint(position)):
            return False
        self._dragging = True
        self._grab_offset = position[1] - thumb.y
        return True

    def updateScrollDrag(self, position: tuple[int, int]) -> bool:
        """Update scrolling from a thumb drag."""
        if not self._dragging:
            return False
        track = self.scrollTrack()
        percent = scrollPercentFromThumb(track, self.scrollThumb(), position[1], self._grab_offset)
        self.scrollToPercent(percent)
        return True

    def endScrollDrag(self) -> None:
        """End a thumb drag."""
        self._dragging = False

    def contains(self, position: tuple[int, int]) -> bool:
        """Return whether a point lies on the visible panel."""
        return self.active and self.fullRect().collidepoint(position)

    def draw(self, surface: pygame.Surface) -> None:
        """Draw the panel, header, wrapped body, and scrollbar."""
        if not self.active or self.progress <= 0.0:
            return

        header = self.headerRect()
        body = self.bodyRect()
        panel = self.fullRect()

        pygame.draw.rect(surface, UI_BACKGROUND, panel, border_radius=8)
        pygame.draw.rect(surface, UI_HEADER_BACKGROUND, header, border_top_left_radius=8, border_top_right_radius=8)
        pygame.draw.rect(surface, UI_BORDER, panel, width=1, border_radius=8)

        title = uiFont(UI_HEADER_FONT_SIZE).render(self.spec.display_name, True, UI_TEXT)
        surface.blit(title, (header.x + UI_PADDING, header.centery - title.get_height() // 2))

        arrow_center = (header.right - UI_PADDING - 6, header.centery)
        drawArrow(surface, arrow_center, 90.0 * self.progress, UI_MUTED_TEXT)

        if body.height <= 0:
            return

        previous_clip = surface.get_clip()
        surface.set_clip(body)
        pygame.draw.rect(surface, UI_BACKGROUND, body)
        if self._body_surface is not None:
            surface.blit(
                self._body_surface,
                (body.x + UI_PADDING, body.y + UI_PADDING - int(self.scroll)),
            )
        surface.set_clip(previous_clip)

        if self.hasScrollbar():
            track = self.scrollTrack()
            pygame.draw.rect(surface, UI_SCROLLBAR_TRACK, track, border_radius=4)
            pygame.draw.rect(surface, UI_SCROLLBAR_THUMB, self.scrollThumb(), border_radius=4)

    def _clampScroll(self, value: float) -> float:
        """Clamp a scroll offset into the legal range."""
        return max(0.0, min(self.maxScroll(), float(value)))

    def _getBodySurface(self, width: int) -> pygame.Surface:
        """Return the cached wrapped body surface for the requested width."""
        if self._body_surface is not None and self._body_key == (width, UI_TUTORIAL_FONT_SIZE):
            return self._body_surface
        surface = renderBlock(self.spec.contents, width, UI_TUTORIAL_FONT_SIZE, UI_TEXT)
        self._body_key = (width, UI_TUTORIAL_FONT_SIZE)
        self._body_surface = surface
        return surface

    def _requireGeometry(self) -> tuple[int, int, int, int, int]:
        """Return cached layout geometry or raise when unlaid-out."""
        if self._geometry is None:
            raise RuntimeError("tutorial layout has not been computed")
        return self._geometry
