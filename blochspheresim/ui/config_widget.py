"""Config-bound pygame-menu widgets and the inline numeric editor."""

from __future__ import annotations

import math
from typing import Any, Callable

import pygame
import pygame_menu

from ..config import ConfigError
from .config_store import ConfigStore
from .specs import ConfigWidgetSpec
from .text import formatDisplay, plainWidth, uiFont
from .theme import (
    UI_ACCENT,
    UI_EDITOR_BACKGROUND,
    UI_EDITOR_FONT_SIZE,
    UI_EDITOR_PADDING,
    UI_ERROR,
    UI_FONT_SIZE,
    UI_MUTED_TEXT,
    UI_TEXT,
)


def _renderColumns(
    name: str,
    value: str,
    color: Any,
    label_width: int,
    gap: int,
    value_width: int,
) -> pygame.Surface:
    """Render a name and value in fixed, left-aligned columns."""
    font = uiFont(UI_FONT_SIZE)
    surface = pygame.Surface(
        (max(1, label_width + gap + value_width), font.get_height()),
        pygame.SRCALPHA,
    )
    surface.blit(font.render(name, True, color), (0, 0))
    surface.blit(font.render(value, True, color), (label_width + gap, 0))
    return surface


class ConfigWidget:
    """Bind one pygame-menu control to a dotted configuration value."""

    def __init__(
        self,
        spec: ConfigWidgetSpec,
        widget: pygame_menu.widgets.Widget,
    ) -> None:
        """Store the widget, its spec, and its display metadata."""
        self.spec = spec
        self.widget = widget
        self.on_change = spec.on_change
        self.layer = 0
        self.value_label = ""
        self.label_column_width: int | None = None
        self.value_column_width = 0
        self.column_gap = 0
        self.disabled = False
        self.visible = True
        if spec.widget == "RangeSlider":
            self.lower_limit = spec.valid_values[0]
            self.upper_limit = spec.valid_values[-1]
            self._original_lower_limit = self.lower_limit
            self._original_upper_limit = self.upper_limit
            self._is_discrete = spec.dtype == "int"
            self._is_log = spec.scaling == "logarithmic"
            self._log_values = (
                tuple(math.log10(value) for value in spec.valid_values)
                if self._is_discrete and self._is_log
                else ()
            )
        else:
            self.lower_limit = 0.0
            self.upper_limit = 1.0
            self._original_lower_limit = self.lower_limit
            self._original_upper_limit = self.upper_limit
            self._is_discrete = False
            self._is_log = False
            self._log_values = ()

    def configureLayout(self, label_width: int, value_width: int, gap: int) -> None:
        """Set fixed title columns and install the column renderer."""
        self.label_column_width = label_width
        self.value_column_width = value_width
        self.column_gap = gap
        if self.spec.widget == "RangeSlider":
            self.widget._render_string = self._renderTitle

    def _renderTitle(self, _string: str, color: Any) -> pygame.Surface:
        """Render the label and value in fixed, left-aligned columns."""
        if self.disabled:
            color = UI_MUTED_TEXT
        return _renderColumns(
            self.spec.display_name,
            self.value_label,
            color,
            self.label_column_width,
            self.column_gap,
            self.value_column_width,
        )

    def getRect(self) -> pygame.Rect:
        """Return the widget's current screen rectangle."""
        return self.widget.get_rect(to_real_position=True)

    def valueRect(self) -> pygame.Rect | None:
        """Return the numeric value column of the title as a rectangle."""
        if self.spec.widget != "RangeSlider":
            return None

        rect = self.getRect()
        font = uiFont(UI_FONT_SIZE)
        if self.label_column_width is not None:
            padding = self.widget.get_padding() if hasattr(self.widget, "get_padding") else (0, 0, 0, 0)
            return pygame.Rect(
                rect.x + padding[3] + self.label_column_width + self.column_gap,
                rect.y + (rect.height - font.get_height()) // 2,
                self.value_column_width,
                font.get_height(),
            )

        prefix = f"{self.spec.display_name}  "
        prefix_width = font.size(prefix)[0]
        value_width = max(8, font.size(self.value_label)[0])
        return pygame.Rect(
            rect.x + prefix_width,
            rect.y + (rect.height - font.get_height()) // 2,
            value_width,
            font.get_height(),
        )

    def editorRect(self) -> pygame.Rect:
        """Return the inline editor rectangle for this widget."""
        anchor_rect = self.valueRect()
        if anchor_rect is None or self.spec.input_anchor != "value":
            anchor_rect = self.widget.get_rect(to_real_position=True, apply_padding=False)
            x = anchor_rect.right + self.spec.input_offset[0]
        else:
            x = anchor_rect.x + self.spec.input_offset[0]
        y = anchor_rect.y + self.spec.input_offset[1]
        return pygame.Rect(x, y, self.spec.input_size[0], self.spec.input_size[1])

    def setDisabled(self, disabled: bool) -> None:
        """Toggle the disabled appearance, input lock, and clickbox on demand."""
        if self.disabled == disabled:
            return
        self.disabled = disabled
        self.widget.readonly = disabled
        render = getattr(self.widget, "render", None)
        if render is not None:
            render()

    def setVisible(self, visible: bool) -> None:
        """Show or hide the widget in the menu layout."""
        visible = bool(visible)
        if self.visible == visible:
            return
        self.visible = visible
        if visible:
            self.widget.show()
        else:
            self.widget.hide()

    def contains(self, position: tuple[int, int]) -> bool:
        """Return whether a point lies on the visible, enabled widget."""
        if self.disabled or not self.visible:
            return False
        return self.getRect().collidepoint(position)

    def containsValue(self, position: tuple[int, int]) -> bool:
        """Return whether a point lies on the visible, enabled numeric value label."""
        if self.disabled or not self.visible:
            return False
        value_rect = self.valueRect()
        return bool(value_rect and value_rect.collidepoint(position))

    def syncFromStore(self, store: ConfigStore) -> None:
        """Push the current config value into the visible pygame-menu widget."""
        if not self.visible:
            return
        value = store.get(self.spec.config_id)
        if self.spec.widget == "ToggleSwitch":
            self.widget.set_value(1 if bool(value) else 0)
            return

        snapped = self.snapValue(value)
        if snapped != value:
            store.set(self.spec.config_id, snapped)
        self.widget.set_value(self.widgetValue(snapped))
        self.refreshTitle(snapped)

    def widgetValue(self, value: Any) -> float | int:
        """Convert a config value into the slider's internal domain."""
        if self.spec.widget != "RangeSlider":
            return value
        if self._is_discrete:
            return self.discreteIndex(value)
        if self._is_log:
            return math.log10(self.clampValue(float(value)))
        return self.clampValue(float(value))

    def configValue(self, raw_value: float | int) -> Any:
        """Convert a slider's internal value into a config value."""
        if self.spec.widget != "RangeSlider":
            return raw_value
        if self._is_discrete:
            index = max(0, min(len(self.spec.valid_values) - 1, int(round(float(raw_value)))))
            return self.spec.valid_values[index]
        if self._is_log:
            return self.clampValue(10.0 ** float(raw_value))
        return float(raw_value)

    def snapValue(self, value: Any) -> Any:
        """Clamp and snap a config value to the slider's allowed values."""
        if self.spec.widget != "RangeSlider":
            return value
        if self._is_discrete:
            return self.spec.valid_values[self.discreteIndex(value)]
        return self.clampValue(float(value))

    def discreteIndex(self, value: Any) -> int:
        """Return the index of the discrete slider value nearest to a number."""
        values = self.spec.valid_values
        if self._is_log:
            target = math.log10(value) if value > 0 else -math.inf
            return min(
                range(len(values)),
                key=lambda index: abs(self._log_values[index] - target),
            )
        return min(range(len(values)), key=lambda index: abs(values[index] - value))

    def setUpperLimit(self, upper: float) -> None:
        """Replace the slider's live upper bound without changing its lower bound."""
        if self.spec.widget != "RangeSlider":
            return
        if self._is_discrete:
            raise ConfigError("discrete sliders do not support live upper limits")
        self.upper_limit = max(self.lower_limit, float(upper))
        if self.upper_limit <= self.lower_limit:
            lower = self._original_lower_limit
            original_upper = self._original_upper_limit
            if self._is_log:
                self.widget._range_values = (math.log10(lower), math.log10(original_upper))
            else:
                self.widget._range_values = (lower, original_upper)
            self.setDisabled(True)
            return
        if self._is_log:
            self.widget._range_values = (
                math.log10(self.lower_limit),
                math.log10(self.upper_limit),
            )
        else:
            self.widget._range_values = (self.lower_limit, self.upper_limit)
        self.setDisabled(False)

    def clampValue(self, value: float) -> float:
        """Clamp a numeric value into the slider's current effective range."""
        return max(self.lower_limit, min(self.upper_limit, value))

    def refreshTitle(self, value: Any) -> None:
        """Show the current numeric value in the slider title."""
        if self.spec.widget != "RangeSlider":
            return
        self.value_label = formatDisplay(
            value,
            self.spec.dtype,
            self.spec.display,
            3,
        )
        self.widget.set_title(f"{self.spec.display_name}  {self.value_label}")


class Variable(pygame_menu.widgets.Label):
    """Read-only label showing a live formatted value beside its name."""

    def __init__(
        self,
        name: str,
        get_value: Callable[[], int | float],
        format: Callable[[int | float], str],
        max_value: int | float,
    ) -> None:
        """Store the getter and formatter and register the live value hook."""
        super().__init__("")
        self.is_selectable = False
        self.name = name
        self._get_value = get_value
        self._format = format
        self.label_width = plainWidth(name, UI_FONT_SIZE)
        # max_value is the value whose formatted text is widest, not the largest magnitude.
        self.value_width = plainWidth(format(max_value), UI_FONT_SIZE)
        self.column_gap = 0
        self.set_title_generator(self._generateTitle)

    def _generateTitle(self) -> str:
        """Return the latest formatted value from the getter."""
        return self._format(self._get_value())

    def _append_to_menu(self) -> None:
        """Register the live value hook once the widget belongs to a menu."""
        self.set_title_generator(self._generateTitle)

    def configureLayout(self, label_width: int, value_width: int, gap: int) -> None:
        """Set the shared name and value columns and force a redraw."""
        self.label_width = label_width
        self.value_width = value_width
        self.column_gap = gap
        self.render()

    def _render_string(self, _string: str, color: Any) -> pygame.Surface:
        """Render the stored name and current value in the shared columns."""
        return _renderColumns(
            self.name,
            self._title,
            color,
            self.label_width,
            self.column_gap,
            self.value_width,
        )


class InlineEditor:
    """A small editable text field anchored to a config widget."""

    def __init__(self) -> None:
        """Create an inactive editor."""
        self.active = False
        self.rect = pygame.Rect(0, 0, 0, 0)
        self.widget: ConfigWidget | None = None
        self.text = ""
        self.caret = 0
        self.anchor = 0
        self.error = False

    def open(self, widget: ConfigWidget, store: ConfigStore) -> None:
        """Open the editor over a widget with its current numeric value."""
        value = store.get(widget.spec.config_id)
        self.widget = widget
        self.rect = widget.editorRect()
        self.text = formatDisplay(
            value,
            widget.spec.dtype,
            widget.spec.display,
            4,
        )
        self.caret = len(self.text)
        self.anchor = 0
        self.error = False
        self.active = True
        pygame.key.start_text_input()

    def close(self) -> None:
        """Close the editor and stop SDL text input."""
        if not self.active:
            return
        self.active = False
        self.error = False
        self.widget = None
        pygame.key.stop_text_input()

    def handleEvent(self, event: pygame.event.Event, store: ConfigStore) -> str | None:
        """Process one event and return a commit/cancel/outside signal."""
        if event.type == pygame.KEYDOWN:
            return self._handleKeyDown(event, store)
        if event.type == pygame.TEXTINPUT:
            self._insert(event.text)
            return None
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                self._placeCaret(event.pos[0])
                return None
            self.commit(store)
            return "outside" if not self.active else "commit"
        return None

    def commit(self, store: ConfigStore) -> bool:
        """Parse, clamp, and write the text value; keep the editor on error."""
        try:
            value = float(self.text.strip())
        except ValueError:
            self.error = True
            return False

        if not math.isfinite(value):
            self.error = True
            return False

        widget = self.widget
        if widget is None:
            return False

        if widget.spec.widget == "RangeSlider":
            if widget.spec.dtype == "int":
                value = int(widget.snapValue(value))
            elif len(widget.spec.valid_values) == 2:
                value = widget.clampValue(value)

        try:
            store.set(widget.spec.config_id, value)
        except Exception:
            self.error = True
            return False

        widget.syncFromStore(store)
        self.close()
        return True

    def draw(self, surface: pygame.Surface) -> None:
        """Draw the field, its text, selection, and caret."""
        if not self.active:
            return

        border = UI_ERROR if self.error else UI_ACCENT
        pygame.draw.rect(surface, UI_EDITOR_BACKGROUND, self.rect, border_radius=4)
        pygame.draw.rect(surface, border, self.rect, width=1, border_radius=4)

        font = uiFont(UI_EDITOR_FONT_SIZE)
        inner = self.rect.inflate(-2 * UI_EDITOR_PADDING, -0.5 * UI_EDITOR_PADDING)
        text_surface = font.render(self.text, True, UI_TEXT)
        caret_x = font.size(self.text[: self.caret])[0]
        text_width = text_surface.get_width()

        offset = 0
        if caret_x > inner.width:
            offset = caret_x - inner.width + 2
        if text_width < inner.width:
            offset = 0

        previous_clip = surface.get_clip()
        surface.set_clip(inner)

        start, end = self._selection()
        if start != end:
            selection_x = font.size(self.text[:start])[0] - offset
            selection_width = font.size(self.text[start:end])[0]
            highlight = pygame.Rect(inner.x + selection_x, inner.y, selection_width, inner.height)
            pygame.draw.rect(surface, (60, 100, 150, 180), highlight)

        surface.blit(text_surface, (inner.x - offset, inner.y))

        caret_position = inner.x + caret_x - offset
        pygame.draw.line(
            surface,
            UI_ACCENT,
            (caret_position, inner.y),
            (caret_position, inner.bottom),
        )
        surface.set_clip(previous_clip)

    def _handleKeyDown(self, event: pygame.event.Event, store: ConfigStore) -> str | None:
        """Handle editing keys and commit/cancel shortcuts."""
        if event.key == pygame.K_ESCAPE:
            self.close()
            return "cancel"
        if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self.commit(store)
            return "commit" if not self.active else None
        if event.key == pygame.K_BACKSPACE:
            self._deleteSelection()
            if self.caret > 0:
                self.text = self.text[: self.caret - 1] + self.text[self.caret :]
                self.caret -= 1
                self.anchor = self.caret
            self.error = False
            return None
        if event.key == pygame.K_DELETE:
            self._deleteSelection()
            if self.caret < len(self.text):
                self.text = self.text[: self.caret] + self.text[self.caret + 1 :]
                self.anchor = self.caret
            self.error = False
            return None
        if event.key == pygame.K_LEFT:
            self._moveCaret(self.caret - 1)
            return None
        if event.key == pygame.K_RIGHT:
            self._moveCaret(self.caret + 1)
            return None
        if event.key == pygame.K_HOME:
            self._moveCaret(0)
            return None
        if event.key == pygame.K_END:
            self._moveCaret(len(self.text))
            return None

        control = bool(event.mod & pygame.KMOD_CTRL)
        if control and event.key == pygame.K_a:
            self.anchor = 0
            self.caret = len(self.text)
            return None
        if control and event.key == pygame.K_c:
            self._copy()
            return None
        if control and event.key == pygame.K_v:
            self._paste()
            return None
        return None

    def _insert(self, text: str) -> None:
        """Insert typed text, replacing any selection."""
        self._deleteSelection()
        self.text = self.text[: self.caret] + text + self.text[self.caret :]
        self.caret += len(text)
        self.anchor = self.caret
        self.error = False

    def _deleteSelection(self) -> None:
        """Remove the current selection."""
        start, end = self._selection()
        if start == end:
            return
        self.text = self.text[:start] + self.text[end:]
        self.caret = start
        self.anchor = start

    def _selection(self) -> tuple[int, int]:
        """Return the ordered selection bounds."""
        return min(self.anchor, self.caret), max(self.anchor, self.caret)

    def _moveCaret(self, position: int) -> None:
        """Move the caret and clear the selection."""
        self.caret = max(0, min(len(self.text), position))
        self.anchor = self.caret

    def _placeCaret(self, mouse_x: int) -> None:
        """Place the caret at the nearest character boundary."""
        font = uiFont(UI_EDITOR_FONT_SIZE)
        inner_x = self.rect.x + UI_EDITOR_PADDING
        target = mouse_x - inner_x
        best = 0
        for index in range(len(self.text) + 1):
            width = font.size(self.text[:index])[0]
            if width >= target:
                best = index
                break
            best = index
        self._moveCaret(best)

    def _copy(self) -> None:
        """Copy the selected text to the SDL clipboard."""
        start, end = self._selection()
        selected = self.text[start:end] or self.text
        try:
            pygame.scrap.put_text(pygame.SCRAP_TEXT)
        except Exception:
            pass

    def _paste(self) -> None:
        """Paste clipboard text into the editor."""
        try:
            text = pygame.scrap.get_text()
        except Exception:
            text = None
        if not text:
            return
        self._insert(text)
