"""Corner menus and the manager that owns the whole UI overlay."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
import math
from typing import Any, Callable

import pygame
import pygame_menu
from pygame_menu.locals import ALIGN_LEFT, ORIENTATION_VERTICAL

from ..config import ConfigError
from .animation import animationStep, easeSigmoid
from .config_store import ConfigStore
from .config_widget import ConfigWidget, InlineEditor, Variable
from .draw import drawArrow
from .hit import HitMap, scrollPercentFromThumb, scrollbarThumb
from .specs import ConfigWidgetSpec, TutorialSpec, UIMenuSpec
from .upper_bound import UpperBoundRule
from .text import formatDisplay, formatSig, plainWidth, tooltipSurface, uiFont
from .theme import (
    UI_ACCENT,
    UI_BACKGROUND,
    UI_BORDER,
    UI_COLUMN_GAP,
    UI_FONT_SIZE,
    UI_HEADER_BACKGROUND,
    UI_HEADER_FONT_SIZE,
    UI_HEADER_HEIGHT,
    UI_MARGIN,
    UI_MIN_WIDTH,
    UI_MUTED_TEXT,
    UI_PADDING,
    UI_SCROLLBAR_MIN_THUMB,
    UI_SCROLLBAR_THUMB,
    UI_SCROLLBAR_TRACK,
    UI_SCROLLBAR_WIDTH,
    UI_TEXT,
    UI_TOOLTIP_DELAY_TICKS,
    UI_TOOLTIP_MAX_WIDTH,
    UI_TOOLTIP_OFFSET,
    UI_WHEEL_STEP,
)
from .tutorial import Tutorial

_SLIDER_RANGE_MARGIN = (10, 0)
_HEADER_ARROW_SIZE = 6


def _cacheTooltipSurfaces(texts):
    """Cache tooltip surfaces to prevent lag spikes when loading them."""
    for text in texts:
        tooltipSurface(text, UI_TOOLTIP_MAX_WIDTH, UI_FONT_SIZE)


class UIMenu:
    """One collapsible anchored menu with a custom header and scrollbar."""

    def __init__(
            self,
            spec: UIMenuSpec,
            store: ConfigStore,
            widget_specs: list[ConfigWidgetSpec],
            tutorials: list[tuple[TutorialSpec, Callable[[], None]]] | None = None,
            variables: list[Variable] | None = None,
    ) -> None:
        """Build the pygame-menu body and bind its widgets."""
        self.spec = spec
        self.layer = 0
        self._store = store
        self._is_dropdown = spec.layout == "dropdown"
        self.variables = variables or []
        self.collapsed = not spec.expanded
        self.progress = 1.0 if spec.expanded else 0.0
        self.target = 1.0 if spec.expanded else 0.0
        self._open_from = 0.0
        self._open_anim = 1.0
        self.ui_tools: dict[str, ConfigWidget] = {}
        self.header_rect = pygame.Rect(0, 0, 0, 0)
        self.body_rect = pygame.Rect(0, 0, 0, 0)
        self.body_full_height = UI_HEADER_HEIGHT
        self._displayed_full_height = float(UI_HEADER_HEIGHT)
        self._height_from = float(UI_HEADER_HEIGHT)
        self._height_to = float(UI_HEADER_HEIGHT)
        self._height_anim = 1.0
        self._dragging = False
        self._grab_offset = 0
        self._window_size = (1, 1)

        (
            self.width,
            self._label_width,
            self._value_width,
            self._bar_width,
            self._row_width,
        ) = self._computeLayout(widget_specs, tutorials, self.variables)
        self.menu = self._buildMenu(store, widget_specs, tutorials or [], self.variables)

    def toggle(self) -> None:
        """Toggle the collapsed state and animate it from the current height."""
        self.target = 0.0 if self.target > 0.5 else 1.0
        self.collapsed = self.target <= 0.0
        self._open_from = self.progress
        self._open_anim = 0.0
        if self.collapsed:
            scrollarea = self.menu.get_scrollarea()
            scrollarea.scroll_to(ORIENTATION_VERTICAL, 0.0)

    def updateTick(self, step: float) -> None:
        """Advance the open and content-height sigmoid animations by one UI tick."""
        self._open_anim = min(1.0, self._open_anim + step)
        if self._open_anim >= 1.0:
            self.progress = self.target
        else:
            self.progress = self._open_from + (self.target - self._open_from) * easeSigmoid(self._open_anim)

        self._height_anim = min(1.0, self._height_anim + step)
        if self._height_anim >= 1.0:
            self._displayed_full_height = self._height_to
        else:
            self._displayed_full_height = (
                self._height_from
                + (self._height_to - self._height_from) * easeSigmoid(self._height_anim)
            )
        self.collapsed = self.target <= 0.0

    def refreshContentHeight(self, animate: bool = True) -> None:
        """Resize the menu to its visible content and retarget its clipped body height."""
        self.menu.force_surface_update()
        content_height = self.menu.get_height(widget=True) + 2 * UI_PADDING
        target = float(max(UI_HEADER_HEIGHT, min(self.spec.max_height, content_height)))
        scrollarea = self.menu.get_scrollarea()
        percent = scrollarea.get_scroll_value_percentage(ORIENTATION_VERTICAL)
        if scrollarea.get_hidden_height() <= 0 or percent < 0.0:
            percent = 0.0
        self.body_full_height = int(round(target))
        self.menu.resize(self.width, self.body_full_height)
        if animate and self._displayed_full_height != target:
            self._height_from = self._displayed_full_height
            self._height_to = target
            self._height_anim = 0.0
        else:
            self._displayed_full_height = target
            self._height_from = target
            self._height_to = target
            self._height_anim = 1.0
        scrollarea = self.menu.get_scrollarea()
        if scrollarea.get_hidden_height() > 0:
            scrollarea.scroll_to(ORIENTATION_VERTICAL, max(0.0, min(1.0, percent)))
        else:
            scrollarea.scroll_to(ORIENTATION_VERTICAL, 0.0)

    def applyToMenu(self, store: ConfigStore) -> None:
        """Sync every bound widget from the config store."""
        for tool in self.ui_tools.values():
            tool.syncFromStore(store)

    def layout(self, window_size: tuple[int, int]) -> None:
        """Position the header, animated body, and pygame-menu surface."""
        self._window_size = window_size
        if self._is_dropdown:
            self._layoutDropdown(window_size)
            return

        width = self.width
        left = UI_MARGIN
        if "right" in self.spec.anchor:
            left = window_size[0] - UI_MARGIN - width
        elif "middle" in self.spec.anchor:
            left = (window_size[0] - width) // 2

        body_height = int(round(self._displayed_full_height * self.progress))
        if self.spec.anchor.startswith("top"):
            header = pygame.Rect(left, UI_MARGIN, width, UI_HEADER_HEIGHT)
            self.body_rect = pygame.Rect(left, header.bottom, width, body_height)
            menu_top = header.bottom
        else:
            header = pygame.Rect(left, window_size[1] - UI_MARGIN - UI_HEADER_HEIGHT, width, UI_HEADER_HEIGHT)
            self.body_rect = pygame.Rect(left, header.top - body_height, width, body_height)
            menu_top = header.top - self.body_full_height

        self.header_rect = header
        self.menu.set_absolute_position(left, menu_top)

    def _layoutDropdown(self, window_size: tuple[int, int]) -> None:
        """Place a right-middle tab and grow its body leftward."""
        title_width = plainWidth(self.spec.display_name, UI_HEADER_FONT_SIZE)
        header_width = UI_HEADER_HEIGHT
        header_height = title_width + 3 * UI_PADDING + 2 * _HEADER_ARROW_SIZE
        header_left = window_size[0] - UI_MARGIN - header_width
        header_top = (window_size[1] - header_height) // 2
        header = pygame.Rect(header_left, header_top, header_width, header_height)

        body_width = int(round(self.width * self.progress))
        body_height = self.body_full_height
        body_top = header.centery - body_height // 2
        min_top = UI_MARGIN
        max_top = window_size[1] - UI_MARGIN - body_height
        if max_top >= min_top:
            body_top = max(min_top, min(max_top, body_top))

        self.header_rect = header
        self.body_rect = pygame.Rect(
            header.left - body_width,
            body_top,
            body_width,
            body_height,
        )
        self.menu.set_absolute_position(header.left - self.width, body_top)

    def draw(self, surface: pygame.Surface) -> None:
        """Draw the custom header, clipped menu body, and scrollbar."""
        pygame.draw.rect(surface, UI_HEADER_BACKGROUND, self.header_rect, border_radius=6)
        pygame.draw.rect(surface, UI_BORDER, self.header_rect, width=1, border_radius=6)

        if self._is_dropdown:
            self._drawDropdownHeader(surface)
        else:
            title = uiFont(UI_HEADER_FONT_SIZE).render(self.spec.display_name, True, UI_TEXT)
            surface.blit(
                title,
                (
                    self.header_rect.x + UI_PADDING,
                    self.header_rect.centery - title.get_height() // 2,
                ),
            )
            arrow_center = (self.header_rect.right - UI_PADDING - _HEADER_ARROW_SIZE, self.header_rect.centery)
            drawArrow(surface, arrow_center, 90.0 * self.progress, UI_MUTED_TEXT)

        if self.body_rect.width > 0 and self.body_rect.height > 0:
            previous_clip = surface.get_clip()
            surface.set_clip(self.body_rect)
            pygame.draw.rect(surface, UI_BACKGROUND, self.body_rect)
            self.menu.draw(surface)
            for tool in self.ui_tools.values():
                if not tool.disabled or not tool.visible:
                    continue
                rect = tool.getRect().clip(self.body_rect)
                if rect.width <= 0 or rect.height <= 0:
                    continue
                fade = pygame.Surface(rect.size, pygame.SRCALPHA)
                fade.fill((*UI_BACKGROUND[:3], 150))
                surface.blit(fade, rect.topleft)
            surface.set_clip(previous_clip)

            if self.hasScrollbar():
                track = self.scrollTrack()
                pygame.draw.rect(surface, UI_SCROLLBAR_TRACK, track, border_radius=4)
                pygame.draw.rect(surface, UI_SCROLLBAR_THUMB, self.scrollThumb(), border_radius=4)

            pygame.draw.rect(surface, UI_BORDER, self.body_rect, width=1, border_radius=6)

    def _drawDropdownHeader(self, surface: pygame.Surface) -> None:
        """Draw the vertical tab with a clockwise-rotated title and arrow."""
        title = uiFont(UI_HEADER_FONT_SIZE).render(self.spec.display_name, True, UI_TEXT)
        rotated = pygame.transform.rotate(title, -90)
        surface.blit(
            rotated,
            (
                self.header_rect.centerx - rotated.get_width() // 2,
                self.header_rect.top + UI_PADDING,
            ),
        )
        arrow_center = (
            self.header_rect.centerx,
            self.header_rect.bottom - UI_PADDING - _HEADER_ARROW_SIZE,
        )
        drawArrow(
            surface,
            arrow_center,
            90.0 + 90.0 * self.progress,
            UI_MUTED_TEXT,
            size=_HEADER_ARROW_SIZE,
        )

    def hasScrollbar(self) -> bool:
        """Return whether the menu content overflows the visible body."""
        scrollarea = self.menu.get_scrollarea()
        return scrollarea.get_hidden_height() > 0 and self.progress > 0.0

    def scrollTrack(self) -> pygame.Rect:
        """Return the custom scrollbar track rectangle."""
        return pygame.Rect(
            self.body_rect.right - UI_SCROLLBAR_WIDTH - 2,
            self.body_rect.y + 2,
            UI_SCROLLBAR_WIDTH,
            max(1, self.body_rect.height - 4),
        )

    def scrollThumb(self) -> pygame.Rect:
        """Return the custom scrollbar thumb rectangle."""
        scrollarea = self.menu.get_scrollarea()
        world = max(1, scrollarea.get_world_rect().height)
        view = max(1, scrollarea.get_view_rect().height)
        percent = scrollarea.get_scroll_value_percentage(ORIENTATION_VERTICAL)
        if percent < 0.0:
            percent = 0.0
        return scrollbarThumb(self.scrollTrack(), world, view, percent, UI_SCROLLBAR_MIN_THUMB)

    def beginScrollDrag(self, position: tuple[int, int]) -> bool:
        """Start dragging the scrollbar thumb when the pointer is on it."""
        thumb = self.scrollThumb()
        if not (self.hasScrollbar() and thumb.collidepoint(position)):
            return False
        self._dragging = True
        self._grab_offset = position[1] - thumb.y
        return True

    def updateScrollDrag(self, position: tuple[int, int]) -> bool:
        """Scroll the pygame-menu body from a thumb drag."""
        if not self._dragging:
            return False
        track = self.scrollTrack()
        percent = scrollPercentFromThumb(track, self.scrollThumb(), position[1], self._grab_offset)
        self.menu.get_scrollarea().scroll_to(ORIENTATION_VERTICAL, percent)
        return True

    def endScrollDrag(self) -> None:
        """End a thumb drag."""
        self._dragging = False

    def widgetAt(self, position: tuple[int, int]) -> ConfigWidget | None:
        """Return the first bound widget containing a point."""
        if self.body_rect.collidepoint(position):
            for tool in self.ui_tools.values():
                if tool.contains(position):
                    return tool
        return None

    def _computeLayout(
            self,
            widget_specs: list[ConfigWidgetSpec],
            tutorials: list[tuple[TutorialSpec, Callable[[], None]]] | None,
            variables: list[Variable],
    ) -> tuple[int, int, int, int, int]:
        """Return menu width plus shared label, value, bar, and row widths."""
        widths = [plainWidth(self.spec.display_name, UI_HEADER_FONT_SIZE) + 60]
        for spec in widget_specs:
            widths.append(plainWidth(spec.display_name, UI_FONT_SIZE) + 60)
        for spec, _callback in tutorials or []:
            widths.append(plainWidth(spec.display_name, UI_FONT_SIZE) + 60)
        old_width = max(UI_MIN_WIDTH, max(widths))

        sliders = [spec for spec in widget_specs if spec.widget == "RangeSlider"]
        variable_label_width = max((var.label_width for var in variables), default=0)
        variable_value_width = max((var.value_width for var in variables), default=0)
        if not sliders:
            if not variables:
                return old_width, 0, 0, 0, 0
            row_width = variable_label_width + UI_COLUMN_GAP + variable_value_width
            compact_width = row_width + 2 * UI_PADDING
            width = compact_width if self._is_dropdown else max(old_width, compact_width)
            return width, variable_label_width, variable_value_width, 0, row_width

        label_width = max(
            max(plainWidth(spec.display_name, UI_FONT_SIZE) for spec in sliders),
            variable_label_width,
        )
        value_width = max(
            max(self._maxValueWidth(spec) for spec in sliders),
            variable_value_width,
        )
        bar_width = max(
            max(100, old_width - 2 * UI_PADDING - plainWidth(spec.display_name, UI_FONT_SIZE) - 90)
            for spec in sliders
        )
        row_width = label_width + UI_COLUMN_GAP + value_width + _SLIDER_RANGE_MARGIN[0] + bar_width
        compact_width = row_width + 2 * UI_PADDING
        width = compact_width if self._is_dropdown else max(old_width, compact_width)
        return width, label_width, value_width, bar_width, row_width

    def _maxValueWidth(self, spec: ConfigWidgetSpec) -> int:
        """Return the widest formatted title value a slider can show."""
        values = spec.valid_values if len(spec.valid_values) <= 2 else (
            spec.valid_values[0],
            spec.valid_values[-1],
        )
        return max(
            plainWidth(formatDisplay(value, spec.dtype, spec.display, 3), UI_FONT_SIZE)
            for value in values
        )

    def _buildMenu(
            self,
            store: ConfigStore,
            widget_specs: list[ConfigWidgetSpec],
            tutorials: list[tuple[TutorialSpec, Callable[[], None]]],
            variables: list[Variable],
    ) -> pygame_menu.Menu:
        """Create and populate the pygame-menu body."""
        theme = pygame_menu.themes.THEME_DARK.copy()
        theme.title = False
        theme.title_updates_pygame_display = False
        theme.background_color = UI_BACKGROUND
        theme.widget_font = uiFont(UI_FONT_SIZE)
        theme.title_font = uiFont(UI_HEADER_FONT_SIZE)
        theme.widget_font_size = UI_FONT_SIZE
        theme.title_font_size = UI_HEADER_FONT_SIZE
        theme.widget_font_color = UI_TEXT
        theme.selection_color = UI_ACCENT
        theme.scrollbar_color = UI_SCROLLBAR_TRACK
        theme.scrollbar_slider_color = UI_SCROLLBAR_TRACK
        theme.scrollbar_slider_hover_color = UI_SCROLLBAR_TRACK
        theme.scrollbar_thick = UI_SCROLLBAR_WIDTH
        theme.widget_alignment = ALIGN_LEFT

        menu = pygame_menu.Menu(
            "",
            self.width,
            self.spec.max_height,
            theme=theme,
            center_content=True,
            overflow=(False, False),
            position=(0, 0, False),
            keyboard_enabled=False,
            joystick_enabled=False,
            mouse_motion_selection=False,
            touchscreen=False,
        )

        for spec in widget_specs:
            tool = self._addConfigWidget(menu, spec, store)
            self.ui_tools[tool.spec.config_id] = tool

        for spec, callback in tutorials:
            menu.add.button(spec.display_name, callback)

        for variable in variables:
            menu.add.generic_widget(variable, configure_defaults=True)
            variable.configureLayout(self._label_width, self._value_width, UI_COLUMN_GAP)

        content_height = menu.get_height(widget=True) + 2 * UI_PADDING
        self.body_full_height = max(UI_HEADER_HEIGHT, min(self.spec.max_height, content_height))
        self._displayed_full_height = float(self.body_full_height)
        self._height_from = float(self.body_full_height)
        self._height_to = float(self.body_full_height)
        self._height_anim = 1.0
        menu.resize(self.width, self.body_full_height)
        return menu

    def _addConfigWidget(
            self,
            menu: pygame_menu.Menu,
            spec: ConfigWidgetSpec,
            store: ConfigStore,
    ) -> ConfigWidget:
        """Create one slider or toggle and wrap it in a ConfigWidget."""
        value = store.get(spec.config_id)
        title_width = plainWidth(spec.display_name, UI_FONT_SIZE)
        if spec.widget == "ToggleSwitch":
            if self._row_width > 0:
                switch_width = max(80, self._row_width - title_width - UI_COLUMN_GAP)
                switch_options = {
                    "width": switch_width,
                    "switch_margin": (UI_COLUMN_GAP, 0),
                }
            else:
                switch_options = {
                    "width": max(80, self.width - 2 * UI_PADDING - title_width - 110),
                }
            widget = menu.add.toggle_switch(
                spec.display_name,
                1 if bool(value) else 0,
                state_values=(False, True),
                state_text=spec.state_texts,
                onchange=partial(self._onWidgetChange, spec.config_id, spec.on_change),
                **switch_options,
            )
        else:
            if spec.dtype == "int":
                count = len(spec.valid_values)
                range_values = tuple(range(count)) if count > 2 else (0, 1)
                current = 0
                step = 1
            else:
                lower = float(spec.valid_values[0])
                upper = float(spec.valid_values[-1])
                if spec.scaling == "logarithmic":
                    lower, upper = math.log10(lower), math.log10(upper)
                    current = math.log10(
                        max(
                            float(spec.valid_values[0]),
                            min(float(spec.valid_values[-1]), float(value)),
                        )
                    )
                else:
                    current = max(lower, min(upper, float(value)))
                range_values = (lower, upper)
                step = spec.step if spec.step is not None else (upper - lower) / 100.0
            widget = menu.add.range_slider(
                "",
                current,
                range_values,
                increment=step,
                range_text_value_enabled=False,
                slider_text_value_enabled=False,
                range_margin=_SLIDER_RANGE_MARGIN,
                onchange=partial(self._onWidgetChange, spec.config_id, spec.on_change),
                width=self._bar_width,
            )
        tool = ConfigWidget(spec, widget)
        if spec.widget == "RangeSlider":
            tool.configureLayout(self._label_width, self._value_width, UI_COLUMN_GAP)
        tool.syncFromStore(store)
        return tool

    def _onWidgetChange(self, config_id: str, on_change: Callable[[], None], value: Any) -> None:
        """Write a widget change into the shared config store."""
        tool = self.ui_tools.get(config_id)
        if tool is not None:
            value = tool.configValue(value)
        self._store.set(config_id, value)
        if tool is not None:
            tool.refreshTitle(self._store.get(config_id))
        if on_change is not None:
            on_change()


class UIManager:
    """Own the five menus, tutorials, inline editor, tooltip, and hit map."""

    def __init__(
            self,
            store: ConfigStore,
            window_size: tuple[int, int],
            variables: list[Variable] | None = None,
    ) -> None:
        """Create the UI overlay and build its surface."""
        from .specs import loadInteractiveConfigs, loadTutorials, UI_MENUS

        self.store = store
        self.window_size = window_size
        self.surface = pygame.Surface(window_size, pygame.SRCALPHA)
        self._dirty = True
        self._accumulator = 0.0
        self._pending_events: list[pygame.event.Event] = []
        self._pointer = (0, 0)
        self._mouse_down = False
        self._hover_widget: ConfigWidget | None = None
        self._hover_ticks = 0
        self._tooltip_text = ""
        self.hit_map = HitMap()
        self.editor = InlineEditor()

        widget_specs = loadInteractiveConfigs(store)
        tutorial_specs = loadTutorials()
        self.tutorials = [Tutorial(spec) for spec in tutorial_specs]
        self.active_tutorial: Tutorial | None = None
        self._bound_rules: dict[str, UpperBoundRule] = {}
        self._bound_rules_by_source: dict[str, list[tuple[str, UpperBoundRule]]] = {}
        self._bound_warnings: set[str] = set()
        for spec in widget_specs:
            if spec.upper_bound is None:
                continue
            self._bound_rules[spec.config_id] = spec.upper_bound
            for dependency in spec.upper_bound.dependencies:
                self._bound_rules_by_source.setdefault(dependency, []).append(
                    (spec.config_id, spec.upper_bound)
                )
        callbacks = {
            source: partial(self._refreshUpperBounds, source)
            for source in self._bound_rules_by_source
        }
        callbacks["physics.relaxation"] = self._onRelaxationChange
        widget_specs = [
            replace(spec, on_change=callbacks.get(spec.config_id))
            if spec.config_id in callbacks
            else spec
            for spec in widget_specs
        ]

        self.menus: dict[str, UIMenu] = {}
        tutorial_actions = [
            (spec, partial(self.openTutorial, index))
            for index, spec in enumerate(tutorial_specs)
        ]
        for menu_spec in UI_MENUS:
            specs = [spec for spec in widget_specs if spec.menu == menu_spec.name]
            actions = tutorial_actions if menu_spec.name == "tutorials" else None
            menu_variables = variables if menu_spec.name == "state" else None
            menu = UIMenu(
                menu_spec,
                store,
                specs,
                actions,
                menu_variables,
            )
            self.menus[menu_spec.name] = menu
        self.field_arrow_bounds = self._readFieldArrowBounds()
        _cacheTooltipSurfaces(spec.description for spec in widget_specs)
        self._saved_t1 = 1.0
        self._saved_t2 = 1.0
        self._initializeRelaxation()
        self._refreshUpperBounds()

        self._layout()
        self._updateTick()

    def _relaxationTools(self) -> tuple[ConfigWidget, ConfigWidget] | None:
        """Return the T1 and T2 tools when relaxation controls are present."""
        menu = self.menus.get("physics")
        if menu is None:
            return None
        t1 = menu.ui_tools.get("physics.t1")
        t2 = menu.ui_tools.get("physics.t2")
        if t1 is None or t2 is None:
            return None
        return t1, t2

    def _initializeRelaxation(self) -> None:
        """Seed saved T1/T2 values and apply the initial relaxation state without animation."""
        tools = self._relaxationTools()
        if tools is None:
            return
        self._saved_t1 = float(self.store.get("physics.t1"))
        self._saved_t2 = float(self.store.get("physics.t2"))
        if bool(self.store.get("physics.relaxation")):
            return
        t1_tool, t2_tool = tools
        self.store.set("physics.t1", math.inf)
        self.store.set("physics.t2", math.inf)
        t1_tool.setVisible(False)
        t2_tool.setVisible(False)
        self.menus["physics"].refreshContentHeight(animate=False)

    def _onRelaxationChange(self) -> None:
        """Show or hide T1/T2 and switch the runtime times when Relaxation toggles."""
        tools = self._relaxationTools()
        if tools is None:
            return
        t1_tool, t2_tool = tools
        enabled = bool(self.store.get("physics.relaxation"))
        if not enabled:
            t1_value = float(self.store.get("physics.t1"))
            t2_value = float(self.store.get("physics.t2"))
            if math.isfinite(t1_value):
                self._saved_t1 = t1_value
            if math.isfinite(t2_value):
                self._saved_t2 = t2_value
            self.store.set("physics.t1", math.inf)
            self.store.set("physics.t2", math.inf)
            if (
                    self.editor.active
                    and self.editor.widget in (t1_tool, t2_tool)
            ):
                self.editor.close()
            t1_tool.setVisible(False)
            t2_tool.setVisible(False)
            self.menus["physics"].refreshContentHeight(animate=True)
            self._refreshUpperBounds()
        else:
            self.store.set("physics.t1", self._saved_t1)
            self.store.set("physics.t2", self._saved_t2)
            t1_tool.setVisible(True)
            t2_tool.setVisible(True)
            self.menus["physics"].refreshContentHeight(animate=True)
            t1_tool.syncFromStore(self.store)
            t2_tool.syncFromStore(self.store)
            self._refreshUpperBounds()
        self._dirty = True

    def _readFieldArrowBounds(self) -> tuple[float, float]:
        """Return the static upper `b_z` and `b_1` bounds from the widget specs."""
        tools = self.menus["physics"].ui_tools
        return (
            float(tools["physics.b_z"].spec.valid_values[-1]),
            float(tools["physics.b_1"].spec.valid_values[-1]),
        )

    def _refreshUpperBounds(self, source_id: str | None = None) -> None:
        """Re-evaluate dynamic upper bounds to a fixed point after a source change."""
        if not self._bound_rules:
            return
        limit = len(self._bound_rules) + 1
        for _ in range(limit):
            changed = False
            for target_id, rule in self._bound_rules.items():
                upper = self._evaluateUpperBound(target_id, rule)
                if upper is None:
                    continue
                tool = self._findTool(target_id)
                if tool is None:
                    continue
                old_upper = tool.upper_limit
                old_value = self.store.get(target_id)
                self.setLimit(target_id, upper)
                if tool.upper_limit != old_upper or self.store.get(target_id) != old_value:
                    changed = True
            if not changed:
                break
        editor = getattr(self, "editor", None)
        if (
                editor is not None
                and editor.active
                and editor.widget is not None
                and (editor.widget.disabled or not editor.widget.visible)
        ):
            editor.close()
            self._dirty = True

    def _evaluateUpperBound(self, target_id: str, rule: UpperBoundRule) -> float | None:
        """Evaluate one bound rule, warning once and returning None on runtime failure."""
        try:
            values = {
                dependency: float(self.store.get(dependency))
                for dependency in rule.dependencies
            }
            upper = float(rule.compute(values))
            if math.isnan(upper) or upper == -math.inf:
                raise ConfigError(f"non-finite value {upper!r}")
            return upper
        except (ArithmeticError, ValueError, ConfigError) as error:
            key = f"{target_id}: {rule.expression}"
            if key not in self._bound_warnings:
                self._bound_warnings.add(key)
                print(f"upper-bound for {target_id} failed, keeping previous bound: {error}")
            return None

    def _findTool(self, config_id: str) -> ConfigWidget | None:
        """Return the widget tool bound to a config ID, if built."""
        section = config_id.split(".", 1)[0]
        menu = self.menus.get(section)
        return menu.ui_tools.get(config_id) if menu is not None else None

    def _notifyConfigChange(self, config_id: str) -> None:
        """Run the callback attached to one widget after its value changed."""
        tool = self._findTool(config_id)
        if tool is not None and tool.on_change is not None:
            tool.on_change()

    def setLimit(self, config_id: str, upper: float) -> None:
        """Update one slider's live upper bound and clamp its value immediately."""
        tool = self._findTool(config_id)
        if (
                tool is None
                or tool.spec.widget != "RangeSlider"
                or tool.spec.dtype == "int"
                or len(tool.spec.valid_values) != 2
        ):
            raise ConfigError(f"unknown continuous slider config '{config_id}'")
        upper = min(float(tool.spec.valid_values[-1]), float(upper))
        tool.setUpperLimit(upper)
        current = float(self.store.get(config_id))
        if math.isfinite(current) and current > tool.upper_limit:
            self.store.set(config_id, tool.upper_limit)
        tool.syncFromStore(self.store)
        self._dirty = True

    def openTutorial(self, index: int) -> None:
        """Open one tutorial, closing any other."""
        if not (0 <= index < len(self.tutorials)):
            return
        tutorial = self.tutorials[index]
        if tutorial is self.active_tutorial and tutorial.target > 0.5:
            tutorial.close()
            return
        if self.active_tutorial is not None and self.active_tutorial is not tutorial:
            self.active_tutorial.close()
        self.active_tutorial = tutorial
        tutorial.open()

    def closeTutorial(self) -> bool:
        """Close the active tutorial and return whether one was open."""
        if self.active_tutorial is None or not self.active_tutorial.active:
            return False
        self.active_tutorial.close()
        return True

    def consumeDirty(self) -> bool:
        """Return whether the surface needs uploading, clearing the flag."""
        dirty = self._dirty
        self._dirty = False
        return dirty

    def resize(self, size: tuple[int, int]) -> None:
        """Resize the UI surface and relayout the menus."""
        self.window_size = size
        self.surface = pygame.Surface(size, pygame.SRCALPHA)
        self._layout()
        self._updateTick()

    def processEvents(self, events: list[pygame.event.Event]) -> tuple[list[pygame.event.Event], bool]:
        """Consume UI events and return the events left for the simulation."""
        remaining: list[pygame.event.Event] = []
        for event in events:
            if event.type in {pygame.QUIT, pygame.VIDEORESIZE, pygame.WINDOWRESIZED, pygame.WINDOWCLOSE}:
                remaining.append(event)
                continue

            if self.editor.active:
                edited_id = (
                    self.editor.widget.spec.config_id
                    if self.editor.widget is not None
                    else ""
                )
                signal = self.editor.handleEvent(event, self.store)
                if not self.editor.active:
                    self._dirty = True
                    if edited_id and signal != "cancel":
                        self._notifyConfigChange(edited_id)
                continue

            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                if self.closeTutorial():
                    self._dirty = True
                    continue
                remaining.append(event)
                continue

            if event.type == pygame.MOUSEMOTION:
                self._pointer = event.pos
                self._resetTooltip()
                self._pending_events.append(event)
                if self._updateScrollDrags(event.pos) or self.hit_map.anyAt(event.pos):
                    continue
                remaining.append(event)
                continue

            if event.type == pygame.MOUSEBUTTONUP:
                self._pointer = event.pos
                self._mouse_down = False
                self._endScrollDrags()
                self._resetTooltip()
                self._pending_events.append(event)
                if self.hit_map.anyAt(event.pos):
                    continue
                remaining.append(event)
                continue

            if event.type == pygame.MOUSEBUTTONDOWN:
                self._pointer = event.pos
                self._mouse_down = True
                self._resetTooltip()
                if event.button == 1 and self._handleValueClick(event.pos):
                    continue
                if event.button == 1 and self._handleHeaderClick(event.pos):
                    continue
                if event.button == 1 and self._beginScrollDrag(event.pos):
                    continue
                if self.hit_map.anyAt(event.pos):
                    self._pending_events.append(event)
                    continue
                remaining.append(event)
                continue

            if event.type == pygame.MOUSEWHEEL:
                self._resetTooltip()
                if self._handleTutorialWheel(event):
                    continue
                if self.hit_map.anyAt(self._pointer):
                    self._pending_events.append(event)
                    continue
                remaining.append(event)
                continue

            if (event.type == pygame.KEYDOWN) or (event.type == pygame.KEYUP):
                self._resetTooltip()
                if self.hit_map.anyAt(self._pointer):
                    continue
                remaining.append(event)
                continue

            remaining.append(event)

        consumed = len(events) != len(remaining)
        return remaining, consumed

    def tick(self, dt_real: float) -> None:
        """Advance the UI at its half-frame-rate cadence."""
        fps = max(1, self.store.config.bloch_visuals.max_frame_rate)
        interval = 1.0 / max(1, fps // 2)
        self._accumulator += dt_real
        if self._accumulator < interval:
            return
        self._accumulator %= interval
        self._updateTick(animationStep(max(1, fps // 2)))

    def drawTooltip(self, surface: pygame.Surface) -> None:
        """Draw the tooltip above every other UI layer."""
        if not self._tooltip_text:
            return
        panel = tooltipSurface(self._tooltip_text, UI_TOOLTIP_MAX_WIDTH, UI_FONT_SIZE)
        width, height = surface.get_size()
        x = min(max(0, self._pointer[0] + UI_TOOLTIP_OFFSET), max(0, width - panel.get_width()))
        y = min(max(0, self._pointer[1] + UI_TOOLTIP_OFFSET), max(0, height - panel.get_height()))
        surface.blit(panel, (x, y))

    def _updateTick(self, step: float = 0.0) -> None:
        """Flush buffered events, animate, rebuild hit regions, and redraw."""
        events = self._pending_events
        self._pending_events = []

        for menu in self.menus.values():
            menu.updateTick(step)
            if menu.progress > 0.0:
                menu.menu.update(events)

        for tutorial in self.tutorials:
            tutorial.updateTick(step)

        for tutorial in self.tutorials:
            tutorial.layout(self.window_size, self.store.config.tutorials)

        self._layout()
        self._updateTooltip()
        self._rebuildHitMap()
        self._redraw()

    def _layout(self) -> None:
        """Layout every menu and tutorial for the current window size."""
        for menu in self.menus.values():
            menu.layout(self.window_size)
        for tutorial in self.tutorials:
            tutorial.layout(self.window_size, self.store.config.tutorials)

    def _redraw(self) -> None:
        """Render the complete UI into the cached overlay surface."""
        self.surface.fill((0, 0, 0, 0))
        for menu in self.menus.values():
            menu.draw(self.surface)
        if self.active_tutorial is not None:
            self.active_tutorial.draw(self.surface)
        self.editor.draw(self.surface)
        self.drawTooltip(self.surface)
        self._dirty = True

    def _rebuildHitMap(self) -> None:
        """Rebuild the screen-space hit regions for the next frame."""
        self.hit_map.clear()

        for menu in self.menus.values():
            self.hit_map.add(menu.header_rect, 0, "menu-header", menu)
            if menu.progress <= 0.0 or menu.body_rect.width <= 0 or menu.body_rect.height <= 0:
                continue
            self.hit_map.add(menu.body_rect, 0, "menu-body", menu)
            for tool in menu.ui_tools.values():
                if not tool.visible:
                    continue
                rect = tool.getRect().clip(menu.body_rect)
                if rect.width <= 0 or rect.height <= 0:
                    continue
                self.hit_map.add(rect, 0, "widget", tool)
            if menu.hasScrollbar():
                self.hit_map.add(menu.scrollTrack(), 0, "menu-scrollbar", menu)
                self.hit_map.add(menu.scrollThumb(), 0, "menu-scrollbar-thumb", menu)

        if self.active_tutorial is not None and self.active_tutorial.active:
            tutorial = self.active_tutorial
            self.hit_map.add(tutorial.headerRect(), 2, "tutorial-header", tutorial)
            if tutorial.bodyRect().height > 0:
                self.hit_map.add(tutorial.bodyRect(), 2, "tutorial-body", tutorial)
            if tutorial.hasScrollbar():
                self.hit_map.add(tutorial.scrollTrack(), 2, "tutorial-scrollbar", tutorial)

        if self.editor.active:
            self.hit_map.add(self.editor.rect, 1, "editor", self.editor)

    def _updateTooltip(self) -> None:
        """Advance the hover timer and select the tooltip text."""
        if self.editor.active or self.active_tutorial is not None:
            self._hover_widget = None
            self._hover_ticks = 0
            self._tooltip_text = ""
            return

        hovered: ConfigWidget | None = None
        for menu in self.menus.values():
            widget = menu.widgetAt(self._pointer)
            if widget is not None:
                hovered = widget
                break

        if hovered is None or hovered is not self._hover_widget:
            self._hover_widget = hovered
            self._hover_ticks = 0
        elif not self._mouse_down:
            self._hover_ticks += 1

        if (
                self._hover_widget is not None
                and not self._mouse_down
                and self._hover_ticks >= UI_TOOLTIP_DELAY_TICKS
                and self._hover_widget.spec.description
        ):
            self._tooltip_text = self._hover_widget.spec.description
        else:
            self._tooltip_text = ""

    def _resetTooltip(self) -> None:
        """Hide the tooltip and restart the hover delay."""
        self._tooltip_text = ""
        self._hover_ticks = 0

    def _handleValueClick(self, position: tuple[int, int]) -> bool:
        """Open the inline editor when a numeric value label is clicked."""
        for menu in self.menus.values():
            if menu.progress <= 0.0 or not menu.body_rect.collidepoint(position):
                continue
            for tool in menu.ui_tools.values():
                if (
                    not tool.disabled
                    and tool.spec.widget == "RangeSlider"
                    and tool.containsValue(position)
                ):
                    self.editor.open(tool, self.store)
                    self._dirty = True
                    return True
        return False

    def _handleHeaderClick(self, position: tuple[int, int]) -> bool:
        """Toggle a menu or tutorial when its header is clicked."""
        for menu in self.menus.values():
            if menu.header_rect.collidepoint(position):
                menu.toggle()
                self._dirty = True
                return True
        if self.active_tutorial is not None and self.active_tutorial.headerRect().collidepoint(position):
            self.active_tutorial.toggle()
            self._dirty = True
            return True
        return False

    def _beginScrollDrag(self, position: tuple[int, int]) -> bool:
        """Start a menu or tutorial scrollbar drag."""
        for menu in self.menus.values():
            if menu.beginScrollDrag(position):
                return True
        if self.active_tutorial is not None and self.active_tutorial.beginScrollDrag(position):
            return True
        return False

    def _updateScrollDrags(self, position: tuple[int, int]) -> bool:
        """Update any active scrollbar drag."""
        for menu in self.menus.values():
            if menu.updateScrollDrag(position):
                return True
        if self.active_tutorial is not None and self.active_tutorial.updateScrollDrag(position):
            return True
        return False

    def _endScrollDrags(self) -> None:
        """End every active scrollbar drag."""
        for menu in self.menus.values():
            menu.endScrollDrag()
        if self.active_tutorial is not None:
            self.active_tutorial.endScrollDrag()

    def _handleTutorialWheel(self, event: pygame.event.Event) -> bool:
        """Scroll an open tutorial when the pointer is over its body."""
        tutorial = self.active_tutorial
        if tutorial is None or not tutorial.active:
            return False
        if not tutorial.bodyRect().collidepoint(self._pointer):
            return False
        tutorial.scrollBy(-event.y * UI_WHEEL_STEP)
        return True
