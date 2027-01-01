"""Tests for read-only live variable widgets and the State menu."""

from __future__ import annotations

from dataclasses import replace
import math
import os
import unittest
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

from blochspheresim.app import App, _sphericalCoordinates
from blochspheresim.config import buildConfig
from blochspheresim.ui.config_store import ConfigStore
from blochspheresim.ui.config_widget import Variable
from blochspheresim.ui.menu import UIMenu, UIManager
from blochspheresim.ui.specs import UIMenuSpec
from blochspheresim.ui.text import formatDec, plainWidth
from blochspheresim.ui.theme import (
    UI_COLUMN_GAP,
    UI_FONT_SIZE,
    UI_HEADER_HEIGHT,
    UI_MARGIN,
    UI_MIN_WIDTH,
    UI_PADDING,
)


def _format(value: int | float) -> str:
    """Format a value with the same precision used by the State menu."""
    return formatDec(float(value), 3)


class VariableUITest(unittest.TestCase):
    """Live values, shared columns, and right-middle dropdown placement."""

    @classmethod
    def setUpClass(cls) -> None:
        """Create a headless pygame display for pygame-menu."""
        pygame.init()
        if pygame.display.get_surface() is None:
            pygame.display.set_mode((1280, 800))

    def _manager(
        self,
        values: dict[str, float],
    ) -> tuple[UIManager, list[Variable], dict[str, int]]:
        """Build a UI manager with variables over a mutable value mapping."""
        calls = {"count": 0}

        def getter(key: str):
            """Return a callable that records reads and returns the value."""
            def read() -> float:
                calls["count"] += 1
                return values[key]
            return read

        variables = [
            Variable("r", getter("r"), _format, 1.0),
            Variable("θ", getter("theta"), _format, math.pi),
            Variable("φ", getter("phi"), _format, -math.pi),
        ]
        manager = UIManager(ConfigStore(buildConfig({})), (1280, 800), variables)
        return manager, variables, calls

    def testValuesRefreshOnlyWhileMenuIsOpen(self) -> None:
        """Display live values on UI ticks and stop reading while collapsed."""
        values = {"r": 1.0, "theta": 1.2, "phi": -2.5}
        manager, variables, calls = self._manager(values)
        menu = manager.menus["state"]

        self.assertTrue(menu.collapsed)
        self.assertEqual(calls["count"], 0)
        self.assertTrue(all(variable.get_title() == "" for variable in variables))

        menu.toggle()
        manager._updateTick(0.1)
        self.assertGreater(calls["count"], 0)
        self.assertEqual(
            [variable.get_title() for variable in variables],
            [_format(values["r"]), _format(values["theta"]), _format(values["phi"])],
        )

        values["phi"] = 0.25
        manager._updateTick(0.1)
        self.assertEqual(variables[2].get_title(), _format(0.25))

        for _ in range(15):
            manager._updateTick(0.1)
        menu.toggle()
        for _ in range(15):
            manager._updateTick(0.1)
        self.assertTrue(menu.collapsed)
        calls_after_close = calls["count"]
        values["r"] = 0.5
        manager._updateTick(0.1)
        self.assertEqual(calls["count"], calls_after_close)

    def testVariablesUseSharedColumnsAndMaximumFormattedWidth(self) -> None:
        """Align all rows to shared columns sized from formatted max values."""
        values = {"r": 1.0, "theta": 1.2, "phi": -2.5}
        manager, variables, _calls = self._manager(values)
        menu = manager.menus["state"]
        menu.toggle()
        manager._updateTick(0.1)

        self.assertEqual(menu.ui_tools, {})
        self.assertEqual(
            len({variable.label_width for variable in variables}), 1
        )
        self.assertEqual(
            len({variable.value_width for variable in variables}), 1
        )
        for variable, max_value in zip(variables, (1.0, math.pi, -math.pi)):
            self.assertGreaterEqual(
                variable.value_width,
                plainWidth(_format(max_value), UI_FONT_SIZE),
            )

        narrow = Variable("r", lambda: 1.0, _format, 1.0)
        wide = Variable("φ", lambda: 0.0, _format, -math.pi)
        self.assertGreater(wide.value_width, narrow.value_width)
        self.assertEqual(
            {variable.column_gap for variable in variables},
            {variables[0].column_gap},
        )

    def testMenuIsRightMiddleDropdownAndExpandsLeftward(self) -> None:
        """Anchor a vertical tab on the right and grow its body leftward."""
        values = {"r": 1.0, "theta": 1.2, "phi": -2.5}
        manager, _variables, _calls = self._manager(values)
        menu = manager.menus["state"]
        width, height = manager.window_size

        self.assertEqual(menu.spec.layout, "dropdown")
        self.assertEqual(menu.header_rect.right, width - UI_MARGIN)
        self.assertLess(menu.header_rect.width, menu.header_rect.height)
        self.assertLessEqual(abs(menu.header_rect.centery - height / 2), 1)
        self.assertEqual(menu.body_rect.width, 0)
        self.assertEqual(menu.body_rect.height, menu.body_full_height)

        menu.toggle()
        manager._updateTick(0.1)
        partial = menu.body_rect
        self.assertGreater(partial.width, 0)
        self.assertLess(partial.width, menu.width)
        self.assertEqual(partial.right, menu.header_rect.left)
        self.assertEqual(partial.height, menu.body_full_height)
        self.assertEqual(partial.centery, menu.header_rect.centery)

        for _ in range(15):
            manager._updateTick(0.1)
        opened = menu.body_rect
        self.assertEqual(opened.width, menu.width)
        self.assertGreater(opened.width, partial.width)
        self.assertEqual(opened.right, menu.header_rect.left)
        self.assertEqual(opened.height, menu.body_full_height)
        self.assertEqual(opened.centery, menu.header_rect.centery)
        self.assertLess(opened.left, menu.header_rect.left)

        manager.resize((1600, 900))
        width, height = manager.window_size
        self.assertEqual(menu.header_rect.right, width - UI_MARGIN)
        self.assertLessEqual(abs(menu.header_rect.centery - height / 2), 1)
        self.assertEqual(menu.body_rect.right, menu.header_rect.left)

    def testDropdownBodyUsesCompactContentWidth(self) -> None:
        """Size the dropdown body to its content plus normal padding only."""
        values = {"r": 1.0, "theta": 1.2, "phi": -2.5}
        manager, variables, _calls = self._manager(values)
        menu = manager.menus["state"]
        row_width = max(variable.label_width for variable in variables)
        row_width += UI_COLUMN_GAP + max(variable.value_width for variable in variables)

        self.assertLess(menu.width, UI_MIN_WIDTH)
        self.assertEqual(menu.width, row_width + 2 * UI_PADDING)
        self.assertEqual(menu.header_rect.width, UI_HEADER_HEIGHT)

    def testOnlyHeaderTitleIsRotatedClockwise(self) -> None:
        """Rotate the State tab title clockwise while leaving rows upright."""
        values = {"r": 1.0, "theta": 1.2, "phi": -2.5}
        manager, variables, _calls = self._manager(values)
        menu = manager.menus["state"]
        menu.toggle()
        for _ in range(15):
            manager._updateTick(0.1)

        with mock.patch.object(
            pygame.transform,
            "rotate",
            wraps=pygame.transform.rotate,
        ) as rotate:
            manager._redraw()

        self.assertEqual(rotate.call_count, 1)
        _surface, angle = rotate.call_args.args
        self.assertEqual(angle, -90)
        self.assertEqual(_surface.get_width() > _surface.get_height(), True)
        self.assertTrue(all(variable.get_title() for variable in variables))

    def testExpandedSpecStartsMenuOpen(self) -> None:
        """Default to collapsed, or open immediately when expanded is requested."""
        values = {"r": 1.0, "theta": 1.2, "phi": -2.5}
        manager, _variables, _calls = self._manager(values)
        base = manager.menus["state"].spec
        self.assertFalse(UIMenuSpec("demo", "Demo", "top-left", 200).expanded)
        self.assertFalse(base.expanded)

        expanded = UIMenu(
            replace(base, expanded=True),
            manager.store,
            [],
            variables=[Variable("r", lambda: 1.0, _format, 1.0)],
        )
        expanded.layout((1280, 800))
        self.assertFalse(expanded.collapsed)
        self.assertEqual(expanded.target, 1.0)
        self.assertEqual(expanded.progress, 1.0)
        self.assertEqual(expanded.body_rect.width, expanded.width)
        self.assertEqual(expanded.body_rect.height, expanded.body_full_height)

        expanded.toggle()
        self.assertTrue(expanded.collapsed)
        self.assertEqual(expanded.target, 0.0)
        expanded.updateTick(1.0)
        expanded.layout((1280, 800))
        self.assertEqual(expanded.progress, 0.0)
        self.assertEqual(expanded.body_rect.width, 0)

    def testVariableRowsAreNotWidgetHitRegions(self) -> None:
        """Keep read-only rows out of widget-specific hit regions."""
        values = {"r": 1.0, "theta": 1.2, "phi": -2.5}
        manager, variables, _calls = self._manager(values)
        menu = manager.menus["state"]
        menu.toggle()
        for _ in range(15):
            manager._updateTick(0.1)

        for variable in variables:
            center = variable.get_rect(to_real_position=True).center
            self.assertIsNone(menu.widgetAt(center))
        self.assertFalse(
            any(region.kind == "widget" for region in manager.hit_map.regions)
        )


class DisplayCoordinateTest(unittest.TestCase):
    """The State menu derives its values from the displayed frame vector."""

    @classmethod
    def setUpClass(cls) -> None:
        """Initialise fonts for constructing Variable widgets."""
        pygame.font.init()

    def testSphericalCoordinatesRecoverRadiusPolarAngleAndAzimuth(self) -> None:
        """Convert Cartesian vectors into spherical coordinates."""
        r, theta, phi = 0.6, 1.1, -2.0
        vector = (
            r * math.sin(theta) * math.cos(phi),
            r * math.sin(theta) * math.sin(phi),
            r * math.cos(theta),
        )

        actual_r, actual_theta, actual_phi = _sphericalCoordinates(vector)

        self.assertAlmostEqual(actual_r, r, places=12)
        self.assertAlmostEqual(actual_theta, theta, places=12)
        self.assertAlmostEqual(actual_phi, phi, places=12)

    def testZeroVectorYieldsZeroAngles(self) -> None:
        """Guard against dividing by zero for a zero-length vector."""
        self.assertEqual(_sphericalCoordinates((0.0, 0.0, 0.0)), (0.0, 0.0, 0.0))

    def testVariablesReadDisplayVectorForActiveFrame(self) -> None:
        """Pass the current rotating flag to getDisplayVector when getting values."""
        class _StubState:
            """State stub returning different vectors per reference frame."""

            def __init__(self) -> None:
                """Record requested frames."""
                self.rotating: list[bool] = []

            def getDisplayVector(self, rotating: bool) -> tuple[float, float, float]:
                """Return a fixed vector for the requested frame."""
                self.rotating.append(rotating)
                return (-1.0, 0.0, 0.0) if rotating else (0.0, 1.0, 0.0)

        app = App.__new__(App)
        app._state = _StubState()
        app._rotating = True

        variables = app._createVariables()
        rotating_titles = [variable._generateTitle() for variable in variables]
        self.assertEqual(app._state.rotating, [True, True, True])
        self.assertEqual(
            rotating_titles,
            [_format(1.0), _format(math.pi / 2), _format(math.pi)],
        )

        app._rotating = False
        lab_titles = [variable._generateTitle() for variable in variables]
        self.assertEqual(app._state.rotating, [True, True, True, False, False, False])
        self.assertEqual(
            lab_titles,
            [_format(1.0), _format(math.pi / 2), _format(math.pi / 2)],
        )


if __name__ == "__main__":
    unittest.main()
