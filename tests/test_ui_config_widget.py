"""Tests for slider scaling, discrete snapping, and display formatting."""

from __future__ import annotations

import unittest

import pygame

from blochspheresim.config import ConfigError, buildConfig
from blochspheresim.ui.config_store import ConfigStore
from blochspheresim.ui.config_widget import ConfigWidget
from blochspheresim.ui.specs import ConfigWidgetSpec


class _StubSlider:
    """Minimal slider exposing the methods used by ConfigWidget."""

    def __init__(self) -> None:
        """Create a stub slider."""
        self._range_values = (0, 1)
        self.value = 0
        self.title = ""

    def set_value(self, value: float) -> None:
        """Record the current value."""
        self.value = value

    def set_title(self, title: str) -> None:
        """Record the widget title."""
        self.title = title


def _spec(
    values: tuple,
    *,
    config_id: str = "physics.integration_steps_per_period",
    dtype: str = "int",
    scaling: str = "linear",
    display: str = "standard",
) -> ConfigWidgetSpec:
    """Build a slider specification for conversion tests."""
    return ConfigWidgetSpec(
        menu="physics",
        config_id=config_id,
        widget="RangeSlider",
        valid_values=values,
        display_name="N",
        state_texts=("", ""),
        dtype=dtype,
        scaling=scaling,
        display=display,
    )


class _LayoutStub(_StubSlider):
    """Slider stub exposing a screen rectangle and padding for layout tests."""

    def __init__(self) -> None:
        """Create a fixed-position stub slider."""
        super().__init__()
        self.rect = pygame.Rect(10, 20, 300, 32)
        self.padding = (4, 8, 4, 8)

    def get_rect(self, **_kwargs: object) -> pygame.Rect:
        """Return the fixed outer rectangle."""
        return self.rect

    def get_padding(self) -> tuple[int, int, int, int]:
        """Return CSS-style padding for the title origin."""
        return self.padding


class ConfigWidgetMappingTest(unittest.TestCase):
    """Sliders map internal widget positions to typed config values."""

    def testDiscreteSyncSnapsAndWritesStore(self) -> None:
        """Clamp a config value to the nearest discrete member and store it."""
        store = ConfigStore(buildConfig({}))
        store.set("physics.integration_steps_per_period", 2_400_000)
        tool = ConfigWidget(
            _spec((1_000_000, 2_000_000, 3_000_000)),
            _StubSlider(),
        )

        tool.syncFromStore(store)

        self.assertEqual(store.get("physics.integration_steps_per_period"), 2_000_000)
        self.assertEqual(tool.widget.value, 1)
        self.assertEqual(tool.widget.title, "N  2000000")

    def testIntLogMapsPowersAndFormatsScientific(self) -> None:
        """Map widget indices to powers of ten and render them as 1eP."""
        values = (10 ** 6, 10 ** 7, 10 ** 8)
        tool = ConfigWidget(
            _spec(values, scaling="logarithmic", display="scientific"),
            _StubSlider(),
        )

        self.assertEqual(tool.configValue(2), 10 ** 8)
        self.assertEqual(tool.widgetValue(10 ** 7), 1)
        tool.refreshTitle(10 ** 8)
        self.assertEqual(tool.value_label, "1e8")

    def testFloatLogMapsThroughLog10(self) -> None:
        """Keep float-log slider positions in log10 space."""
        tool = ConfigWidget(
            _spec((1.0, 1000.0), config_id="physics.gamma", dtype="float",
                  scaling="logarithmic"),
            _StubSlider(),
        )

        self.assertAlmostEqual(tool.widgetValue(10.0), 1.0)
        self.assertAlmostEqual(tool.configValue(2.0), 100.0)
        tool.setUpperLimit(100.0)
        self.assertEqual(tool.widget._range_values, (0.0, 2.0))

    def testFixedColumnsKeepValueRectStable(self) -> None:
        """Reserve a fixed value column so dragging never shifts hit regions."""
        pygame.font.init()
        store = ConfigStore(buildConfig({}))
        tool = ConfigWidget(
            _spec((0.0, 1000.0), config_id="physics.b_z", dtype="float"),
            _LayoutStub(),
        )
        tool.configureLayout(91, 97, 12)
        tool.syncFromStore(store)

        first = tool.valueRect()
        widget_rect = tool.widget.get_rect()
        padding = tool.widget.get_padding()
        self.assertEqual(first.x, widget_rect.x + padding[3] + tool.label_column_width + tool.column_gap)
        self.assertEqual(first.width, tool.value_column_width)
        self.assertNotEqual(first.x, widget_rect.x + padding[3])
        self.assertTrue(tool.containsValue(first.center))
        self.assertFalse(tool.containsValue((widget_rect.x + 1, first.centery)))

        store.set("physics.b_z", 999.0)
        tool.syncFromStore(store)
        self.assertEqual(tool.valueRect(), first)

    def testDiscreteSetLimitRejected(self) -> None:
        """Reject live upper bounds on discrete integer sliders."""
        tool = ConfigWidget(_spec((1, 2, 3)), _StubSlider())
        with self.assertRaises(ConfigError):
            tool.setUpperLimit(2.0)

    def testEqualLimitDisablesAndRestoresOriginalRange(self) -> None:
        """Disable a slider whose cap reaches its lower bound and restore its range."""
        tool = ConfigWidget(
            _spec((0.0, 1.0), config_id="physics.b_1", dtype="float"),
            _LayoutStub(),
        )
        tool.syncFromStore(ConfigStore(buildConfig({})))
        tool.value_label = "0.3"

        tool.setUpperLimit(0.0)

        self.assertTrue(tool.disabled)
        self.assertTrue(tool.widget.readonly)
        self.assertEqual(tool.upper_limit, 0.0)
        self.assertEqual(tool.widget._range_values, (0.0, 1.0))
        self.assertFalse(tool.contains((20, 30)))
        self.assertFalse(tool.containsValue((20, 30)))

        tool.setUpperLimit(0.5)

        self.assertFalse(tool.disabled)
        self.assertFalse(tool.widget.readonly)
        self.assertEqual(tool.upper_limit, 0.5)
        self.assertEqual(tool.widget._range_values, (0.0, 0.5))

    def testHiddenWidgetRejectsInputAndSkipsSync(self) -> None:
        """Hide a widget from hit tests and leave its displayed value untouched."""
        calls: list[str] = []

        class _VisibleStub(_LayoutStub):
            """Stub recording visibility calls."""

            def hide(self) -> None:
                """Record a hide call."""
                calls.append("hide")

            def show(self) -> None:
                """Record a show call."""
                calls.append("show")

        store = ConfigStore(buildConfig({}))
        tool = ConfigWidget(
            _spec((0.0, 1000.0), config_id="physics.t1", dtype="float"),
            _VisibleStub(),
        )
        tool.configureLayout(91, 97, 12)
        tool.syncFromStore(store)
        tool.value_label = "100.0"

        tool.setVisible(False)
        store.set("physics.t1", float("inf"))

        self.assertEqual(calls, ["hide"])
        self.assertFalse(tool.visible)
        self.assertFalse(tool.contains((20, 30)))
        self.assertFalse(tool.containsValue((120, 30)))
        self.assertEqual(tool.value_label, "100.0")
        self.assertNotEqual(tool.widget.value, float("inf"))

        tool.setVisible(True)
        self.assertEqual(calls, ["hide", "show"])
        self.assertTrue(tool.visible)

    def testLogEqualLimitRestoresOriginalLogRange(self) -> None:
        """Restore the original log-domain range when a logarithmic cap collapses."""
        tool = ConfigWidget(
            _spec((1.0, 1000.0), config_id="physics.t2", dtype="float",
                  scaling="logarithmic"),
            _StubSlider(),
        )

        tool.setUpperLimit(0.0)
        self.assertEqual(tool.widget._range_values, (0.0, 3.0))

        tool.setUpperLimit(200.0)
        self.assertFalse(tool.disabled)
        self.assertEqual(tool.widget._range_values[0], 0.0)
        self.assertAlmostEqual(tool.widget._range_values[1], 2.30103, places=5)


if __name__ == "__main__":
    unittest.main()
