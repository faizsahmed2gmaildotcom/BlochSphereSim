"""Tests for slider scaling, discrete snapping, and display formatting."""

from __future__ import annotations

import unittest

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
    config_id: str = "physics.n_nuclei",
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


class ConfigWidgetMappingTest(unittest.TestCase):
    """Sliders map internal widget positions to typed config values."""

    def testDiscreteSyncSnapsAndWritesStore(self) -> None:
        """Clamp a config value to the nearest discrete member and store it."""
        store = ConfigStore(buildConfig({}))
        store.set("physics.n_nuclei", 2_400_000)
        tool = ConfigWidget(
            _spec((1_000_000, 2_000_000, 3_000_000)),
            _StubSlider(),
        )

        tool.syncFromStore(store)

        self.assertEqual(store.get("physics.n_nuclei"), 2_000_000)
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

    def testDiscreteSetLimitRejected(self) -> None:
        """Reject live upper bounds on discrete integer sliders."""
        tool = ConfigWidget(_spec((1, 2, 3)), _StubSlider())
        with self.assertRaises(ConfigError):
            tool.setUpperLimit(2.0)


if __name__ == "__main__":
    unittest.main()
