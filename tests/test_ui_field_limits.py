"""Tests for live slider limit handling and the B1 safety cap."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

from blochspheresim.config import ConfigError, buildConfig
from blochspheresim.ui.config_store import ConfigStore
from blochspheresim.ui.config_widget import ConfigWidget
from blochspheresim.ui.menu import UIManager, UIMenu
from blochspheresim.ui.specs import ConfigWidgetSpec


class _StubSlider:
    """Minimal slider exposing the methods used by ConfigWidget."""

    def __init__(self, valid_values: tuple[float, float]) -> None:
        """Create a stub with the given initial range."""
        self._range_values = valid_values
        self.value = valid_values[0]
        self.title = ""

    def set_value(self, value: float) -> None:
        """Record the current value."""
        self.value = value

    def set_title(self, title: str) -> None:
        """Record the widget title."""
        self.title = title


def _slider(config_id: str, valid_values: tuple[float, float]) -> ConfigWidget:
    """Build a ConfigWidget around a stub continuous RangeSlider."""
    spec = ConfigWidgetSpec(
        menu="physics",
        config_id=config_id,
        widget="RangeSlider",
        valid_values=valid_values,
        display_name="B",
        state_texts=("", ""),
    )
    return ConfigWidget(spec, _StubSlider(valid_values))


def _uiFor(store: ConfigStore, *tools: ConfigWidget) -> UIManager:
    """Build an uninitialized UIManager shell with the given widget tools."""
    manager = UIManager.__new__(UIManager)
    manager.store = store
    manager.menus = {
        "physics": SimpleNamespace(
            ui_tools={tool.spec.config_id: tool for tool in tools}
        )
    }
    manager._dirty = False
    return manager


class FieldLimitTest(unittest.TestCase):
    """The B1 cap updates only on demand and clamps widget and store together."""

    def setUp(self) -> None:
        """Create a config with B1 above the ratio-derived cap."""
        self.store = ConfigStore(
            buildConfig(
                {
                    "physics": {
                        "b_z": 1.0,
                        "b_1": 0.8,
                        "b_1_max_ratio": 0.25,
                    }
                }
            )
        )
        self.b1_tool = _slider("physics.b_1", (0.0, 1.0))
        self.bz_tool = _slider("physics.b_z", (0.0, 10.0))
        self.ui = _uiFor(self.store, self.b1_tool, self.bz_tool)

    def testStartupRefreshClampsSliderStoreAndValue(self) -> None:
        """Clamp B1 to the ratio-derived cap and mark the UI dirty."""
        self.ui._refreshB1Limit()

        self.assertAlmostEqual(self.b1_tool.upper_limit, 0.25)
        self.assertEqual(self.b1_tool.widget._range_values, (0.0, 0.25))
        self.assertAlmostEqual(self.b1_tool.widget.value, 0.25)
        self.assertAlmostEqual(self.store.get("physics.b_1"), 0.25)
        self.assertTrue(self.store.takeDirty())
        self.assertTrue(self.ui._dirty)

    def testExpandedLimitClampsHigherValueButKeepsClampedValue(self) -> None:
        """Raise the range without restoring a previously clamped B1 value."""
        self.ui._refreshB1Limit()
        self.store.set("physics.b_z", 3.0)

        self.ui._onConfigChange("physics.b_z")

        self.assertAlmostEqual(self.b1_tool.upper_limit, 0.75)
        self.assertEqual(self.b1_tool.widget._range_values, (0.0, 0.75))
        self.assertAlmostEqual(self.b1_tool.widget.value, 0.25)
        self.assertAlmostEqual(self.store.get("physics.b_1"), 0.25)

    def testZeroFieldBypassesRatioCap(self) -> None:
        """Restore the static upper bound at zero B_z without restoring old values."""
        self.ui._refreshB1Limit()
        self.store.set("physics.b_z", 0.0)

        self.ui._onConfigChange("physics.b_z")

        self.assertEqual(self.b1_tool.upper_limit, 1.0)
        self.assertEqual(self.b1_tool.widget._range_values, (0.0, 1.0))
        self.assertAlmostEqual(self.store.get("physics.b_1"), 0.25)

    def testStaticBaseUpperStillCapsLargeField(self) -> None:
        """Never exceed the slider's static upper bound."""
        self.store.set("physics.b_z", 100.0)

        self.ui._refreshB1Limit()

        self.assertEqual(self.b1_tool.upper_limit, 1.0)
        self.assertEqual(self.b1_tool.widget._range_values, (0.0, 1.0))

    def testSetLimitTouchesOnlyNamedSlider(self) -> None:
        """Leave unrelated slider ranges and values untouched."""
        self.bz_tool.widget._range_values = (0.0, 10.0)
        self.bz_tool.widget.value = 3.0

        self.ui.setLimit("physics.b_1", 0.4)

        self.assertEqual(self.b1_tool.widget._range_values, (0.0, 0.4))
        self.assertEqual(self.bz_tool.widget._range_values, (0.0, 10.0))
        self.assertEqual(self.bz_tool.widget.value, 3.0)
        self.assertEqual(self.bz_tool.upper_limit, 10.0)

    def testSetLimitRejectsUnknownSlider(self) -> None:
        """Reject config IDs that are not continuous sliders."""
        with self.assertRaises(ConfigError):
            self.ui.setLimit("physics.missing", 0.2)

    def testMenuDirectoriesUseConfigAndMenuIDs(self) -> None:
        """Expose menus and tools under their direct lookup keys."""
        self.assertIn("physics", self.ui.menus)
        tools = self.ui.menus["physics"].ui_tools
        self.assertEqual(set(tools), {"physics.b_1", "physics.b_z"})
        self.assertIs(tools["physics.b_1"], self.b1_tool)

        changed: list[str] = []
        menu = UIMenu.__new__(UIMenu)
        menu._store = self.store
        menu._on_config_change = changed.append
        menu.ui_tools = {"physics.b_1": self.b1_tool}

        menu._onWidgetChange("physics.b_1", 0.4)

        self.assertAlmostEqual(self.store.get("physics.b_1"), 0.4)
        self.assertIn("0.4", self.b1_tool.widget.title)
        self.assertEqual(changed, ["physics.b_1"])

    def testClampValueUsesLiveRange(self) -> None:
        """Clamp editor and sync values against the current live range."""
        self.b1_tool.setUpperLimit(0.3)
        self.assertEqual(self.b1_tool.clampValue(0.8), 0.3)
        self.assertEqual(self.b1_tool.clampValue(-1.0), 0.0)
        self.assertEqual(self.b1_tool.clampValue(0.2), 0.2)

        self.b1_tool.setUpperLimit(0.6)
        self.assertEqual(self.b1_tool.clampValue(0.8), 0.6)


if __name__ == "__main__":
    unittest.main()
