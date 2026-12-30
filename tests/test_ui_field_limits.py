"""Tests for dynamic slider upper bounds driven by JSON formulas."""

from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
import unittest

from blochspheresim.config import ConfigError, buildConfig
from blochspheresim.ui.config_store import ConfigStore
from blochspheresim.ui.config_widget import ConfigWidget
from blochspheresim.ui.menu import UIManager, UIMenu
from blochspheresim.ui.specs import ConfigWidgetSpec
from blochspheresim.ui.upper_bound import parseUpperBound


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

    def hide(self) -> None:
        """Hide the stub widget."""

    def show(self) -> None:
        """Show the stub widget."""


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


def _uiFor(
    store: ConfigStore,
    *tools: ConfigWidget,
    rules: dict[str, str] | None = None,
) -> UIManager:
    """Build an uninitialized UIManager shell with the given widget tools."""
    manager = UIManager.__new__(UIManager)
    manager.store = store
    manager.menus = {
        "physics": SimpleNamespace(
            ui_tools={tool.spec.config_id: tool for tool in tools}
        )
    }
    manager._dirty = False
    manager._bound_warnings = set()
    manager._bound_rules = {
        config_id: parseUpperBound(expression)
        for config_id, expression in (rules or {}).items()
    }
    manager._bound_rules_by_source = {}
    return manager


class FieldLimitTest(unittest.TestCase):
    """JSON bounds update on demand and clamp widget and store together."""

    def setUp(self) -> None:
        """Create a config with B1 above its Bz-derived cap and T2 above 2*T1."""
        self.store = ConfigStore(
            buildConfig(
                {
                    "physics": {
                        "b_z": 1.0,
                        "b_1": 0.8,
                        "t1": 100.0,
                        "t2": 500.0,
                    }
                }
            )
        )
        self.b1_tool = _slider("physics.b_1", (0.0, 1.0))
        self.bz_tool = _slider("physics.b_z", (0.0, 10.0))
        self.t1_tool = _slider("physics.t1", (1.0, 1000.0))
        self.t2_tool = _slider("physics.t2", (1.0, 1000.0))
        self.ui = _uiFor(
            self.store,
            self.b1_tool,
            self.bz_tool,
            self.t1_tool,
            self.t2_tool,
            rules={
                "physics.b_1": "physics.b_z / 10",
                "physics.t2": "physics.t1 * 2",
            },
        )

    def testStartupRefreshClampsSlidersAndStore(self) -> None:
        """Clamp both dependent values at startup and mark the UI dirty."""
        self.ui._refreshUpperBounds()

        self.assertAlmostEqual(self.b1_tool.upper_limit, 0.1)
        self.assertEqual(self.b1_tool.widget._range_values, (0.0, 0.1))
        self.assertAlmostEqual(self.b1_tool.widget.value, 0.1)
        self.assertAlmostEqual(self.store.get("physics.b_1"), 0.1)
        self.assertAlmostEqual(self.t2_tool.upper_limit, 200.0)
        self.assertEqual(self.t2_tool.widget._range_values, (1.0, 200.0))
        self.assertAlmostEqual(self.store.get("physics.t2"), 200.0)
        self.assertTrue(self.store.takeDirty())
        self.assertTrue(self.ui._dirty)

    def testExpandedLimitKeepsClampedValue(self) -> None:
        """Widen a cap without restoring the previously clamped value."""
        self.ui._refreshUpperBounds()
        self.store.set("physics.b_z", 3.0)
        self.store.set("physics.t1", 200.0)

        self.ui._refreshUpperBounds()

        self.assertAlmostEqual(self.b1_tool.upper_limit, 0.3)
        self.assertEqual(self.b1_tool.widget._range_values, (0.0, 0.3))
        self.assertAlmostEqual(self.store.get("physics.b_1"), 0.1)
        self.assertAlmostEqual(self.t2_tool.upper_limit, 400.0)
        self.assertEqual(self.t2_tool.widget._range_values, (1.0, 400.0))
        self.assertAlmostEqual(self.store.get("physics.t2"), 200.0)

    def testZeroFieldDisablesSliderAndRestoresOriginalRange(self) -> None:
        """Apply the literal zero cap, clamp B1, and disable its slider."""
        self.ui._refreshUpperBounds()
        self.store.set("physics.b_z", 0.0)

        self.ui._refreshUpperBounds()

        self.assertEqual(self.b1_tool.upper_limit, 0.0)
        self.assertEqual(self.b1_tool.widget._range_values, (0.0, 1.0))
        self.assertTrue(self.b1_tool.disabled)
        self.assertTrue(self.b1_tool.widget.readonly)
        self.assertAlmostEqual(self.store.get("physics.b_1"), 0.0)
        self.assertFalse(self.b1_tool.contains((0, 0)))
        self.assertFalse(self.b1_tool.containsValue((0, 0)))

        self.store.set("physics.b_z", 3.0)
        self.ui._refreshUpperBounds()
        self.assertAlmostEqual(self.b1_tool.upper_limit, 0.3)
        self.assertEqual(self.b1_tool.widget._range_values, (0.0, 0.3))
        self.assertFalse(self.b1_tool.disabled)
        self.assertFalse(self.b1_tool.widget.readonly)
        self.assertAlmostEqual(self.store.get("physics.b_1"), 0.0)

    def testNegativeFieldClampsToSliderLowerBound(self) -> None:
        """Treat a negative computed cap as the slider's lower bound."""
        self.store.set("physics.b_z", -5.0)

        self.ui._refreshUpperBounds()

        self.assertEqual(self.b1_tool.upper_limit, 0.0)
        self.assertEqual(self.b1_tool.widget._range_values, (0.0, 1.0))
        self.assertTrue(self.b1_tool.disabled)
        self.assertAlmostEqual(self.store.get("physics.b_1"), 0.0)

    def testStaticBaseUpperStillCapsLargeField(self) -> None:
        """Never exceed the slider's static upper bound."""
        self.store.set("physics.b_z", 100.0)
        self.store.set("physics.t1", 1000.0)

        self.ui._refreshUpperBounds()

        self.assertEqual(self.b1_tool.upper_limit, 1.0)
        self.assertEqual(self.t2_tool.upper_limit, 1000.0)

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

    def testRuntimeFormulaFailureKeepsPreviousBoundAndWarnsOnce(self) -> None:
        """Keep a valid prior cap when a later formula fails at runtime."""
        self.store.set("physics.b_z", 2.0)
        self.ui._refreshUpperBounds()
        self.assertAlmostEqual(self.b1_tool.upper_limit, 0.2)

        self.b1_tool.setUpperLimit(0.2)
        self.ui._bound_rules["physics.b_1"] = parseUpperBound("physics.b_z / 0")
        self.store.set("physics.b_z", 4.0)
        output = StringIO()
        with redirect_stdout(output):
            self.ui._refreshUpperBounds()
            self.ui._refreshUpperBounds()

        self.assertAlmostEqual(self.b1_tool.upper_limit, 0.2)
        self.assertEqual(output.getvalue().count("upper-bound for physics.b_1 failed"), 1)

    def testInfiniteBoundIsUncappedWithoutWarning(self) -> None:
        """Accept +inf as an uncapped limit and preserve the +inf sentinel value."""
        self.t1_tool.setVisible(False)
        self.t2_tool.setVisible(False)
        self.store.set("physics.t1", float("inf"))
        self.store.set("physics.t2", float("inf"))
        output = StringIO()
        with redirect_stdout(output):
            self.ui._refreshUpperBounds()

        self.assertEqual(self.t2_tool.upper_limit, 1000.0)
        self.assertEqual(self.store.get("physics.t2"), float("inf"))
        self.assertEqual(output.getvalue(), "")

    def testNegativeInfiniteAndNanBoundsWarnOnceAndKeepPrior(self) -> None:
        """Keep the previous cap when a formula yields NaN or -inf."""
        self.ui._refreshUpperBounds()
        self.assertEqual(self.t2_tool.upper_limit, 200.0)
        for expression, value in (("physics.t1 * 0 / 0", 100.0), ("physics.t1 * -1 / 0", 100.0)):
            self.t2_tool.setUpperLimit(200.0)
            self.ui._bound_rules["physics.t2"] = parseUpperBound(expression)
            self.store.set("physics.t1", value)
            output = StringIO()
            with redirect_stdout(output):
                self.ui._refreshUpperBounds()
                self.ui._refreshUpperBounds()
            self.assertEqual(self.t2_tool.upper_limit, 200.0)
            self.assertEqual(output.getvalue().count("upper-bound for physics.t2 failed"), 1)
            self.ui._bound_warnings.clear()

    def testDisablingSliderClosesInlineEditor(self) -> None:
        """Close the inline editor when its slider becomes disabled."""
        class _Editor:
            def __init__(self) -> None:
                self.active = True
                self.widget = self_tool

            def close(self) -> None:
                self.active = False
                self.widget = None

        self_tool = self.b1_tool
        editor = _Editor()
        self.ui.editor = editor
        self.store.set("physics.b_z", 0.0)

        self.ui._refreshUpperBounds()

        self.assertFalse(editor.active)
        self.assertIsNone(editor.widget)

    def testChainedRulesReachFixedPoint(self) -> None:
        """Propagate a clamp through a bound that feeds another bound."""
        bz = _slider("physics.b_z", (0.0, 100.0))
        b1 = _slider("physics.b_1", (0.0, 10.0))
        store = ConfigStore(
            buildConfig({"physics": {"gamma": 10.0, "b_z": 50.0, "b_1": 5.0}})
        )
        ui = _uiFor(
            store,
            bz,
            b1,
            rules={
                "physics.b_1": "physics.b_z / 10",
                "physics.b_z": "physics.gamma * 2",
            },
        )
        ui._refreshUpperBounds()
        self.assertAlmostEqual(bz.upper_limit, 20.0)
        self.assertAlmostEqual(store.get("physics.b_z"), 20.0)
        self.assertAlmostEqual(b1.upper_limit, 2.0)
        self.assertAlmostEqual(store.get("physics.b_1"), 2.0)

    def testMenuDirectoriesUseConfigAndMenuIDs(self) -> None:
        """Expose menus and tools under their direct lookup keys and invoke callbacks."""
        self.assertIn("physics", self.ui.menus)
        tools = self.ui.menus["physics"].ui_tools
        self.assertEqual(
            set(tools),
            {"physics.b_1", "physics.b_z", "physics.t1", "physics.t2"},
        )
        self.assertIs(tools["physics.b_1"], self.b1_tool)

        changed: list[str] = []
        menu = UIMenu.__new__(UIMenu)
        menu._store = self.store
        menu.ui_tools = {"physics.b_1": self.b1_tool}

        menu._onWidgetChange("physics.b_1", lambda: changed.append("b_1"), 0.4)

        self.assertAlmostEqual(self.store.get("physics.b_1"), 0.4)
        self.assertIn("0.4", self.b1_tool.widget.title)
        self.assertEqual(changed, ["b_1"])

    def testNotifyConfigChangeUsesStoredCallable(self) -> None:
        """Invoke the callable stored on a source widget."""
        calls: list[str] = []
        self.bz_tool.on_change = lambda: calls.append("bz")
        self.ui._notifyConfigChange("physics.b_z")
        self.assertEqual(calls, ["bz"])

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
