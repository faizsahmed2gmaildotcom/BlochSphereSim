"""Tests for the relaxation toggle, hidden widgets, and sigmoid animations."""

from __future__ import annotations

import math
import os
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

from blochspheresim.config import buildConfig
from blochspheresim.ui.animation import animationStep, easeSigmoid
from blochspheresim.ui.config_store import ConfigStore
from blochspheresim.ui.menu import UIManager


class AnimationMathTest(unittest.TestCase):
    """Shared sigmoid easing and real-time tick conversion."""

    def testNormalizedSigmoidEndpointsAndMidpoint(self) -> None:
        """Pin the sigmoid formula endpoints, midpoint, and symmetry."""
        self.assertEqual(easeSigmoid(0.0), 0.0)
        self.assertEqual(easeSigmoid(1.0), 1.0)
        self.assertAlmostEqual(easeSigmoid(0.5), 0.5, places=12)
        for progress in (0.1, 0.25, 0.4):
            self.assertAlmostEqual(
                easeSigmoid(progress) + easeSigmoid(1.0 - progress),
                1.0,
                places=12,
            )
        self.assertAlmostEqual(easeSigmoid(0.6), 0.734193, places=5)

    def testAnimationStepUsesRealTimeFramerate(self) -> None:
        """Derive tick steps from the UI framerate with at least one tick."""
        self.assertAlmostEqual(animationStep(30), 0.1)
        self.assertAlmostEqual(animationStep(60), 1.0 / 20.0)
        self.assertEqual(animationStep(1), 1.0)
        self.assertEqual(animationStep(0), 1.0)


class RelaxationUITest(unittest.TestCase):
    """Relaxation toggle visibility, saved values, and bound interaction."""

    @classmethod
    def setUpClass(cls) -> None:
        """Create a headless pygame display for pygame-menu."""
        pygame.init()
        if pygame.display.get_surface() is None:
            pygame.display.set_mode((1280, 800))

    def _manager(self, *, relaxation: bool = False) -> tuple[ConfigStore, UIManager]:
        """Build a UI manager with finite saved T1/T2 values."""
        store = ConfigStore(
            buildConfig(
                {
                    "physics": {
                        "relaxation": relaxation,
                        "t1": 100.0,
                        "t2": 200.0,
                    }
                }
            )
        )
        return store, UIManager(store, (1280, 800))

    def _toggle(self, manager: UIManager, enabled: bool) -> None:
        """Drive the relaxation toggle through the normal widget-change path."""
        menu = manager.menus["physics"]
        tool = menu.ui_tools["physics.relaxation"]
        menu._onWidgetChange("physics.relaxation", tool.on_change, enabled)

    def _advance(self, manager: UIManager, ticks: int = 15, step: float = 0.1) -> None:
        """Advance the UI animations for a fixed number of ticks."""
        for _ in range(ticks):
            manager._updateTick(step)

    def testStartupDisabledHidesSlidersAndStoresInfinity(self) -> None:
        """Start disabled with hidden T1/T2, infinite runtime values, and lower height."""
        store, manager = self._manager(relaxation=False)
        menu = manager.menus["physics"]
        t1 = menu.ui_tools["physics.t1"]
        t2 = menu.ui_tools["physics.t2"]

        self.assertEqual(menu.ui_tools["physics.relaxation"].spec.state_texts,
                         ("DISABLED", "ENABLED"))
        self.assertFalse(t1.visible)
        self.assertFalse(t2.visible)
        self.assertEqual(store.get("physics.t1"), math.inf)
        self.assertEqual(store.get("physics.t2"), math.inf)
        self.assertEqual(manager._saved_t1, 100.0)
        self.assertEqual(manager._saved_t2, 200.0)
        self.assertEqual(menu._displayed_full_height, float(menu.body_full_height))
        self.assertEqual(t2.upper_limit, 1000.0)
        self.assertEqual(store.get("physics.t2"), math.inf)

    def testRoundTripRestoresLastShownFiniteValues(self) -> None:
        """Hide on disable, restore saved values on enable, and re-clamp T2."""
        store, manager = self._manager(relaxation=True)
        menu = manager.menus["physics"]
        t1 = menu.ui_tools["physics.t1"]
        t2 = menu.ui_tools["physics.t2"]
        self.assertTrue(t1.visible)
        self.assertTrue(t2.visible)
        closed_height = menu.body_full_height

        self._toggle(manager, False)
        self.assertFalse(t1.visible)
        self.assertFalse(t2.visible)
        self.assertEqual(store.get("physics.t1"), math.inf)
        self.assertEqual(store.get("physics.t2"), math.inf)
        self.assertLess(menu.body_full_height, closed_height)
        self.assertEqual(t2.upper_limit, 1000.0)

        self._advance(manager)
        self._toggle(manager, True)
        self.assertEqual(store.get("physics.t1"), 100.0)
        self.assertEqual(store.get("physics.t2"), 200.0)
        self.assertTrue(t1.visible)
        self.assertTrue(t2.visible)
        self.assertEqual(menu.body_full_height, closed_height)
        self.assertEqual(t2.upper_limit, 200.0)
        self.assertAlmostEqual(t2.widget.get_value(), math.log10(200.0), places=9)

    def testDisableClosesInlineEditorOnHiddenSlider(self) -> None:
        """Close the editor if its target slider is hidden by disable."""
        store, manager = self._manager(relaxation=True)
        menu = manager.menus["physics"]
        t1 = menu.ui_tools["physics.t1"]
        manager.editor.open(t1, store)
        self.assertTrue(manager.editor.active)

        self._toggle(manager, False)

        self.assertFalse(manager.editor.active)
        self.assertIsNone(manager.editor.widget)

    def testWidthStaysFixedWhenSlidersToggle(self) -> None:
        """Keep the menu width fixed while T1/T2 hide and show."""
        _store, manager = self._manager(relaxation=True)
        menu = manager.menus["physics"]
        width = menu.width
        open_height = menu.body_full_height

        self._toggle(manager, False)
        self.assertEqual(menu.width, width)
        self.assertEqual(menu.menu.get_width(), width)
        self.assertLess(menu.body_full_height, open_height)

        self._toggle(manager, True)
        self._advance(manager)
        self.assertEqual(menu.width, width)
        self.assertEqual(menu.menu.get_width(), width)
        self.assertEqual(menu.body_full_height, open_height)

    def testScrollClampsWhenContentShrinks(self) -> None:
        """Clamp a stale scroll percentage after the content shrinks."""
        _store, manager = self._manager(relaxation=True)
        menu = manager.menus["physics"]

        class _FakeScrollArea:
            """Scroll area stub returning a scripted hidden-height sequence."""

            def __init__(self, hidden_values: list[int], percent: float) -> None:
                """Store scripted hidden heights and scroll percentage."""
                self.hidden_values = list(hidden_values)
                self.percent = percent
                self.scrolled: list[float] = []

            def get_scroll_value_percentage(self, _orientation: object) -> float:
                """Return the scripted scroll percentage."""
                return self.percent

            def get_hidden_height(self) -> int:
                """Pop and return the next scripted hidden height."""
                return self.hidden_values.pop(0)

            def scroll_to(self, _orientation: object, value: float) -> None:
                """Record the applied scroll percentage."""
                self.scrolled.append(value)

        for hidden_values, percent, expected in (
            ([30, 0], 1.0, 0.0),
            ([30, 30], 1.5, 1.0),
        ):
            with self.subTest(hidden_values=hidden_values, percent=percent):
                fake = _FakeScrollArea(hidden_values, percent)
                menu.menu.get_scrollarea = lambda fake=fake: fake
                menu.refreshContentHeight(animate=False)
                self.assertEqual(fake.scrolled[-1], expected)
                del menu.menu.get_scrollarea

    def testContentHeightAnimationRetargetsFromCurrentHeight(self) -> None:
        """Start a fresh sigmoid from the currently displayed height on reversal."""
        _store, manager = self._manager(relaxation=True)
        menu = manager.menus["physics"]
        menu.toggle()
        self._advance(manager)
        open_height = float(menu.body_full_height)

        self._toggle(manager, False)
        hidden_target = float(menu.body_full_height)
        self._advance(manager, ticks=5)
        mid_height = menu._displayed_full_height
        self.assertGreater(mid_height, min(open_height, hidden_target))
        self.assertLess(mid_height, max(open_height, hidden_target))
        self.assertAlmostEqual(
            menu.body_rect.height,
            round(mid_height * menu.progress),
            delta=1,
        )

        self._toggle(manager, True)
        self._advance(manager, ticks=1)
        expected = mid_height + (open_height - mid_height) * easeSigmoid(0.1)
        self.assertAlmostEqual(menu._displayed_full_height, expected, places=6)

        self._advance(manager)
        self.assertEqual(menu._displayed_full_height, open_height)

    def testMenuOpenCollapseUsesSameSigmoidAndRetargets(self) -> None:
        """Use the shared sigmoid for open/collapse and retarget mid-flight."""
        _store, manager = self._manager(relaxation=True)
        menu = manager.menus["physics"]
        menu.toggle()
        self._advance(manager, ticks=5)
        self.assertAlmostEqual(menu.progress, 0.5, places=9)

        menu.toggle()
        before = menu.progress
        self._advance(manager, ticks=1)
        expected = before - before * easeSigmoid(0.1)
        self.assertAlmostEqual(menu.progress, expected, places=9)
        self.assertLess(menu.progress, before)

        self._advance(manager)
        self.assertEqual(menu.progress, 0.0)
        self.assertTrue(menu.collapsed)

    def testTickUsesCurrentFrameRateForAnimationStep(self) -> None:
        """Compute the animation increment from the current max frame rate."""
        store, manager = self._manager(relaxation=True)
        store.config.bloch_visuals.max_frame_rate = 120
        menu = manager.menus["physics"]
        menu.toggle()

        manager.tick(1.0 / 60.0)

        self.assertAlmostEqual(menu.progress, easeSigmoid(animationStep(60)), places=9)

    def testTutorialOpenCloseRetargetsThroughSigmoid(self) -> None:
        """Apply the same sigmoid timing to tutorial panels."""
        _store, manager = self._manager()
        tutorial = manager.tutorials[0]
        tutorial.open()
        for _ in range(5):
            tutorial.updateTick(0.1)
        self.assertAlmostEqual(tutorial.progress, 0.5, places=9)
        tutorial.close()
        for _ in range(1):
            tutorial.updateTick(0.1)
        self.assertLess(tutorial.progress, 0.5)
        for _ in range(15):
            tutorial.updateTick(0.1)
        self.assertEqual(tutorial.progress, 0.0)
        self.assertFalse(tutorial.active)


if __name__ == "__main__":
    unittest.main()
