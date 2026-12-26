"""Tests for B-field arrow layout, animation, fades, and frame mappings."""

from __future__ import annotations

import math
import unittest

from blochspheresim.bloch_state import BlochState
from blochspheresim.config import AxisArrow
from blochspheresim.field_arrows import (
    ARROW_OPACITY,
    CENTER_FADE_RADIUS_SCALE,
    FieldArrows,
)


class FieldArrowLayoutTest(unittest.TestCase):
    """Arrow placement and thickness follow the configured geometry."""

    def testLayoutSpacingMatchesLength(self) -> None:
        """Space six arrows with gaps equal to their length."""
        arrows = FieldArrows(AxisArrow())
        arrows.advance(BlochState(b_z=3.0, b_1=0.0), 0.0)
        z_arrows = [arrow for arrow in arrows.getArrows(False) if arrow.family == "z"]

        self.assertEqual(len(z_arrows), 6)
        length = 0.95 / 6.0
        for arrow in z_arrows:
            self.assertAlmostEqual(arrow.length, length, places=12)

        positions = sorted(arrow.center[2] for arrow in z_arrows)
        for first, second in zip(positions, positions[1:]):
            self.assertAlmostEqual(second - first, 2.0 * length, places=12)

    def testPhaseAdvancesByMagnitudeAndSpeed(self) -> None:
        """Shift every arrow by magnitude times animspeed times dt_sim."""
        config = AxisArrow(animspeed=0.5)
        arrows = FieldArrows(config)
        state = BlochState(b_z=2.0, b_1=0.0)
        arrows.advance(state, 0.0)
        before = sorted(arrow.center[2] for arrow in arrows.getArrows(False) if arrow.family == "z")

        arrows.advance(state, 0.1)
        after = sorted(arrow.center[2] for arrow in arrows.getArrows(False) if arrow.family == "z")

        span = 2.0 * (1.0 - config.end_inset)
        expected = sorted(((value - span / 2.0 + 0.1 + span / 2.0) % span) - span / 2.0 for value in before)
        for actual, target in zip(after, expected):
            self.assertAlmostEqual(actual, target, places=10)

    def testNegativeFieldReversesDirectionAndPhase(self) -> None:
        """Point and move arrows in the negative direction when the field is negative."""
        arrows = FieldArrows(AxisArrow(animspeed=1.0))
        state = BlochState(b_z=-2.0, b_1=0.0)
        arrows.advance(state, 0.0)
        before = sorted(arrow.center[2] for arrow in arrows.getArrows(False) if arrow.family == "z")

        arrows.advance(state, 0.1)
        after = [arrow for arrow in arrows.getArrows(False) if arrow.family == "z"]

        for arrow in after:
            self.assertEqual(arrow.axis, (0.0, 0.0, -1.0))
        span = 2.0 * (1.0 - 0.05)
        shifted = sorted(((value + span / 2.0 - 0.2) % span) - span / 2.0 for value in before)
        for arrow, expected in zip(sorted(after, key=lambda item: item.center[2]), shifted):
            self.assertAlmostEqual(arrow.center[2], expected, places=10)

    def testThicknessScalesWithSqrtAndClamps(self) -> None:
        """Map field magnitude through sqrt and clamp to configured radii."""
        config = AxisArrow(min_thickness=0.008, max_thickness=0.03)
        cases = ((4.0, 0.02), (0.1, 0.008), (10.0, 0.03))
        for field, expected_radius in cases:
            with self.subTest(field=field):
                arrows = FieldArrows(config)
                arrows.advance(BlochState(b_z=field, b_1=0.0), 0.0)
                z_arrow = next(arrow for arrow in arrows.getArrows(False) if arrow.family == "z")
                self.assertAlmostEqual(z_arrow.radius, expected_radius, places=10)

    def testZeroFieldHidesFamily(self) -> None:
        """Draw no arrows for a family whose field magnitude is zero."""
        arrows = FieldArrows(AxisArrow())
        arrows.advance(BlochState(b_z=0.0, b_1=0.0), 0.0)
        self.assertEqual(arrows.getArrows(False), [])

        arrows.advance(BlochState(b_z=3.0, b_1=0.0), 0.0)
        families = {arrow.family for arrow in arrows.getArrows(False)}
        self.assertEqual(families, {"z"})


class FieldArrowFadeTest(unittest.TestCase):
    """Endpoint and central fades follow their configured regions."""

    def testEndpointFadeReachesZeroAtInsetLimit(self) -> None:
        """Fade linearly from full opacity to zero over the endpoint fade band."""
        config = AxisArrow(
            count=1,
            end_inset=0.05,
            fade_length=0.15,
            center_opacity=ARROW_OPACITY,
            animspeed=1.0,
        )
        arrows = FieldArrows(config)
        state = BlochState(b_z=1.0, b_1=0.0)
        arrows.advance(state, 0.0)

        arrows.advance(state, 0.85)
        arrow = next(arrow for arrow in arrows.getArrows(False) if arrow.family == "z")
        coordinate = arrow.center[2]
        expected = (0.95 - abs(coordinate)) / 0.15 * ARROW_OPACITY
        self.assertAlmostEqual(arrow.alpha, expected, places=10)
        self.assertLess(arrow.alpha, ARROW_OPACITY)

        arrows.advance(state, 0.1)
        arrow = next(arrow for arrow in arrows.getArrows(False) if arrow.family == "z")
        self.assertAlmostEqual(abs(arrow.center[2]), 0.95, places=10)
        self.assertEqual(arrow.alpha, 0.0)

        arrows.advance(state, 0.1)
        arrow = next(arrow for arrow in arrows.getArrows(False) if arrow.family == "z")
        self.assertAlmostEqual(abs(arrow.center[2]), 0.85, places=10)

    def testCenterFadeInterpolatesBetweenFloors(self) -> None:
        """Fade from center_opacity at arrow length to ARROW_OPACITY at 1.25x."""
        config = AxisArrow(center_opacity=0.05, animspeed=1.0)
        arrows = FieldArrows(config)
        state = BlochState(b_z=3.0, b_1=0.0)
        arrows.advance(state, 0.0)
        z_arrows = [arrow for arrow in arrows.getArrows(False) if arrow.family == "z"]
        length = 0.95 / 6.0

        inner = [arrow for arrow in z_arrows if math.isclose(abs(arrow.center[2]), length)]
        outer = [arrow for arrow in z_arrows if abs(arrow.center[2]) > length * CENTER_FADE_RADIUS_SCALE]
        self.assertTrue(inner)
        self.assertTrue(outer)
        self.assertAlmostEqual(inner[0].alpha, 0.05, places=10)
        self.assertAlmostEqual(outer[0].alpha, ARROW_OPACITY, places=10)

        target = 1.125 * length
        delta = target - length
        arrows.advance(state, delta / 3.0)
        z_arrows = [arrow for arrow in arrows.getArrows(False) if arrow.family == "z"]
        middle = min(z_arrows, key=lambda arrow: abs(abs(arrow.center[2]) - target))
        self.assertAlmostEqual(abs(middle.center[2]), target, places=6)
        expected = 0.05 + (ARROW_OPACITY - 0.05) * 0.5
        self.assertAlmostEqual(middle.alpha, expected, places=6)


class FieldArrowFrameTest(unittest.TestCase):
    """Lab and rotating field mappings follow the agreed physics conventions."""

    def testLabRfUsesInstantaneousFieldAlongX(self) -> None:
        """Point lab RF arrows along signed x with magnitude 2*b_1*cos(...)."""
        state = BlochState(gamma=1.0, b_z=3.0, b_1=0.5, rf_phase=0.0, rwa=True)
        state.lab_time = 0.0
        arrows = FieldArrows(AxisArrow())
        arrows.advance(state, 0.0)
        rf_arrow = next(arrow for arrow in arrows.getArrows(False) if arrow.family == "rf")
        self.assertEqual(rf_arrow.axis, (1.0, 0.0, 0.0))
        self.assertAlmostEqual(rf_arrow.radius, 0.01 * math.sqrt(1.0), places=10)

        state.lab_time = math.pi / 3.0
        arrows.advance(state, 0.0)
        rf_arrow = next(arrow for arrow in arrows.getArrows(False) if arrow.family == "rf")
        self.assertEqual(rf_arrow.axis, (-1.0, 0.0, 0.0))
        expected_radius = 0.01 * math.sqrt(abs(2.0 * 0.5 * math.cos(3.0 * math.pi / 3.0)))
        self.assertAlmostEqual(rf_arrow.radius, expected_radius, places=10)

    def testRotatingRwaTrueUsesEffectiveAxis(self) -> None:
        """Use the static RWA drive axis and magnitude |b_1|."""
        state = BlochState(b_z=3.0, b_1=0.5, rf_phase=math.pi / 2.0, rwa=True)
        arrows = FieldArrows(AxisArrow(min_thickness=0.001))
        arrows.advance(state, 0.0)
        rf_arrow = next(arrow for arrow in arrows.getArrows(True) if arrow.family == "rf")
        self.assertAlmostEqual(rf_arrow.axis[0], 0.0, places=12)
        self.assertAlmostEqual(rf_arrow.axis[1], 1.0, places=12)
        self.assertAlmostEqual(rf_arrow.center[0], 0.0, places=12)
        self.assertAlmostEqual(rf_arrow.radius, 0.01 * math.sqrt(0.5), places=10)

    def testRotatingRwaFalseUsesCounterRotatingTransform(self) -> None:
        """Apply Rz(-frame_phase) to the instantaneous lab RF field."""
        state = BlochState(gamma=1.0, b_z=3.0, b_1=2.0, rf_phase=0.0, rwa=False)
        state.lab_time = 1.0
        state.frame_phase = 1.0
        arrows = FieldArrows(AxisArrow())
        arrows.advance(state, 0.0)
        rf_arrow = next(arrow for arrow in arrows.getArrows(True) if arrow.family == "rf")
        scalar = 2.0 * 2.0 * math.cos(3.0 * 1.0)
        sign = 1.0 if scalar > 0.0 else -1.0
        expected_direction = (
            sign * math.cos(1.0),
            -sign * math.sin(1.0),
            0.0,
        )
        for actual, expected in zip(rf_arrow.axis, expected_direction):
            self.assertAlmostEqual(actual, expected, places=12)
        self.assertAlmostEqual(rf_arrow.radius, 0.01 * math.sqrt(abs(scalar)), places=10)

    def testFramesAdvanceIndependently(self) -> None:
        """Track separate phases for lab and rotating arrow sets."""
        state = BlochState(gamma=1.0, b_z=3.0, b_1=0.5, rf_phase=0.0, rwa=True)
        arrows = FieldArrows(AxisArrow(animspeed=1.0))
        arrows.advance(state, 0.0)
        lab_before = next(arrow for arrow in arrows.getArrows(False) if arrow.family == "rf")
        rotating_before = next(arrow for arrow in arrows.getArrows(True) if arrow.family == "rf")

        arrows.advance(state, 0.1)
        lab_after = next(arrow for arrow in arrows.getArrows(False) if arrow.family == "rf")
        rotating_after = next(arrow for arrow in arrows.getArrows(True) if arrow.family == "rf")

        self.assertNotAlmostEqual(lab_after.center[0], lab_before.center[0], places=6)
        self.assertNotAlmostEqual(rotating_after.center[0], rotating_before.center[0], places=6)
        self.assertAlmostEqual(lab_after.center[0] - lab_before.center[0], 0.1, places=6)
        self.assertAlmostEqual(rotating_after.center[0] - rotating_before.center[0], 0.05, places=6)


class FieldArrowLifecycleTest(unittest.TestCase):
    """Reset and config reload keep arrow state coherent."""

    def testResetRestoresCenteredLayout(self) -> None:
        """Return to the initial centered arrow phases."""
        state = BlochState(b_z=3.0, b_1=3.0)
        arrows = FieldArrows(AxisArrow(animspeed=1.0))
        arrows.advance(state, 0.0)
        initial = [(arrow.family, arrow.center) for arrow in arrows.getArrows(False)]
        arrows.advance(state, 0.2)
        self.assertNotEqual(
            [(arrow.family, arrow.center) for arrow in arrows.getArrows(False)],
            initial,
        )
        arrows.reset()
        arrows.advance(state, 0.0)
        self.assertEqual([(arrow.family, arrow.center) for arrow in arrows.getArrows(False)], initial)

    def testApplyConfigPreservesPhasesAndCount(self) -> None:
        """Keep phases across reloads and update count and thickness live."""
        state = BlochState(b_z=3.0, b_1=0.0)
        arrows = FieldArrows(AxisArrow(animspeed=1.0))
        arrows.advance(state, 0.1)
        before = sorted(arrow.center[2] for arrow in arrows.getArrows(False) if arrow.family == "z")

        same_count = AxisArrow(animspeed=2.0)
        arrows.applyConfig(same_count)
        arrows.advance(state, 0.0)
        preserved = sorted(arrow.center[2] for arrow in arrows.getArrows(False) if arrow.family == "z")
        self.assertEqual(preserved, before)

        new_config = AxisArrow(animspeed=2.0, count=3, min_thickness=0.01, max_thickness=0.02)
        arrows.applyConfig(new_config)
        arrows.advance(state, 0.0)
        after = sorted(arrow.center[2] for arrow in arrows.getArrows(False) if arrow.family == "z")
        self.assertEqual(len(after), 3)
        for arrow in arrows.getArrows(False):
            self.assertAlmostEqual(arrow.radius, 0.0173205, places=6)
        self.assertNotEqual(before, after)


if __name__ == "__main__":
    unittest.main()
