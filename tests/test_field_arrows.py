"""Tests for normalized B-field arrow geometry and reference-frame mapping."""

from __future__ import annotations

import math
import unittest

from blochspheresim.bloch_state import BlochState
from blochspheresim.config import AxisArrow
from blochspheresim.field_arrows import FieldArrow, FieldArrows
from blochspheresim.renderer import Renderer


def _unit(vector: tuple[float, float, float]) -> tuple[float, float, float]:
    """Return the unit vector in the direction of a nonzero 3-vector."""
    magnitude = math.sqrt(
        vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]
    )
    return vector[0] / magnitude, vector[1] / magnitude, vector[2] / magnitude


class FieldArrowTestCase(unittest.TestCase):
    """Shared helpers for arrow-family lookup and geometry assertions."""

    def getFamily(self, arrows: FieldArrows, rotating: bool, family: str):
        """Return the single arrow of one family in a reference frame."""
        matches = [
            arrow
            for arrow in arrows.getArrows(rotating)
            if arrow.family == family
        ]
        self.assertEqual(len(matches), 1)
        return matches[0]

    def assertTailAtOrigin(self, arrow) -> None:
        """Check that the arrow spans from the origin to direction times length."""
        for index in range(3):
            tail = arrow.center[index] - arrow.axis[index] * arrow.length / 2.0
            tip = arrow.center[index] + arrow.axis[index] * arrow.length / 2.0
            self.assertAlmostEqual(tail, 0.0, places=12)
            self.assertAlmostEqual(tip, arrow.axis[index] * arrow.length, places=12)

    def assertVector(self, arrow, expected_axis, expected_length: float) -> None:
        """Check unit direction, length, and origin anchoring."""
        magnitude = math.sqrt(sum(component * component for component in arrow.axis))
        self.assertAlmostEqual(magnitude, 1.0, places=12)
        for actual, expected in zip(arrow.axis, expected_axis):
            self.assertAlmostEqual(actual, expected, places=12)
        self.assertAlmostEqual(arrow.length, expected_length, places=12)
        self.assertTailAtOrigin(arrow)

    def assertGeometry(self, arrow, config: AxisArrow) -> None:
        """Check config geometry and the hardcoded arrow opacity."""
        self.assertEqual(arrow.cylinder_thickness, config.cylinder_thickness)
        self.assertEqual(arrow.cone_thickness, config.cone_thickness)
        self.assertEqual(arrow.cylinder_cone_ratio, config.cylinder_cone_ratio)
        self.assertAlmostEqual(arrow.alpha, 0.67, places=12)


class FieldArrowZTest(FieldArrowTestCase):
    """Z arrows follow signed `b_z`, normalization, and upper-bound clamping."""

    def testSignedDirectionLengthAndOrigin(self) -> None:
        """Point along signed z and normalize by the slider upper bound."""
        b_z_limit = 8.0
        multiplier = 0.75
        config = AxisArrow(b_z_length_multiplier=multiplier)
        arrows = FieldArrows(config, b_z_limit, 0.5)
        for b_z in (0.25 * b_z_limit, -0.5 * b_z_limit):
            with self.subTest(b_z=b_z):
                arrows.update(BlochState(b_z=b_z, b_1=0.0))
                sign = 1.0 if b_z > 0.0 else -1.0
                for rotating in (False, True):
                    arrow = self.getFamily(arrows, rotating, "z")
                    self.assertVector(
                        arrow,
                        (0.0, 0.0, sign),
                        abs(b_z) / b_z_limit * multiplier,
                    )

    def testMagnitudeClampsAtSliderUpperBound(self) -> None:
        """Cap normalized Z length at the configured multiplier once above the bound."""
        b_z_limit = 8.0
        config = AxisArrow(b_z_length_multiplier=0.6)
        arrows = FieldArrows(config, b_z_limit, 0.5)
        for b_z in (b_z_limit, 2.0 * b_z_limit):
            with self.subTest(b_z=b_z):
                arrows.update(BlochState(b_z=b_z, b_1=0.0))
                for rotating in (False, True):
                    arrow = self.getFamily(arrows, rotating, "z")
                    self.assertVector(
                        arrow,
                        (0.0, 0.0, 1.0),
                        config.b_z_length_multiplier,
                    )


class FieldArrowVisibilityTest(FieldArrowTestCase):
    """Zero fields or zero multipliers hide their arrow families."""

    def testZeroFieldsHideBothFamilies(self) -> None:
        """Draw nothing when both field components vanish."""
        arrows = FieldArrows(AxisArrow(), 8.0, 0.5)
        arrows.update(BlochState(b_z=0.0, b_1=0.0))
        for rotating in (False, True):
            self.assertEqual(arrows.getArrows(rotating), [])

    def testZeroMultiplierHidesOnlyItsFamily(self) -> None:
        """Hide each family independently when its length multiplier is zero."""
        cases = (
            (0.5, 0.0, {"z"}),
            (0.0, 0.5, {"xy"}),
            (0.0, 0.0, set()),
        )
        for b_z_multiplier, b_1_multiplier, expected in cases:
            with self.subTest(b_z_multiplier=b_z_multiplier, b_1_multiplier=b_1_multiplier):
                config = AxisArrow(
                    b_z_length_multiplier=b_z_multiplier,
                    b_1_length_multiplier=b_1_multiplier,
                )
                arrows = FieldArrows(config, 8.0, 0.5)
                arrows.update(BlochState(b_z=4.0, b_1=0.25))
                for rotating in (False, True):
                    families = {arrow.family for arrow in arrows.getArrows(rotating)}
                    self.assertEqual(families, expected)


class FieldArrowRenderVisibilityTest(unittest.TestCase):
    """Zero-length arrows emit no render geometry."""

    def testZeroLengthArrowProducesNoVertices(self) -> None:
        """Hide an arrow whose length is exactly zero at the render boundary."""
        renderer = Renderer.__new__(Renderer)
        arrow = FieldArrow(
            family="xy",
            center=(0.0, 0.0, 0.0),
            axis=(1.0, 0.0, 0.0),
            length=0.0,
            cylinder_thickness=0.01,
            cone_thickness=0.02,
            cylinder_cone_ratio=3.0,
            alpha=0.25,
        )
        self.assertEqual(renderer._buildArrowVertices([arrow]), [])


class FieldArrowLabXyTest(FieldArrowTestCase):
    """Lab-frame XY arrows follow the instantaneous carrier field."""

    def testUsesCombinedCarrierPhaseAndSign(self) -> None:
        """Point the lab XY arrow along signed x using `frame_phase + rf_phase`."""
        b_1_limit = 0.8
        multiplier = 0.6
        arrows = FieldArrows(
            AxisArrow(b_1_length_multiplier=multiplier),
            10.0,
            b_1_limit,
        )
        rf_phase = 0.4
        b_1 = 0.5 * b_1_limit
        for total_phase in (math.pi / 3.0, 2.0 * math.pi / 3.0):
            with self.subTest(total_phase=total_phase):
                state = BlochState(b_z=2.0, b_1=b_1, rf_phase=rf_phase, rwa=True)
                state.frame_phase = total_phase - rf_phase
                scalar = b_1 * math.cos(total_phase)
                arrows.update(state)
                arrow = self.getFamily(arrows, False, "xy")
                expected_axis = (1.0 if scalar > 0.0 else -1.0, 0.0, 0.0)
                self.assertVector(
                    arrow,
                    expected_axis,
                    abs(scalar) / b_1_limit * multiplier,
                )


class FieldArrowRotatingXyTest(FieldArrowTestCase):
    """Rotating-frame XY arrows use doubled RWA or the projected lab field."""

    def testRwaUsesDoubledDriveVector(self) -> None:
        """Show the RWA drive at `b_1` magnitude, not the effective `b_1 / 2`."""
        b_1_limit = 0.4
        multiplier = 0.75
        rf_phase = 1.1
        config = AxisArrow(b_1_length_multiplier=multiplier)
        arrows = FieldArrows(config, 8.0, b_1_limit)
        expected_axis = (math.cos(rf_phase), -math.sin(rf_phase), 0.0)
        for b_1 in (0.5 * b_1_limit, b_1_limit):
            with self.subTest(b_1=b_1):
                state = BlochState(b_z=3.0, b_1=b_1, rf_phase=rf_phase, rwa=True)
                state.frame_phase = 0.9
                arrows.update(state)
                arrow = self.getFamily(arrows, True, "xy")
                self.assertAlmostEqual(arrow.axis[2], 0.0, places=12)
                self.assertNotAlmostEqual(abs(arrow.axis[0]), 1.0, places=6)
                self.assertVector(
                    arrow,
                    expected_axis,
                    b_1 / b_1_limit * multiplier,
                )

                state.frame_phase = 2.1
                arrows.update(state)
                self.assertEqual(self.getFamily(arrows, True, "xy"), arrow)

    def testFullModelAndZeroCarrierProjectLabField(self) -> None:
        """Rotate the lab field by `frame_phase` for the full model and `b_z == 0`."""
        b_1_limit = 0.6
        multiplier = 0.8
        rf_phase = 0.4
        frame_phase = 1.25
        b_1 = 0.5 * b_1_limit
        for rwa, b_z in ((False, 3.0), (True, 0.0), (False, 0.0)):
            with self.subTest(rwa=rwa, b_z=b_z):
                state = BlochState(b_z=b_z, b_1=b_1, rf_phase=rf_phase, rwa=rwa)
                state.frame_phase = frame_phase
                scalar = b_1 * math.cos(frame_phase + rf_phase)
                rotating_vector = (
                    scalar * math.cos(frame_phase),
                    scalar * math.sin(frame_phase),
                    0.0,
                )
                arrows = FieldArrows(
                    AxisArrow(b_1_length_multiplier=multiplier),
                    8.0,
                    b_1_limit,
                )
                arrows.update(state)

                rotating_arrow = self.getFamily(arrows, True, "xy")
                expected_length = abs(scalar) / b_1_limit * multiplier
                self.assertNotEqual(rotating_arrow.axis, (1.0, 0.0, 0.0))
                self.assertVector(
                    rotating_arrow,
                    _unit(rotating_vector),
                    expected_length,
                )

                lab_arrow = self.getFamily(arrows, False, "xy")
                lab_axis = (1.0 if scalar > 0.0 else -1.0, 0.0, 0.0)
                self.assertVector(lab_arrow, lab_axis, expected_length)


class FieldArrowConfigTest(FieldArrowTestCase):
    """Arrow config edits update lengths and geometry without changing fields."""

    def testApplyConfigUpdatesMultipliersAndGeometryLive(self) -> None:
        """Apply new multipliers, thicknesses, ratio, and opacity live."""
        first = AxisArrow(
            b_z_length_multiplier=0.9,
            b_1_length_multiplier=0.8,
            cylinder_thickness=0.011,
            cone_thickness=0.021,
            cylinder_cone_ratio=2.5,
        )
        second = AxisArrow(
            b_z_length_multiplier=0.45,
            b_1_length_multiplier=0.3,
            cylinder_thickness=0.014,
            cone_thickness=0.028,
            cylinder_cone_ratio=4.0,
        )
        state = BlochState(b_z=4.0, b_1=0.3, rf_phase=0.2, rwa=True)
        state.frame_phase = 0.7
        arrows = FieldArrows(first, 8.0, 0.5)
        arrows.update(state)
        before: dict[tuple[bool, str], float] = {}
        for rotating in (False, True):
            for family in ("z", "xy"):
                arrow = self.getFamily(arrows, rotating, family)
                self.assertGeometry(arrow, first)
                before[rotating, family] = arrow.length

        arrows.applyConfig(second)
        arrows.update(state)
        length_scales = {
            "z": second.b_z_length_multiplier / first.b_z_length_multiplier,
            "xy": second.b_1_length_multiplier / first.b_1_length_multiplier,
        }
        for rotating in (False, True):
            for family in ("z", "xy"):
                arrow = self.getFamily(arrows, rotating, family)
                self.assertGeometry(arrow, second)
                self.assertAlmostEqual(
                    arrow.length / before[rotating, family],
                    length_scales[family],
                    places=12,
                )


if __name__ == "__main__":
    unittest.main()
