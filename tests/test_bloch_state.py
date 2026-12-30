"""Tests for the Bloch-vector physics."""

from __future__ import annotations

import math
import unittest

from blochspheresim.bloch_state import BlochState


def _angleDegrees(
    first: tuple[float, float, float],
    second: tuple[float, float, float],
) -> float:
    """Return the angle between two unit vectors in degrees."""
    dot = sum(a * b for a, b in zip(first, second))
    return math.degrees(math.acos(max(-1.0, min(1.0, dot))))


class RwaTest(unittest.TestCase):
    """Rotating-wave evolution is exact and dt-independent."""

    def testNormStaysUnit(self) -> None:
        """Keep the vector unit-length through the evolution."""
        state = BlochState(integration_steps_per_period=64)
        for dt in (0.001, 0.37, 2.5, 11.0):
            state.advanceTime(dt)
            self.assertAlmostEqual(_length(state.getVector()), 1.0, places=12)

    def testOneStepEqualsManySteps(self) -> None:
        """Match one large step to many small steps."""
        single = BlochState()
        single.advanceTime(1.234)

        many = BlochState()
        for _ in range(100):
            many.advanceTime(0.01234)

        self.assertLess(_angleDegrees(single.getVector(), many.getVector()), 1e-7)
        self.assertAlmostEqual(single.lab_time, many.lab_time, places=12)

    def testPureLarmorRotatingViewIsStationary(self) -> None:
        """Cancel pure Larmor precession in the rotating view."""
        state = BlochState(b_z=3.0, b_1=0.0)
        state.theta = math.pi / 2.0
        state.phi = 0.0

        state.advanceTime(0.7)

        rotating = state.getDisplayVector(True)
        self.assertLess(_angleDegrees(rotating, (1.0, 0.0, 0.0)), 1e-6)

        expected = (math.cos(-3.0 * 0.7), math.sin(-3.0 * 0.7), 0.0)
        self.assertLess(_angleDegrees(state.getVector(), expected), 1e-6)
        self.assertAlmostEqual(state.frame_phase, 3.0 * 0.7, places=12)

    def testRabiPiPulseFlipsZ(self) -> None:
        """Flip the state after a Rabi pi pulse."""
        state = BlochState(b_z=3.0, b_1=0.3)
        rabi_rate = 0.5 * state.gamma * state.b_1
        state.advanceTime(math.pi / rabi_rate)

        self.assertAlmostEqual(state.getVector()[2], -1.0, places=9)

    def testRfPhaseSelectsDriveAxis(self) -> None:
        """Drive about the -y' axis when the RF phase is pi/2."""
        state = BlochState(b_z=3.0, b_1=0.3, rf_phase=math.pi / 2.0)
        rabi_rate = 0.5 * state.gamma * state.b_1
        state.advanceTime((math.pi / 2.0) / rabi_rate)

        rotating = state.getDisplayVector(True)
        self.assertLess(_angleDegrees(rotating, (1.0, 0.0, 0.0)), 1e-9)

    def testRfPhaseSelectsExpectedAxisForOtherPhase(self) -> None:
        """Rotate toward the expected transverse direction for a general phase."""
        phase = math.pi / 3.0
        state = BlochState(b_z=3.0, b_1=0.3, rf_phase=phase)
        rabi_rate = 0.5 * state.gamma * state.b_1
        state.advanceTime((math.pi / 2.0) / rabi_rate)

        expected = (math.sin(phase), math.cos(phase), 0.0)
        rotating = state.getDisplayVector(True)
        self.assertLess(_angleDegrees(rotating, expected), 1e-9)

    def testFramePhaseAccumulatesAcrossFieldChange(self) -> None:
        """Accumulate frame phase across a field edit."""
        state = BlochState()
        state.advanceTime(0.1)
        self.assertAlmostEqual(state.frame_phase, 0.3, places=12)

        state.setFields(1.0, 1.0, 0.3, 0.0, True, 512)
        state.advanceTime(0.1)
        self.assertAlmostEqual(state.frame_phase, 0.4, places=12)

    def testNonPositiveTimeIsNoOp(self) -> None:
        """Ignore zero, negative, and non-finite time steps."""
        state = BlochState()
        initial = state.getVector()
        for dt in (0.0, -1.0, float("nan"), float("inf")):
            state.advanceTime(dt)
        self.assertEqual(state.getVector(), initial)
        self.assertEqual(state.lab_time, 0.0)


class RelaxationOffTest(unittest.TestCase):
    """Infinite relaxation times leave the state unchanged."""

    def testInfiniteTimesSkipRelaxation(self) -> None:
        """Preserve vector, radius, and phases when both times are infinite."""
        state = BlochState(t1=float("inf"), t2=float("inf"))
        state.r = 0.5
        state.theta = 1.2
        state.phi = 0.4
        before = (state.r, state.theta, state.phi)
        state.advanceT1T2(3.0)
        self.assertEqual((state.r, state.theta, state.phi), before)


class FullModelTest(unittest.TestCase):
    """Full-model integration matches the exact model in its limits."""

    def testNormStaysUnit(self) -> None:
        """Keep the vector unit-length through the evolution."""
        state = BlochState(rwa=False, integration_steps_per_period=64)
        for dt in (0.001, 0.37, 2.5):
            state.advanceTime(dt)
            self.assertAlmostEqual(_length(state.getVector()), 1.0, places=12)

    def testOneStepEqualsManySteps(self) -> None:
        """Match one large step to many small steps."""
        single = BlochState(rwa=False)
        single.advanceTime(0.2)

        many = BlochState(rwa=False)
        for _ in range(200):
            many.advanceTime(0.001)

        self.assertLess(_angleDegrees(single.getVector(), many.getVector()), 1e-6)

    def testConvergence(self) -> None:
        """Converge as the integration step count grows."""
        coarse = BlochState(rwa=False, integration_steps_per_period=128)
        fine = BlochState(rwa=False, integration_steps_per_period=4096)
        coarse.advanceTime(10.0)
        fine.advanceTime(10.0)

        self.assertLess(_angleDegrees(coarse.getVector(), fine.getVector()), 0.01)

    def testStaticFieldLimit(self) -> None:
        """Rotate exactly about a static field when b_z is zero."""
        for rwa in (True, False):
            for rf_phase in (0.0, math.pi / 3.0):
                with self.subTest(rwa=rwa, rf_phase=rf_phase):
                    state = BlochState(b_z=0.0, b_1=0.3, rf_phase=rf_phase, rwa=rwa)
                    magnitude = abs(state.b_1 * math.cos(rf_phase))
                    state.advanceTime(math.pi / (state.gamma * magnitude))
                    self.assertAlmostEqual(state.getVector()[2], -1.0, places=9)

    def testDiffersFromRwaByCounterRotatingTerm(self) -> None:
        """Show the counter-rotating difference shrinking with b_1."""
        full = BlochState(rwa=False)
        approximate = BlochState(rwa=True)
        full.advanceTime(10.0)
        approximate.advanceTime(10.0)

        difference = _angleDegrees(full.getVector(), approximate.getVector())
        self.assertGreater(difference, 0.0)

        weak_full = BlochState(b_1=0.03, rwa=False)
        weak_approximate = BlochState(b_1=0.03, rwa=True)
        weak_full.advanceTime(10.0)
        weak_approximate.advanceTime(10.0)
        weak_difference = _angleDegrees(weak_full.getVector(), weak_approximate.getVector())
        self.assertGreater(weak_difference, 0.0)
        self.assertLess(weak_difference, difference)

    def testFullAndRwaAgreeAtNonzeroRfPhase(self) -> None:
        """Match corrected RWA and full models for weak drives at general phases."""
        for rf_phase in (math.pi / 2.0, math.pi / 3.0, 2.0):
            with self.subTest(rf_phase=rf_phase):
                full = BlochState(b_z=3.0, b_1=0.03, rf_phase=rf_phase, rwa=False)
                approximate = BlochState(b_z=3.0, b_1=0.03, rf_phase=rf_phase, rwa=True)
                full.advanceTime(20.0)
                approximate.advanceTime(20.0)
                difference = _angleDegrees(full.getVector(), approximate.getVector())
                self.assertLess(difference, 1.0)

    def testFullModelCarriesAccumulatedPhaseAcrossFieldEdits(self) -> None:
        """Keep full-model phase continuous when gamma or b_z changes live."""
        state = BlochState(gamma=1.0, b_z=3.0, b_1=0.3, rf_phase=0.7, rwa=False)
        state.advanceTime(0.1)
        first_phase = state.frame_phase
        snapshot = (state.theta, state.phi, state.lab_time)

        new_gamma, new_b_z = 2.0, 1.0
        state.setFields(new_gamma, new_b_z, 0.3, 0.7, False, 512)
        state.advanceTime(0.1)

        expected_phase = first_phase + new_gamma * new_b_z * 0.1
        self.assertAlmostEqual(state.frame_phase, expected_phase, places=12)

        reference = BlochState(
            gamma=new_gamma,
            b_z=new_b_z,
            b_1=0.3,
            rf_phase=0.7,
            rwa=False,
        )
        reference.theta, reference.phi, reference.lab_time = snapshot
        reference.frame_phase = first_phase
        reference.advanceTime(0.1)
        self.assertLess(
            _angleDegrees(state.getVector(), reference.getVector()),
            1e-7,
        )

    def testEditingBzToZeroFreezesPhaseAndUsesAccumulatedField(self) -> None:
        """Use the accumulated phase and exact static field after a live b_z edit."""
        for rwa in (True, False):
            with self.subTest(rwa=rwa):
                state = BlochState(gamma=1.0, b_z=3.0, b_1=0.3, rf_phase=0.4, rwa=rwa)
                state.advanceTime(0.1)
                phase = state.frame_phase
                vector = state.getVector()

                state.setFields(1.0, 0.0, 0.3, 0.4, rwa, 512)
                state.advanceTime(0.2)

                self.assertAlmostEqual(state.frame_phase, phase, places=12)
                field_scalar = 0.3 * math.cos(phase + 0.4)
                angle = -state.gamma * field_scalar * 0.2
                x, y, z = vector
                cosine = math.cos(angle)
                sine = math.sin(angle)
                expected = (x, y * cosine - z * sine, y * sine + z * cosine)
                self.assertLess(_angleDegrees(state.getVector(), expected), 1e-9)

    def testResetClearsAccumulatedPhase(self) -> None:
        """Reset the state while keeping field settings and clearing phases."""
        state = BlochState(gamma=1.0, b_z=3.0, b_1=0.3, rf_phase=0.4, rwa=True)
        state.advanceTime(0.5)
        self.assertNotEqual(state.frame_phase, 0.0)
        state.reset()

        self.assertEqual(state.frame_phase, 0.0)
        self.assertEqual(state.lab_time, 0.0)
        self.assertAlmostEqual(state.getVector()[2], 1.0, places=12)
        self.assertEqual(state.b_z, 3.0)
        self.assertEqual(state.rf_phase, 0.4)

    def testZeroFieldIsNoOp(self) -> None:
        """Do nothing when both fields vanish."""
        for rwa in (True, False):
            with self.subTest(rwa=rwa):
                state = BlochState(b_z=0.0, b_1=0.0, rwa=rwa)
                state.theta = math.pi / 3.0
                state.phi = 0.4
                state.advanceTime(2.0)
                self.assertAlmostEqual(state.theta, math.pi / 3.0, places=12)
                self.assertAlmostEqual(state.phi, 0.4, places=12)


class DualTrajectoryTest(unittest.TestCase):
    """The shadow RWA trajectory tracks continuously across mode switches."""

    def testRwaShadowTracksWhileOffAndAdoptsOnReturn(self) -> None:
        """Resume the exact always-RWA trajectory after switching back on."""
        state = BlochState(b_z=3.0, b_1=0.3, rwa=False)
        control = BlochState(b_z=3.0, b_1=0.3, rwa=True)
        state.advanceTime(1.0)
        control.advanceTime(1.0)

        self.assertGreater(_angleDegrees(state.getVector(), control.getVector()), 0.0)

        state.setFields(1.0, 3.0, 0.3, 0.0, True, 512)
        self.assertLess(_angleDegrees(state.getVector(), control.getVector()), 1e-9)
        self.assertAlmostEqual(state.frame_phase, control.frame_phase, places=12)
        self.assertAlmostEqual(state.lab_time, control.lab_time, places=12)

    def testRepeatedTogglesDoNotAccumulateError(self) -> None:
        """Match a control that stayed RWA on through repeated toggles."""
        state = BlochState(b_z=3.0, b_1=0.3, rwa=True)
        control = BlochState(b_z=3.0, b_1=0.3, rwa=True)
        for cycle in range(12):
            state.advanceTime(0.07)
            control.advanceTime(0.07)
            mode = cycle % 2 == 1
            state.setFields(1.0, 3.0, 0.3, 0.0, mode, 512)
            if mode:
                self.assertLess(
                    _angleDegrees(state.getVector(), control.getVector()),
                    1e-9,
                )
            self.assertAlmostEqual(state.frame_phase, control.frame_phase, places=12)
            self.assertAlmostEqual(state.lab_time, control.lab_time, places=12)

    def testOnToOffLaunchesFromCurrentRwaVector(self) -> None:
        """Discard the old full trajectory and start it from the current RWA state."""
        state = BlochState(b_z=3.0, b_1=0.3, rwa=False)
        state.advanceTime(0.4)
        state.setFields(1.0, 3.0, 0.3, 0.0, True, 512)
        state.advanceTime(0.5)
        state.setFields(1.0, 3.0, 0.3, 0.0, False, 512)

        control = BlochState(b_z=3.0, b_1=0.3, rwa=True)
        control.advanceTime(0.9)
        control.setFields(1.0, 3.0, 0.3, 0.0, False, 512)

        state.advanceTime(0.2)
        control.advanceTime(0.2)
        self.assertLess(_angleDegrees(state.getVector(), control.getVector()), 1e-9)
        self.assertAlmostEqual(state.frame_phase, control.frame_phase, places=12)

    def testShadowCarriesFieldEditsMadeWhileOff(self) -> None:
        """Apply live field edits to both the full and shadow trajectories."""
        state = BlochState(gamma=1.0, b_z=3.0, b_1=0.3, rf_phase=0.4, rwa=False)
        control = BlochState(gamma=1.0, b_z=3.0, b_1=0.3, rf_phase=0.4, rwa=True)
        state.advanceTime(0.2)
        control.advanceTime(0.2)

        state.setFields(1.5, 2.0, 0.15, 0.7, False, 512)
        control.setFields(1.5, 2.0, 0.15, 0.7, True, 512)
        state.advanceTime(0.3)
        control.advanceTime(0.3)

        state.setFields(1.5, 2.0, 0.15, 0.7, True, 512)
        self.assertLess(_angleDegrees(state.getVector(), control.getVector()), 1e-9)
        self.assertAlmostEqual(state.frame_phase, control.frame_phase, places=12)

    def testResetClearsBothTrajectories(self) -> None:
        """Reset the shadow trajectory as well as the active one."""
        state = BlochState(b_z=3.0, b_1=0.3, rwa=False)
        state.advanceTime(1.0)
        state.reset()
        state.setFields(1.0, 3.0, 0.3, 0.0, True, 512)
        self.assertAlmostEqual(state.getVector()[2], 1.0, places=12)
        self.assertEqual(state.frame_phase, 0.0)
        self.assertEqual(state.lab_time, 0.0)

    def testStaticFieldShadowMatchesAcrossModes(self) -> None:
        """Match the exact static-field trajectory after an OFF to ON switch."""
        state = BlochState(b_z=0.0, b_1=0.3, rf_phase=0.4, rwa=False)
        control = BlochState(b_z=0.0, b_1=0.3, rf_phase=0.4, rwa=True)
        state.advanceTime(0.4)
        control.advanceTime(0.4)
        state.setFields(1.0, 0.0, 0.3, 0.4, True, 512)
        self.assertLess(_angleDegrees(state.getVector(), control.getVector()), 1e-9)
        self.assertEqual(state.frame_phase, control.frame_phase)


def _length(vector: tuple[float, float, float]) -> float:
    """Return the Euclidean length of a 3-vector."""
    return math.sqrt(sum(component * component for component in vector))


if __name__ == "__main__":
    unittest.main()
