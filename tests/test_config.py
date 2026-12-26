"""Tests for configuration loading, validation, and engine settings."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from blochspheresim.config import (
    AxisArrow,
    BlochVisuals,
    ConfigError,
    MAX_TRAIL_POINTS,
    buildConfig,
    collectPhysicsWarnings,
    collectTrailWarnings,
    computeTrailCapacity,
    loadConfig,
)


class ConfigDefaultsTest(unittest.TestCase):
    """Defaults apply when files or keys are missing."""

    def testMissingFileUsesDefaults(self) -> None:
        """Fall back to defaults when the file does not exist."""
        with tempfile.TemporaryDirectory() as directory:
            config = loadConfig(Path(directory) / "config.yaml")
        self.assertEqual(config.bloch_visuals, BlochVisuals())
        self.assertEqual(config.physics.gamma, 1.0)
        self.assertTrue(config.engine.rwa)
        self.assertEqual(config.engine.timespeed, 1.0)

    def testMissingKeysUseDefaults(self) -> None:
        """Fill in defaults for absent keys."""
        config = buildConfig({"physics": {"b_z": 5.0}})
        self.assertEqual(config.physics.b_z, 5.0)
        self.assertEqual(config.physics.b_1, 0.3)
        self.assertEqual(config.bloch_visuals.latitude_count, 7)
        self.assertEqual(config.controls.default_distance, 3.0)


class ConfigValidationTest(unittest.TestCase):
    """Out-of-range numbers snap or clamp; malformed values raise."""

    def testCountsSnap(self) -> None:
        """Snap latitude to odd and longitude to even."""
        config = buildConfig({"bloch_visuals": {"latitude_count": 8, "longitude_count": 7}})
        self.assertEqual(config.bloch_visuals.latitude_count, 7)
        self.assertEqual(config.bloch_visuals.longitude_count, 6)

        config = buildConfig({"bloch_visuals": {"latitude_count": 0, "longitude_count": 1}})
        self.assertEqual(config.bloch_visuals.latitude_count, 1)
        self.assertEqual(config.bloch_visuals.longitude_count, 2)

    def testVisualClamps(self) -> None:
        """Clamp visual numbers into valid ranges."""
        config = buildConfig(
            {
                "bloch_visuals": {
                    "font_size": 0,
                    "label_offset": -1.0,
                    "max_frame_rate": 0,
                    "latitude_opacity": 3.0,
                }
            }
        )
        visuals = config.bloch_visuals
        self.assertEqual(visuals.font_size, 8)
        self.assertEqual(visuals.label_offset, 0.0)
        self.assertEqual(visuals.max_frame_rate, 1)
        self.assertEqual(visuals.latitude_opacity, 1.0)

    def testTimespeedClampsAndRwaMovedToEngine(self) -> None:
        """Clamp timespeed and read rwa only from the engine section."""
        self.assertEqual(buildConfig({"engine": {"timespeed": 2.0}}).engine.timespeed, 1.0)
        self.assertEqual(buildConfig({"engine": {"timespeed": -1.0}}).engine.timespeed, 0.0)
        self.assertFalse(buildConfig({"engine": {"rwa": False}}).engine.rwa)
        self.assertTrue(buildConfig({"physics": {"rwa": False}}).engine.rwa)

    def testTutorialGeometryClamps(self) -> None:
        """Clamp normalized tutorial centers and enforce positive sizes."""
        config = buildConfig(
            {"tutorials": {"width": 0, "max_height": -5, "center_x": 2.0, "center_y": -1.0}}
        )
        self.assertEqual(config.tutorials.width, 1)
        self.assertEqual(config.tutorials.max_height, 1)
        self.assertEqual(config.tutorials.center_x, 1.0)
        self.assertEqual(config.tutorials.center_y, 0.0)

    def testDefaultDistanceClampedIntoRange(self) -> None:
        """Pull the default distance into the allowed range."""
        config = buildConfig({"controls": {"default_distance": 50.0}})
        self.assertEqual(config.controls.default_distance, config.controls.max_distance)

    def testInvalidDistanceRangeRaises(self) -> None:
        """Reject impossible distance limits."""
        with self.assertRaises(ConfigError):
            buildConfig({"controls": {"min_distance": 5.0, "max_distance": 2.0}})
        with self.assertRaises(ConfigError):
            buildConfig({"controls": {"min_distance": 0.0}})

    def testIntegrationStepsFloor(self) -> None:
        """Enforce the minimum integration step count."""
        config = buildConfig({"physics": {"integration_steps_per_period": 4}})
        self.assertEqual(config.physics.integration_steps_per_period, 16)

    def testMalformedValuesRaise(self) -> None:
        """Reject wrong types and non-finite numbers."""
        malformed = (
            {"physics": {"b_z": "three"}},
            {"engine": {"rwa": 1}},
            {"engine": {"rwa": "yes"}},
            {"bloch_visuals": {"font_size": 12.5}},
            {"bloch_visuals": "wide"},
            {"controls": {"pan_sensitivity": -0.1}},
            {"physics": {"gamma": float("nan")}},
        )
        for mapping in malformed:
            with self.subTest(mapping=mapping), self.assertRaises(ConfigError):
                buildConfig(mapping)

    def testBadYamlRaises(self) -> None:
        """Report invalid YAML as a config error."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text("physics: [unclosed\n", encoding="utf-8")
            with self.assertRaises(ConfigError):
                loadConfig(path)


class PhysicsWarningTest(unittest.TestCase):
    """Warnings flag questionable physics settings."""

    def testStrongDriveWarns(self) -> None:
        """Warn when the drive breaks the rotating-wave assumption."""
        config = buildConfig({"physics": {"b_z": 1.0, "b_1": 0.5}, "engine": {"rwa": True}})
        self.assertTrue(collectPhysicsWarnings(config))

    def testZeroCarrierWarns(self) -> None:
        """Warn about the zero-carrier rotating-wave case."""
        config = buildConfig({"physics": {"b_z": 0.0}, "engine": {"rwa": True}})
        self.assertTrue(collectPhysicsWarnings(config))

    def testDefaultsAreQuiet(self) -> None:
        """Stay silent for the default settings."""
        self.assertEqual(collectPhysicsWarnings(buildConfig({})), [])

    def testSlowFullModelIsQuiet(self) -> None:
        """Stay silent when the full model is fast enough."""
        config = buildConfig({"engine": {"rwa": False}})
        self.assertEqual(collectPhysicsWarnings(config), [])

    def testFastFullModelWarns(self) -> None:
        """Warn when the full model cannot keep up."""
        config = buildConfig({"engine": {"rwa": False}, "physics": {"b_z": 1.0e5}})
        self.assertTrue(collectPhysicsWarnings(config))


class TrailConfigTest(unittest.TestCase):
    """Trail settings validate, clamp, and size their rings."""

    def testDefaults(self) -> None:
        """Use the documented default durations and cadence."""
        visuals = buildConfig({}).bloch_visuals
        self.assertEqual(visuals.trail_solid_duration, 0.5)
        self.assertEqual(visuals.trail_fading_duration, 1.5)
        self.assertAlmostEqual(visuals.trail_sample_interval, 0.016667, places=9)
        self.assertEqual(computeTrailCapacity(visuals), 122)

    def testZeroDurationDisables(self) -> None:
        """Report zero capacity when both durations are zero."""
        visuals = buildConfig(
            {"bloch_visuals": {"trail_solid_duration": 0.0, "trail_fading_duration": 0.0}}
        ).bloch_visuals
        self.assertEqual(computeTrailCapacity(visuals), 0)

    def testDurationsClampAndIntervalFloor(self) -> None:
        """Clamp negative durations and enforce the minimum sampling interval."""
        visuals = buildConfig(
            {
                "bloch_visuals": {
                    "trail_solid_duration": -1.0,
                    "trail_fading_duration": -2.0,
                    "trail_sample_interval": 0.0,
                }
            }
        ).bloch_visuals
        self.assertEqual(visuals.trail_solid_duration, 0.0)
        self.assertEqual(visuals.trail_fading_duration, 0.0)
        self.assertEqual(visuals.trail_sample_interval, 1.0e-4)

    def testCapacityLimitRaisesInterval(self) -> None:
        """Raise the interval and warn when the requested trail is too long."""
        visuals = buildConfig(
            {
                "bloch_visuals": {
                    "trail_solid_duration": 500.0,
                    "trail_fading_duration": 500.0,
                    "trail_sample_interval": 1.0e-4,
                }
            }
        ).bloch_visuals
        self.assertEqual(computeTrailCapacity(visuals), MAX_TRAIL_POINTS)
        self.assertTrue(collectTrailWarnings(visuals))

    def testDefaultsDoNotWarn(self) -> None:
        """Stay silent for the default trail settings."""
        self.assertEqual(collectTrailWarnings(buildConfig({}).bloch_visuals), [])

    def testMalformedTrailValueRaises(self) -> None:
        """Reject non-numeric or non-finite trail settings."""
        for value in ("long", float("nan")):
            with self.subTest(value=value), self.assertRaises(ConfigError):
                buildConfig({"bloch_visuals": {"trail_solid_duration": value}})


class AxisArrowConfigTest(unittest.TestCase):
    """B-field arrow settings validate, clamp, and use documented defaults."""

    def testDefaults(self) -> None:
        """Use the documented arrow defaults when keys are absent."""
        axis_arrow = buildConfig({}).axis_arrow
        self.assertEqual(axis_arrow, AxisArrow())
        self.assertEqual(axis_arrow.animspeed, 0.5)
        self.assertEqual(axis_arrow.count, 6)
        self.assertEqual(axis_arrow.min_thickness, 0.008)
        self.assertEqual(axis_arrow.max_thickness, 0.03)
        self.assertEqual(axis_arrow.end_inset, 0.05)
        self.assertEqual(axis_arrow.fade_length, 0.15)
        self.assertEqual(axis_arrow.center_opacity, 0.05)

    def testClampsSafeValues(self) -> None:
        """Clamp inset, opacity, fade bandwidth, count, and negative speed."""
        axis_arrow = buildConfig(
            {
                "axis_arrow": {
                    "animspeed": -1.0,
                    "count": 0,
                    "end_inset": 2.0,
                    "fade_length": 100.0,
                    "center_opacity": 2.0,
                }
            }
        ).axis_arrow
        self.assertEqual(axis_arrow.animspeed, 0.0)
        self.assertEqual(axis_arrow.count, 1)
        self.assertEqual(axis_arrow.end_inset, 0.49)
        self.assertAlmostEqual(axis_arrow.fade_length, 0.51, places=12)
        self.assertEqual(axis_arrow.center_opacity, 1.0)

    def testThicknessRangeValidation(self) -> None:
        """Reject non-positive or reversed thickness limits."""
        for section in (
            {"min_thickness": 0.0},
            {"max_thickness": -1.0},
            {"min_thickness": 0.05, "max_thickness": 0.02},
        ):
            with self.subTest(section=section), self.assertRaises(ConfigError):
                buildConfig({"axis_arrow": section})

    def testMalformedValuesRaise(self) -> None:
        """Reject wrong types in the arrow config section."""
        for section in (
            {"count": 1.5},
            {"animspeed": "fast"},
            {"center_opacity": float("nan")},
            {"end_inset": True},
        ):
            with self.subTest(section=section), self.assertRaises(ConfigError):
                buildConfig({"axis_arrow": section})


if __name__ == "__main__":
    unittest.main()
