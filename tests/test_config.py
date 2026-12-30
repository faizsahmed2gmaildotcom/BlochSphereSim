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
        self.assertEqual(config, buildConfig({}))
        self.assertEqual(config.bloch_visuals, BlochVisuals())

    def testMissingKeysUseDefaults(self) -> None:
        """Fill in defaults for absent keys while keeping supplied values."""
        defaults = buildConfig({})
        config = buildConfig({"physics": {"b_z": 5.0}})
        self.assertEqual(config.physics.b_z, 5.0)
        self.assertEqual(config.physics.b_1, defaults.physics.b_1)
        self.assertEqual(config.bloch_visuals, defaults.bloch_visuals)
        self.assertEqual(config.controls, defaults.controls)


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

    def testRelaxationTimesClamp(self) -> None:
        """Clamp T1 and T2 into the slider range [1.0, 1000.0]."""
        clamped = buildConfig({"physics": {"t1": 0.0, "t2": 5000.0}})
        self.assertEqual(clamped.physics.t1, 1.0)
        self.assertEqual(clamped.physics.t2, 1000.0)

        supplied = buildConfig({"physics": {"t1": 12.5, "t2": 250.0}})
        self.assertEqual(supplied.physics.t1, 12.5)
        self.assertEqual(supplied.physics.t2, 250.0)

    def testRelaxationToggleDefaultsFalseAndParsesBoolean(self) -> None:
        """Default relaxation off, accept booleans, and reject non-booleans."""
        self.assertFalse(buildConfig({}).physics.relaxation)
        self.assertTrue(buildConfig({"physics": {"relaxation": True}}).physics.relaxation)
        self.assertFalse(buildConfig({"physics": {"relaxation": False}}).physics.relaxation)
        for value in (1, "true", None):
            with self.subTest(value=value), self.assertRaises(ConfigError):
                buildConfig({"physics": {"relaxation": value}})

    def testNonFiniteRelaxationTimesRejected(self) -> None:
        """Reject infinite or NaN saved T1/T2 values in config files."""
        for key in ("t1", "t2"):
            for value in (float("inf"), float("-inf"), float("nan")):
                with self.subTest(key=key, value=value), self.assertRaises(ConfigError):
                    buildConfig({"physics": {key: value}})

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
        strong = buildConfig({"physics": {"b_z": 1.0, "b_1": 1.0}, "engine": {"rwa": True}})
        self.assertTrue(collectPhysicsWarnings(strong))

        weak = buildConfig({"physics": {"b_z": 1.0, "b_1": 0.01}, "engine": {"rwa": True}})
        self.assertEqual(collectPhysicsWarnings(weak), [])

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
        """Derive trail capacity from the default durations and cadence."""
        visuals = buildConfig({}).bloch_visuals
        self.assertEqual(visuals, BlochVisuals())
        self.assertEqual(computeTrailCapacity(visuals), computeTrailCapacity(BlochVisuals()))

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
        """Fall back to the arrow dataclass defaults when keys are absent."""
        self.assertEqual(buildConfig({}).axis_arrow, AxisArrow())

    def testClampsLengthMultipliers(self) -> None:
        """Clamp both arrow length multipliers into the unit interval."""
        axis_arrow = buildConfig(
            {
                "axis_arrow": {
                    "b_z_length_multiplier": -1.0,
                    "b_1_length_multiplier": 2.0,
                }
            }
        ).axis_arrow
        self.assertEqual(axis_arrow.b_z_length_multiplier, 0.0)
        self.assertEqual(axis_arrow.b_1_length_multiplier, 1.0)

    def testAcceptsPositiveGeometry(self) -> None:
        """Accept positive thickness and cylinder-to-cone ratio values."""
        section = {
            "cylinder_thickness": 0.013,
            "cone_thickness": 0.027,
            "cylinder_cone_ratio": 4.5,
        }
        axis_arrow = buildConfig({"axis_arrow": section}).axis_arrow
        self.assertEqual(axis_arrow.cylinder_thickness, section["cylinder_thickness"])
        self.assertEqual(axis_arrow.cone_thickness, section["cone_thickness"])
        self.assertEqual(axis_arrow.cylinder_cone_ratio, section["cylinder_cone_ratio"])

    def testNonPositiveGeometryRejected(self) -> None:
        """Reject non-positive thicknesses and cylinder-to-cone ratios."""
        for section in (
            {"cylinder_thickness": 0.0},
            {"cone_thickness": -0.01},
            {"cylinder_cone_ratio": 0.0},
        ):
            with self.subTest(section=section), self.assertRaises(ConfigError):
                buildConfig({"axis_arrow": section})

    def testMalformedValuesRaise(self) -> None:
        """Reject wrong types and non-finite numbers in the arrow section."""
        for section in (
            {"cylinder_thickness": "thick"},
            {"cylinder_cone_ratio": True},
            {"b_z_length_multiplier": float("nan")},
            {"b_1_length_multiplier": float("inf")},
        ):
            with self.subTest(section=section), self.assertRaises(ConfigError):
                buildConfig({"axis_arrow": section})

if __name__ == "__main__":
    unittest.main()
