"""Tests for JSON UI specification loading and validation."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from blochspheresim.config import buildConfig
from blochspheresim.ui.config_store import ConfigStore
from blochspheresim.ui.specs import SpecError, loadInteractiveConfigs, loadTutorials


def _writeJson(directory: str, name: str, data: object) -> Path:
    """Write a JSON document and return its path."""
    path = Path(directory) / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class InteractiveConfigTest(unittest.TestCase):
    """Widget bindings validate against the config and JSON schema."""

    def setUp(self) -> None:
        """Create a config store for binding checks."""
        self.store = ConfigStore(buildConfig({}))

    def testValidEntryLoads(self) -> None:
        """Parse one valid slider entry with defaults."""
        with tempfile.TemporaryDirectory() as directory:
            path = _writeJson(
                directory,
                "interactive-configs.json",
                [
                    {
                        "menu": "physics",
                        "value-name": "gamma",
                        "widget": "RangeSlider",
                        "valid-values": [0.0, 10.0],
                        "display-name": "gamma",
                    }
                ],
            )
            specs = loadInteractiveConfigs(self.store, path)

        spec = specs[0]
        self.assertEqual(spec.config_id, "physics.gamma")
        self.assertEqual(spec.valid_values, (0.0, 10.0))
        self.assertEqual(spec.scaling, "linear")
        self.assertEqual(spec.dtype, "float")
        self.assertEqual(spec.display, "standard")
        self.assertEqual(spec.input_anchor, "value")
        self.assertEqual(spec.input_size, (72, 24))

    def testToggleValuesNormalize(self) -> None:
        """Normalize JSON toggle tokens to booleans."""
        with tempfile.TemporaryDirectory() as directory:
            path = _writeJson(
                directory,
                "interactive-configs.json",
                [
                    {
                        "menu": "engine",
                        "value-name": "rwa",
                        "widget": "ToggleSwitch",
                        "valid-values": ["false", "true"],
                        "display-name": "RWA",
                    }
                ],
            )
            specs = loadInteractiveConfigs(self.store, path)
        self.assertEqual(specs[0].valid_values, (False, True))

    def testAggregatesEveryBadEntry(self) -> None:
        """Report all malformed entries in one failure."""
        entries = [
            {"menu": "nope", "value-name": "gamma", "widget": "RangeSlider",
             "valid-values": [0.0, 1.0], "display-name": "x"},
            {"menu": "physics", "value-name": "gamma", "widget": "Button",
             "valid-values": [0.0, 1.0], "display-name": "x"},
            {"menu": "physics", "value-name": "gamma", "widget": "RangeSlider",
             "valid-values": [0.0, 1.0]},
            {"menu": "physics", "value-name": "missing", "widget": "RangeSlider",
             "valid-values": [0.0, 1.0], "display-name": "x"},
            {"menu": "physics", "value-name": "gamma", "widget": "RangeSlider",
             "valid-values": [5.0, 1.0], "display-name": "x"},
            {"menu": "physics", "value-name": "gamma", "widget": "RangeSlider",
             "valid-values": [0.0, 1.0], "display-name": "x", "input-width": 0},
            {"menu": "engine", "value-name": "rwa", "widget": "ToggleSwitch",
             "valid-values": ["off", "on"], "display-name": "x"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = _writeJson(directory, "interactive-configs.json", entries)
            with self.assertRaises(SpecError) as context:
                loadInteractiveConfigs(self.store, path)

        message = str(context.exception)
        for fragment in ("unknown menu", "unsupported widget", "display-name",
                         "unknown config value", "increasing", "positive", "false"):
            self.assertIn(fragment, message)

    def testDuplicateConfigIdRejected(self) -> None:
        """Reject two widgets bound to the same config value."""
        entry = {
            "menu": "physics",
            "value-name": "gamma",
            "widget": "RangeSlider",
            "valid-values": [0.0, 1.0],
            "display-name": "x",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = _writeJson(directory, "interactive-configs.json", [entry, entry])
            with self.assertRaises(SpecError) as context:
                loadInteractiveConfigs(self.store, path)
        self.assertIn("duplicate", str(context.exception))

    def testNonFiniteRangeRejected(self) -> None:
        """Reject NaN and infinite slider bounds."""
        entry = {
            "menu": "physics",
            "value-name": "gamma",
            "widget": "RangeSlider",
            "valid-values": [0.0, float("nan")],
            "display-name": "x",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = _writeJson(directory, "interactive-configs.json", [entry])
            with self.assertRaises(SpecError):
                loadInteractiveConfigs(self.store, path)

    def _loadOne(self, entry: dict) -> object:
        """Load a single slider entry from a temporary JSON file."""
        with tempfile.TemporaryDirectory() as directory:
            path = _writeJson(directory, "interactive-configs.json", [entry])
            return loadInteractiveConfigs(self.store, path)[0]

    def _slider(self, **overrides: object) -> dict:
        """Build one valid slider entry with overridable fields."""
        entry = {
            "menu": "physics",
            "value-name": "gamma",
            "widget": "RangeSlider",
            "valid-values": [0.0, 10.0],
            "display-name": "x",
        }
        entry.update(overrides)
        return entry

    def testIntLinearUsesExclusiveRange(self) -> None:
        """Generate discrete int values with an exclusive upper bound."""
        spec = self._loadOne(
            self._slider(dtype="int", scaling="linear", **{"valid-values": [0, 5], "step": 2})
        )
        self.assertEqual(spec.valid_values, (0, 2, 4))
        self.assertEqual(spec.dtype, "int")
        self.assertEqual(spec.scaling, "linear")

    def testIntLogUsesExclusivePowers(self) -> None:
        """Generate powers of ten with exponents exclusive of the upper bound."""
        spec = self._loadOne(
            self._slider(
                dtype="int",
                scaling="logarithmic",
                display="scientific",
                **{"value-name": "n_nuclei", "valid-values": [1, 4]},
            )
        )
        self.assertEqual(spec.valid_values, (10, 100, 1000))
        self.assertEqual(spec.display, "scientific")

    def testIntSliderValidationRejectsInvalidCombinations(self) -> None:
        """Reject missing steps, bad exponents, excessive counts, and bad modes."""
        cases = [
            (self._slider(dtype="int", scaling="linear", **{"valid-values": [0, 5]}), "step"),
            (
                self._slider(
                    dtype="int",
                    scaling="linear",
                    display="scientific",
                    **{"valid-values": [0, 5], "step": 1},
                ),
                "scientific",
            ),
            (
                self._slider(
                    dtype="int",
                    scaling="logarithmic",
                    **{"valid-values": [1, 4], "step": 1},
                ),
                "step",
            ),
            (
                self._slider(dtype="int", scaling="logarithmic", **{"valid-values": [-1, 2]}),
                "non-negative",
            ),
            (
                self._slider(dtype="int", scaling="logarithmic", **{"valid-values": [0, 10002]}),
                "10000",
            ),
            (
                self._slider(
                    dtype="int",
                    scaling="linear",
                    **{"valid-values": [0, 20000], "step": 1},
                ),
                "10000",
            ),
            (
                self._slider(scaling="logarithmic", **{"valid-values": [0.0, 10.0]}),
                "logarithmic",
            ),
            (self._slider(scaling="cubic"), "scaling"),
            (self._slider(dtype="long"), "dtype"),
            (self._slider(display="hex"), "display"),
        ]
        for entry, fragment in cases:
            with self.subTest(entry=entry), self.assertRaises(SpecError) as context:
                self._loadOne(entry)
            self.assertIn(fragment, str(context.exception))

    def testToggleRejectsSliderOptions(self) -> None:
        """Reject scaling, dtype, and display keys on toggle switches."""
        entry = {
            "menu": "engine",
            "value-name": "rwa",
            "widget": "ToggleSwitch",
            "valid-values": ["false", "true"],
            "display-name": "RWA",
            "state-texts": ["OFF", "ON"],
            "scaling": "linear",
        }
        with self.assertRaises(SpecError):
            self._loadOne(entry)


class TutorialSpecTest(unittest.TestCase):
    """Tutorial JSON is loaded and keyed by display name."""

    def testValidTutorialsLoad(self) -> None:
        """Load tutorial names and contents in file order."""
        with tempfile.TemporaryDirectory() as directory:
            path = _writeJson(
                directory,
                "tutorials.json",
                [
                    {"display-name": "One", "contents": "$x$"},
                    {"display-name": "Two", "contents": "plain"},
                ],
            )
            tutorials = loadTutorials(path)
        self.assertEqual([tutorial.display_name for tutorial in tutorials], ["One", "Two"])

    def testDuplicateDisplayNameRejected(self) -> None:
        """Reject duplicate tutorial names."""
        with tempfile.TemporaryDirectory() as directory:
            path = _writeJson(
                directory,
                "tutorials.json",
                [
                    {"display-name": "One", "contents": "a"},
                    {"display-name": "One", "contents": "b"},
                ],
            )
            with self.assertRaises(SpecError):
                loadTutorials(path)

    def testMissingFieldsRejected(self) -> None:
        """Reject entries without a name or contents."""
        with tempfile.TemporaryDirectory() as directory:
            path = _writeJson(directory, "tutorials.json", [{"display-name": "Only"}])
            with self.assertRaises(SpecError):
                loadTutorials(path)


if __name__ == "__main__":
    unittest.main()
