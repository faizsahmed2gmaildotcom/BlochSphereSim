"""Tests for the mutable configuration store."""

from __future__ import annotations

import unittest

from blochspheresim.config import ConfigError, buildConfig
from blochspheresim.ui.config_store import ConfigStore


class ConfigStoreTest(unittest.TestCase):
    """Dotted-path reads and validated writes."""

    def testGetReturnsSectionValue(self) -> None:
        """Read a value through its dotted config ID."""
        store = ConfigStore(buildConfig({"physics": {"gamma": 2.5}}))
        self.assertEqual(store.get("physics.gamma"), 2.5)
        self.assertTrue(store.get("engine.rwa"))

    def testSetMarksDirtyOnce(self) -> None:
        """Report one pending change and clear it afterwards."""
        store = ConfigStore(buildConfig({}))
        store.set("engine.rwa", False)
        self.assertFalse(store.config.engine.rwa)
        self.assertTrue(store.takeDirty())
        self.assertFalse(store.takeDirty())

    def testNoOpSetIsNotDirty(self) -> None:
        """Ignore writes that do not change the effective value."""
        store = ConfigStore(buildConfig({"physics": {"gamma": 1.0}}))
        store.set("physics.gamma", 1.0)
        self.assertFalse(store.takeDirty())

    def testClampsThroughSectionRules(self) -> None:
        """Clamp values that the config section knows how to bound."""
        store = ConfigStore(buildConfig({}))
        store.set("engine.timespeed", 3.0)
        self.assertEqual(store.config.engine.timespeed, 1.0)
        with self.assertRaises(ConfigError):
            store.set("controls.pan_sensitivity", -1.0)

    def testRejectsWrongType(self) -> None:
        """Reject wrong types instead of coercing them."""
        store = ConfigStore(buildConfig({}))
        with self.assertRaises(ConfigError):
            store.set("physics.gamma", "fast")

    def testRejectsUnknownPaths(self) -> None:
        """Reject malformed or unknown dotted paths."""
        store = ConfigStore(buildConfig({}))
        for config_id in ("physics", "physics.nope", "nope.gamma", "a.b.c"):
            with self.subTest(config_id=config_id), self.assertRaises(ConfigError):
                store.get(config_id)


if __name__ == "__main__":
    unittest.main()
