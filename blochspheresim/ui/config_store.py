"""Mutable runtime configuration with dotted-path access."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from ..config import Config, ConfigError, buildConfig


class ConfigStore:
    """Own the validated config and apply dotted-path updates."""

    def __init__(self, config: Config) -> None:
        """Store the initial config and its raw mapping."""
        self.config = config
        self._raw = asdict(config)
        self._dirty = False

    def get(self, config_id: str) -> Any:
        """Return a value by dotted section and key."""
        section_name, key = self._split(config_id)
        section = getattr(self.config, section_name)
        if not hasattr(section, key):
            raise ConfigError(f"unknown config value '{config_id}'")
        return getattr(section, key)

    def set(self, config_id: str, value: Any) -> None:
        """Validate and apply one value, clamping finite numbers."""
        section_name, key = self._split(config_id)
        section = getattr(self.config, section_name)
        if not hasattr(section, key):
            raise ConfigError(f"unknown config value '{config_id}'")

        section_raw = self._raw.setdefault(section_name, {})
        section_raw[key] = value
        updated = buildConfig(self._raw)

        if asdict(updated) != asdict(self.config):
            self.config = updated
            self._dirty = True

    def takeDirty(self) -> bool:
        """Return whether a value changed since the last call, clearing the flag."""
        dirty = self._dirty
        self._dirty = False
        return dirty

    def _split(self, config_id: str) -> tuple[str, str]:
        """Split a dotted config ID into section and key."""
        parts = config_id.split(".")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ConfigError(f"config ID must be 'section.key', got '{config_id}'")
        if not hasattr(self.config, parts[0]):
            raise ConfigError(f"unknown config section '{parts[0]}'")
        return parts[0], parts[1]
