"""UI menu definitions and JSON specification loading."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from ..config import ConfigError
from .config_store import ConfigStore
from .theme import UI_MENU_MAX_HEIGHTS


INTERACTIVE_CONFIG_PATH = Path("interactive-configs.json")
TUTORIAL_CONFIG_PATH = Path("tutorials.json")


class SpecError(ValueError):
    """Raised when a UI JSON specification is malformed."""


@dataclass(frozen=True)
class UIMenuSpec:
    """Static geometry and naming for one corner menu."""

    name: str
    display_name: str
    anchor: str
    max_height: int


@dataclass(frozen=True)
class ConfigWidgetSpec:
    """One interactive value parsed from interactive-configs.json."""

    menu: str
    config_id: str
    widget: str
    valid_values: tuple[Any, ...]
    display_name: str
    state_texts: tuple[str, str]
    description: str = ""
    step: float | None = None
    input_anchor: str = "value"
    input_offset: tuple[int, int] = (0, 0)
    input_size: tuple[int, int] = (72, 24)


@dataclass(frozen=True)
class TutorialSpec:
    """One tutorial entry parsed from tutorials.json."""

    display_name: str
    contents: str


UI_MENUS: tuple[UIMenuSpec, ...] = (
    UIMenuSpec("physics", "Physics", "top-left", UI_MENU_MAX_HEIGHTS["physics"]),
    UIMenuSpec("engine", "Engine", "top-right", UI_MENU_MAX_HEIGHTS["engine"]),
    UIMenuSpec("controls", "Controls", "bottom-right", UI_MENU_MAX_HEIGHTS["controls"]),
    UIMenuSpec("tutorials", "Info", "bottom-left", UI_MENU_MAX_HEIGHTS["tutorials"]),
)

MENU_BY_NAME = {menu.name: menu for menu in UI_MENUS}


def loadInteractiveConfigs(
    store: ConfigStore | None = None,
    path: Path = INTERACTIVE_CONFIG_PATH,
) -> list[ConfigWidgetSpec]:
    """Load and validate every widget entry, aggregating all errors. Cache specs."""
    if store is None:
        if hasattr(loadInteractiveConfigs, "specs"):
            return getattr(loadInteractiveConfigs, "specs")
        raise TypeError(f"Run '{loadInteractiveConfigs.__name__}' with 'store' at least once.")

    raw = _readJsonList(path, "interactive-configs.json")
    errors: list[str] = []
    specs: list[ConfigWidgetSpec] = []
    seen: set[str] = set()

    for index, entry in enumerate(raw):
        try:
            spec = _parseConfigWidget(entry, store)
        except (SpecError, ConfigError) as error:
            errors.append(f"entry {index}: {error}")
            continue

        if spec.config_id in seen:
            errors.append(f"entry {index}: duplicate config ID '{spec.config_id}'")
            continue
        seen.add(spec.config_id)
        specs.append(spec)

    if errors:
        raise SpecError("invalid interactive-configs.json:\n" + "\n".join(errors))
    setattr(loadInteractiveConfigs, "specs", specs)
    return specs


def loadTutorials(path: Path = TUTORIAL_CONFIG_PATH) -> list[TutorialSpec]:
    """Load and validate tutorial entries, rejecting duplicate display names."""
    raw = _readJsonList(path, "tutorials.json")
    errors: list[str] = []
    tutorials: list[TutorialSpec] = []
    seen: set[str] = set()

    for index, entry in enumerate(raw):
        try:
            if not isinstance(entry, dict):
                raise SpecError("entry must be an object")
            display_name = entry.get("display-name")
            contents = entry.get("contents")
            if not isinstance(display_name, str) or not display_name:
                raise SpecError("'display-name' must be a non-empty string")
            if not isinstance(contents, str):
                raise SpecError("'contents' must be a string")
        except SpecError as error:
            errors.append(f"entry {index}: {error}")
            continue

        if display_name in seen:
            errors.append(f"entry {index}: duplicate display name '{display_name}'")
            continue
        seen.add(display_name)
        tutorials.append(TutorialSpec(display_name, contents))

    if errors:
        raise SpecError("invalid tutorials.json:\n" + "\n".join(errors))
    return tutorials


def _parseConfigWidget(entry: dict[str, Any], store: ConfigStore) -> ConfigWidgetSpec:
    """Validate one interactive-configs entry."""
    if not isinstance(entry, dict):
        raise SpecError("entry must be an object")

    menu = entry.get("menu", "")
    value_name = entry.get("value-name", "")
    widget = entry.get("widget", "")
    display_name = entry.get("display-name", "")
    valid_values: list[Any] = entry.get("valid-values", [False, True])

    if menu not in MENU_BY_NAME:
        raise SpecError(f"unknown menu '{menu}'")
    if not isinstance(value_name, str) or not value_name:
        raise SpecError("'value-name' must be a non-empty string")
    if widget not in ("RangeSlider", "ToggleSwitch"):
        raise SpecError(f"unsupported widget '{widget}'")
    if not isinstance(display_name, str) or not display_name:
        raise SpecError("'display-name' must be a non-empty string")
    if not isinstance(valid_values, list) or len(valid_values) < 2:
        raise SpecError("'valid-values' must contain at least two values")

    config_id = f"{menu}.{value_name}"
    try:
        store.get(config_id)
    except ConfigError as error:
        raise SpecError(str(error)) from error

    state_texts: list[str] = entry.get("state-texts", ["", ""])
    if widget == "ToggleSwitch":
        if valid_values != [False, True]:
            raise SpecError("'ToggleSwitch' widget 'valid-values' must be '[\"false\", \"true\"]'")
        valid = (False, True)

        if "state-texts" not in entry:
            raise SpecError("Expected 'state-texts' for widget 'ToggleSwitch'")
        if not isinstance(state_texts, list) or len(state_texts) != 2:
            raise SpecError(f"'state-texts': expected list of length 2, found length {len(state_texts)} '{state_texts}'")
        if not all(map(lambda st: isinstance(st, str), state_texts)):
            raise SpecError(f"'state-texts': expected list of strings, found \"{state_texts}\"")
    else:
        valid = tuple(_asNumber(value) for value in valid_values)
        if len(valid) == 2 and valid[0] >= valid[1]:
            raise SpecError("continuous slider range must be increasing")
        if len(valid) > 2 and any(left >= right for left, right in zip(valid, valid[1:])):
            raise SpecError("discrete slider values must be strictly increasing")
        if "state-texts" in entry:
            raise SpecError("only 'ToggleSwitch' widgets can have 'state-texts'")

    step = entry.get("step")
    if step is not None:
        step = _asNumber(step)
        if step <= 0:
            raise SpecError("'step' must be positive")

    anchor = entry.get("input-anchor", "value")
    if anchor not in ("value", "widget"):
        raise SpecError("'input-anchor' must be 'value' or 'widget'")

    offset = (
        _asInt(entry.get("input-offset-x", 0), "input-offset-x"),
        _asInt(entry.get("input-offset-y", 0), "input-offset-y"),
    )
    size = (
        _asInt(entry.get("input-width", 72), "input-width"),
        _asInt(entry.get("input-height", 24), "input-height"),
    )
    if size[0] <= 0 or size[1] <= 0:
        raise SpecError("input width and height must be positive")

    description = entry.get("description", "")
    if not isinstance(description, str):
        raise SpecError("'description' must be a string")

    return ConfigWidgetSpec(
        menu=menu,
        config_id=config_id,
        widget=widget,
        valid_values=valid,
        display_name=display_name,
        state_texts=(state_texts[0], state_texts[1]),
        description=description,
        step=step,
        input_anchor=anchor,
        input_offset=offset,
        input_size=size,
    )


def _readJsonList(path: Path, label: str) -> list[Any]:
    """Read a JSON array from disk."""
    path = Path(path)
    if not path.exists():
        raise SpecError(f"{label} not found at {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SpecError(f"could not read {label}: {error}") from error
    if not isinstance(data, list):
        raise SpecError(f"{label} must contain a JSON array")
    return data


def _asNumber(value: Any) -> float:
    """Return a finite float or raise a specification error."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpecError(f"expected a number, got {value!r}")
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        raise SpecError(f"expected a finite number, got {value!r}")
    return number


def _asInt(value: Any, field: str) -> int:
    """Return an integer or raise a specification error."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise SpecError(f"'{field}' must be an integer")
    return value


def _asBool(value: Any) -> bool:
    """Convert a JSON boolean token to a bool."""
    if value is True or value == "true":
        return True
    if value is False or value == "false":
        return False
    raise SpecError(f"expected 'true' or 'false', got {value!r}")
