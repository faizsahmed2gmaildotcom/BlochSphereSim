"""UI menu definitions and JSON specification loading."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable

from ..config import ConfigError
from .config_store import ConfigStore
from .theme import UI_MENU_MAX_HEIGHTS
from .upper_bound import UpperBoundRule, parseUpperBound


INTERACTIVE_CONFIG_PATH = Path("interactive-configs.json")
TUTORIAL_CONFIG_PATH = Path("tutorials.json")
MAX_DISCRETE_SLIDER_VALUES = 10_000


class SpecError(ValueError):
    """Raised when a UI JSON specification is malformed."""


@dataclass(frozen=True)
class UIMenuSpec:
    """Static geometry and naming for one anchored menu."""

    name: str
    display_name: str
    anchor: str
    max_height: int
    layout: str = "panel"
    expanded: bool = False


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
    on_change: Callable[[], None] | None = None
    upper_bound: UpperBoundRule | None = None
    step: float | int | None = None
    scaling: str = "linear"
    dtype: str = "float"
    display: str = "standard"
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
    UIMenuSpec(
        "state",
        "State",
        "right-middle",
        UI_MENU_MAX_HEIGHTS["state"],
        layout="dropdown",
        expanded=True
    ),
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
    indexed_specs: list[tuple[int, ConfigWidgetSpec]] = []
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
        indexed_specs.append((index, spec))

    errors.extend(_validateUpperBounds(indexed_specs))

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
    scaling = "linear"
    dtype = "float"
    display = "standard"
    if widget == "ToggleSwitch":
        if any(key in entry for key in ("scaling", "dtype", "display")):
            raise SpecError("only 'RangeSlider' widgets support 'scaling', 'dtype' and 'display'")
        try:
            normalized_values = [_asBool(value) for value in valid_values]
        except SpecError as error:
            raise SpecError(
                "'ToggleSwitch' widget 'valid-values' must be '[\"false\", \"true\"]'"
            ) from error
        if normalized_values != [False, True]:
            raise SpecError("'ToggleSwitch' widget 'valid-values' must be '[\"false\", \"true\"]'")
        valid = (False, True)

        if "state-texts" not in entry:
            raise SpecError("Expected 'state-texts' for widget 'ToggleSwitch'")
        if not isinstance(state_texts, list) or len(state_texts) != 2:
            raise SpecError(f"'state-texts': expected list of length 2, found length {len(state_texts)} '{state_texts}'")
        if not all(map(lambda st: isinstance(st, str), state_texts)):
            raise SpecError(f"'state-texts': expected list of strings, found \"{state_texts}\"")
        step = _parseOptionalStep(entry)
    else:
        scaling, dtype, display = _parseSliderOptions(entry)
        valid, step = _parseSliderRange(entry, valid_values, scaling, dtype, display)
        if "state-texts" in entry:
            raise SpecError("only 'ToggleSwitch' widgets can have 'state-texts'")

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

    upper_bound = None
    if "upper-bound" in entry:
        if not (
            widget == "RangeSlider"
            and dtype == "float"
            and len(valid) == 2
        ):
            raise SpecError("only continuous float sliders support 'upper-bound'")
        try:
            upper_bound = parseUpperBound(entry["upper-bound"])
        except ValueError as error:
            raise SpecError(f"invalid 'upper-bound': {error}") from error

    return ConfigWidgetSpec(
        menu=menu,
        config_id=config_id,
        widget=widget,
        valid_values=valid,
        display_name=display_name,
        state_texts=(state_texts[0], state_texts[1]),
        description=description,
        upper_bound=upper_bound,
        step=step,
        scaling=scaling,
        dtype=dtype,
        display=display,
        input_anchor=anchor,
        input_offset=offset,
        input_size=size,
    )


def _validateUpperBounds(indexed_specs: list[tuple[int, ConfigWidgetSpec]]) -> list[str]:
    """Validate upper-bound references and reject self-references and cycles."""
    errors: list[str] = []
    specs_by_id = {spec.config_id: spec for _index, spec in indexed_specs}
    indexes_by_id = {spec.config_id: index for index, spec in indexed_specs}
    graph: dict[str, tuple[str, ...]] = {}

    for index, spec in indexed_specs:
        rule = spec.upper_bound
        if rule is None:
            continue
        graph[spec.config_id] = rule.dependencies
        for dependency in rule.dependencies:
            if dependency == spec.config_id:
                errors.append(
                    f"entry {index}: 'upper-bound' references itself ('{dependency}')"
                )
                continue
            source = specs_by_id.get(dependency)
            if source is None:
                errors.append(
                    f"entry {index}: 'upper-bound' references '{dependency}', "
                    "which has no widget"
                )
                continue
            if source.widget != "RangeSlider":
                errors.append(
                    f"entry {index}: 'upper-bound' source '{dependency}' is not numeric"
                )

    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(config_id: str, stack: list[str]) -> None:
        """Depth-first search for cyclic upper-bound dependencies."""
        if config_id in visited:
            return
        if config_id in visiting:
            cycle = " -> ".join(stack[stack.index(config_id):] + [config_id])
            errors.append(
                f"entry {indexes_by_id[config_id]}: cyclic 'upper-bound' dependency: {cycle}"
            )
            return
        visiting.add(config_id)
        stack.append(config_id)
        for dependency in graph.get(config_id, ()):
            if dependency != config_id and dependency in graph:
                visit(dependency, stack)
        stack.pop()
        visiting.remove(config_id)
        visited.add(config_id)

    for config_id in graph:
        visit(config_id, [])
    return errors


def _parseSliderOptions(entry: dict[str, Any]) -> tuple[str, str, str]:
    """Validate and return the slider's scaling, dtype, and display mode."""
    scaling = entry.get("scaling", "linear")
    dtype = entry.get("dtype", "float")
    display = entry.get("display", "standard")

    if scaling not in ("linear", "logarithmic"):
        raise SpecError(f"unsupported scaling '{scaling}'")
    if dtype not in ("int", "float"):
        raise SpecError(f"unsupported dtype '{dtype}'")
    if display not in ("standard", "scientific"):
        raise SpecError(f"unsupported display '{display}'")
    return scaling, dtype, display


def _parseSliderRange(
    entry: dict[str, Any],
    raw_values: list[Any],
    scaling: str,
    dtype: str,
    display: str,
) -> tuple[tuple[Any, ...], float | int | None]:
    """Validate slider values and step, returning canonical values and step."""
    if dtype == "int":
        return _parseIntSliderRange(entry, raw_values, scaling, display)

    values = tuple(_asNumber(value) for value in raw_values)
    if scaling == "logarithmic":
        if len(values) != 2 or values[0] <= 0 or values[0] >= values[1]:
            raise SpecError("logarithmic slider requires two positive increasing bounds")
    elif len(values) == 2 and values[0] >= values[1]:
        raise SpecError("continuous slider range must be increasing")
    elif len(values) > 2 and any(left >= right for left, right in zip(values, values[1:])):
        raise SpecError("discrete slider values must be strictly increasing")
    return values, _parseOptionalStep(entry)


def _parseIntSliderRange(
    entry: dict[str, Any],
    raw_values: list[Any],
    scaling: str,
    display: str,
) -> tuple[tuple[int, ...], int | None]:
    """Validate an integer slider's range, step, and display mode."""
    if len(raw_values) != 2 or not all(_isInteger(value) for value in raw_values):
        raise SpecError("'valid-values' must contain exactly two integers for dtype 'int'")
    start, stop = raw_values
    if start >= stop:
        raise SpecError("integer slider range must be increasing")

    if scaling == "linear":
        if display == "scientific":
            raise SpecError("scientific display requires logarithmic scaling for integer sliders")
        step = entry.get("step")
        if step is None:
            raise SpecError("'step' is required for integer linear sliders")
        if not _isInteger(step):
            raise SpecError("'step' must be an integer for integer sliders")
        if step <= 0:
            raise SpecError("'step' must be positive")
        count = len(range(start, stop, step))
        if count < 2:
            raise SpecError("discrete slider requires at least two values")
        if count > MAX_DISCRETE_SLIDER_VALUES:
            raise SpecError(
                f"discrete slider cannot have more than {MAX_DISCRETE_SLIDER_VALUES} values"
            )
        return tuple(range(start, stop, step)), step

    if entry.get("step") is not None:
        raise SpecError("'step' is not allowed for integer logarithmic sliders")
    if start < 0:
        raise SpecError("logarithmic integer exponents must be non-negative")
    count = stop - start
    if count < 2:
        raise SpecError("discrete slider requires at least two values")
    if count > MAX_DISCRETE_SLIDER_VALUES:
        raise SpecError(
            f"discrete slider cannot have more than {MAX_DISCRETE_SLIDER_VALUES} values"
        )
    return tuple(10 ** exponent for exponent in range(start, stop)), None


def _parseOptionalStep(entry: dict[str, Any]) -> float | None:
    """Validate and return an optional positive step."""
    step = entry.get("step")
    if step is None:
        return None
    step = _asNumber(step)
    if step <= 0:
        raise SpecError("'step' must be positive")
    return step


def _isInteger(value: Any) -> bool:
    """Return whether a JSON value is an integer and not a boolean."""
    return isinstance(value, int) and not isinstance(value, bool)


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
