"""Animated B-field arrow state for the lab and rotating reference frames."""

from __future__ import annotations

from dataclasses import dataclass
import math

from .bloch_state import BlochState
from .config import AxisArrow

ARROW_OPACITY = 0.25
CENTER_FADE_RADIUS_SCALE = 1.25
THICKNESS_PER_SQRT_FIELD = 0.01
SPHERE_RADIUS = 1.0
FAMILIES = ("z", "rf")
FRAMES = ("lab", "rotating")


@dataclass(frozen=True)
class FieldArrow:
    """One renderable arrow with its geometry and effective opacity."""

    family: str
    center: tuple[float, float, float]
    axis: tuple[float, float, float]
    radius: float
    length: float
    alpha: float


class FieldArrows:
    """Advance and lay out the B-field arrows in both reference frames."""

    def __init__(self, config: AxisArrow) -> None:
        """Store the arrow settings and start both frames with centered arrows."""
        self._config = config
        self._phases: dict[str, dict[str, float]] = {}
        self._fields: dict[str, dict[str, tuple[tuple[float, float, float], float]]] = {}
        for frame in FRAMES:
            self._fields[frame] = {
                "z": ((0.0, 0.0, 1.0), 0.0),
                "rf": ((1.0, 0.0, 0.0), 0.0),
            }
        self.reset()

    def reset(self) -> None:
        """Return every arrow family to its centered starting phase."""
        phase = self._period() / 2.0
        self._phases = {
            frame: {family: phase for family in FAMILIES}
            for frame in FRAMES
        }

    def applyConfig(self, config: AxisArrow) -> None:
        """Adopt new settings while preserving each family's current phase."""
        self._config = config
        span = self._span()
        for frame in FRAMES:
            for family in FAMILIES:
                self._phases[frame][family] %= span

    def advance(self, state: BlochState, dt_sim: float) -> None:
        """Refresh field vectors and advance phases by field magnitude times `dt_sim`."""
        for frame in FRAMES:
            for family in FAMILIES:
                axis, scalar = self._field(frame, family, state)
                self._fields[frame][family] = (axis, scalar)
                if dt_sim > 0.0 and math.isfinite(dt_sim):
                    self._phases[frame][family] += scalar * self._config.animspeed * dt_sim
                    self._phases[frame][family] %= self._span()

    def getArrows(self, rotating: bool) -> list[FieldArrow]:
        """Return the current arrows for the selected reference frame."""
        frame = "rotating" if rotating else "lab"
        arrows: list[FieldArrow] = []
        for family in FAMILIES:
            arrows.extend(self._familyArrows(frame, family))
        return arrows

    def _familyArrows(self, frame: str, family: str) -> list[FieldArrow]:
        """Build all arrows for one frame and field family."""
        axis, scalar = self._fields[frame][family]
        if scalar == 0.0:
            return []

        magnitude = abs(scalar)
        direction = _scaledAxis(axis, 1.0 if scalar > 0.0 else -1.0)
        radius = self._thickness(magnitude)
        length = self._length()
        period = self._period()
        span = self._span()
        phase = self._phases[frame][family]

        arrows: list[FieldArrow] = []
        for index in range(self._config.count):
            coordinate = _wrap(phase + index * period, span) - span / 2.0
            endpointAlpha = self._endpointAlpha(coordinate)
            alpha = endpointAlpha * self._centerAlpha(abs(coordinate), length)
            center = tuple(axis[component] * coordinate for component in range(3))
            arrows.append(
                FieldArrow(
                    family=family,
                    center=center,
                    axis=direction,
                    radius=radius,
                    length=length,
                    alpha=alpha,
                )
            )
        return arrows

    def _field(
        self,
        frame: str,
        family: str,
        state: BlochState,
    ) -> tuple[tuple[float, float, float], float]:
        """Return the canonical unit axis and signed field scalar for one family."""
        if family == "z":
            return (0.0, 0.0, 1.0), state.b_z

        if frame == "lab":
            return (1.0, 0.0, 0.0), self._labRfScalar(state)

        if state.rwa:
            return (
                (math.cos(state.rf_phase), math.sin(state.rf_phase), 0.0),
                state.b_1,
            )

        return (
            (math.cos(state.frame_phase), -math.sin(state.frame_phase), 0.0),
            self._labRfScalar(state),
        )

    def _labRfScalar(self, state: BlochState) -> float:
        """Return the instantaneous lab-frame RF field component along x."""
        return (
            2.0
            * state.b_1
            * math.cos(state.gamma * state.b_z * state.lab_time + state.rf_phase)
        )

    def _thickness(self, magnitude: float) -> float:
        """Scale arrow radius with the square root of field magnitude."""
        radius = THICKNESS_PER_SQRT_FIELD * math.sqrt(magnitude)
        return max(
            self._config.min_thickness,
            min(self._config.max_thickness, radius),
        )

    def _endpointAlpha(self, coordinate: float) -> float:
        """Fade linearly to zero near the ends of the usable axis."""
        distance = abs(coordinate)
        span = self._span()
        limit = span / 2.0
        if distance >= limit:
            return 0.0

        fade = self._config.fade_length
        if fade <= 0.0 or distance <= limit - fade:
            return 1.0

        return (limit - distance) / fade

    def _centerAlpha(self, radius: float, length: float) -> float:
        """Fade from base opacity to the center floor near the sphere origin."""
        inner = length
        outer = length * CENTER_FADE_RADIUS_SCALE
        if radius <= inner:
            return self._config.center_opacity
        if radius >= outer:
            return ARROW_OPACITY

        fraction = (radius - inner) / (outer - inner)
        return self._config.center_opacity + (ARROW_OPACITY - self._config.center_opacity) * fraction

    def _span(self) -> float:
        """Return the canonical axis length inside the configured endpoint inset."""
        return 2.0 * SPHERE_RADIUS * (1.0 - self._config.end_inset)

    def _length(self) -> float:
        """Return one arrow length so gaps match arrow lengths."""
        return self._span() / (2.0 * self._config.count)

    def _period(self) -> float:
        """Return the center-to-center spacing of neighboring arrows."""
        return 2.0 * self._length()


def _scaledAxis(
    axis: tuple[float, float, float],
    scale: float,
) -> tuple[float, float, float]:
    """Return a unit axis multiplied by a scalar sign."""
    return (
        axis[0] * scale,
        axis[1] * scale,
        axis[2] * scale,
    )


def _wrap(value: float, span: float) -> float:
    """Wrap a value into the half-open interval `[0, span)`."""
    return value % span
