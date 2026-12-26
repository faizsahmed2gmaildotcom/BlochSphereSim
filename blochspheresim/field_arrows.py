"""Normalized B-field arrow state for the lab and rotating reference frames."""

from __future__ import annotations

from dataclasses import dataclass
import math

from .bloch_state import BlochState
from .config import AxisArrow

ARROW_OPACITY = 0.67
FAMILIES = ("z", "xy")
FRAMES = ("lab", "rotating")


@dataclass(frozen=True)
class FieldArrow:
    """One renderable arrow with its geometry and effective opacity."""

    family: str
    center: tuple[float, float, float]
    axis: tuple[float, float, float]
    length: float
    cylinder_thickness: float
    cone_thickness: float
    cylinder_cone_ratio: float
    alpha: float


class FieldArrows:
    """Lay out the Z and combined XY B-field arrows in both reference frames."""

    def __init__(
        self,
        config: AxisArrow,
        b_z_limit: float,
        b_1_limit: float,
    ) -> None:
        """Store arrow settings and the upper field bounds used for normalization."""
        self._config = config
        self._b_z_limit = float(b_z_limit)
        self._b_1_limit = float(b_1_limit)
        self._vectors: dict[str, dict[str, tuple[float, float, float]]] = {
            frame: {"z": (0.0, 0.0, 0.0), "xy": (0.0, 0.0, 0.0)}
            for frame in FRAMES
        }

    def applyConfig(self, config: AxisArrow) -> None:
        """Adopt new arrow settings for subsequent vector updates and draws."""
        self._config = config

    def update(self, state: BlochState) -> None:
        """Refresh the field vectors for both reference frames from `state`."""
        z_vector = (0.0, 0.0, state.b_z)
        lab_xy = self._labXyVector(state)
        rotating_xy = self._rotatingXyVector(state, lab_xy)
        self._vectors["lab"] = {"z": z_vector, "xy": lab_xy}
        self._vectors["rotating"] = {"z": z_vector, "xy": rotating_xy}

    def getArrows(self, rotating: bool) -> list[FieldArrow]:
        """Return the current Z and XY arrows for the selected reference frame."""
        frame = "rotating" if rotating else "lab"
        vectors = self._vectors[frame]
        arrows: list[FieldArrow] = []
        for family, limit, multiplier in (
            ("z", self._b_z_limit, self._config.b_z_length_multiplier),
            ("xy", self._b_1_limit, self._config.b_1_length_multiplier),
        ):
            arrow = self._buildArrow(family, vectors[family], limit, multiplier)
            if arrow is not None:
                arrows.append(arrow)
        return arrows

    @staticmethod
    def _labXyVector(state: BlochState) -> tuple[float, float, float]:
        """Return the instantaneous lab-frame XY field along the x axis."""
        scalar = state.b_1 * math.cos(state.frame_phase + state.rf_phase)
        return scalar, 0.0, 0.0

    @staticmethod
    def _rotatingXyVector(
        state: BlochState,
        lab_xy: tuple[float, float, float],
    ) -> tuple[float, float, float]:
        """Return the rotating-frame XY field, doubling the RWA amplitude for display."""
        if state.rwa and state.b_z != 0.0:
            return (
                state.b_1 * math.cos(state.rf_phase),
                -state.b_1 * math.sin(state.rf_phase),
                0.0,
            )

        scalar = lab_xy[0]
        return (
            scalar * math.cos(state.frame_phase),
            scalar * math.sin(state.frame_phase),
            0.0,
        )

    def _buildArrow(
        self,
        family: str,
        vector: tuple[float, float, float],
        limit: float,
        multiplier: float,
    ) -> FieldArrow | None:
        """Normalize one field vector into an origin-anchored arrow, or hide it."""
        magnitude = math.sqrt(
            vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]
        )
        if magnitude == 0.0:
            return None

        length = min(1.0, magnitude / limit) * multiplier
        if length == 0.0:
            return None

        axis = (
            vector[0] / magnitude,
            vector[1] / magnitude,
            vector[2] / magnitude,
        )
        center = (
            axis[0] * length / 2.0,
            axis[1] * length / 2.0,
            axis[2] * length / 2.0,
        )
        return FieldArrow(
            family=family,
            center=center,
            axis=axis,
            length=length,
            cylinder_thickness=self._config.cylinder_thickness,
            cone_thickness=self._config.cone_thickness,
            cylinder_cone_ratio=self._config.cylinder_cone_ratio,
            alpha=ARROW_OPACITY,
        )
