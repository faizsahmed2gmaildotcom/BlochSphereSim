"""Application window, event loop, and UI overlay integration."""

from __future__ import annotations

import math
from pathlib import Path

import moderngl
import pygame

from .bloch_state import BlochState
from .camera import Camera
from .config import (
    DEFAULT_CONFIG_PATH,
    Config,
    ConfigError,
    buildConfig,
    collectPhysicsWarnings,
    collectTrailWarnings,
    loadConfig,
)
from .field_arrows import FieldArrows
from .labels import LabelSet
from .renderer import Renderer
from .trail import TrailRecorder
from .ui.config_store import ConfigStore
from .ui.config_widget import Variable
from .ui.menu import UIManager
from .ui.text import formatDec

WINDOW_SIZE = (1280, 800)
WINDOW_CAPTION = "Bloch Sphere Simulator"
LAB_FRAME = "Lab Frame"
ROTATING_FRAME = "Rotating Frame"
MAX_REAL_STEP = 0.1


class App:
    """Own the window, GL context, simulation state, UI, and input handling."""

    def __init__(self, config_path: Path = DEFAULT_CONFIG_PATH) -> None:
        """Load configuration, create the window, and build the simulation."""
        self._config_path = Path(config_path)
        self._config = self._loadInitialConfig()
        self._store = ConfigStore(self._config)
        self._initializePygame()

        self._context = moderngl.create_context()
        self._context.enable(moderngl.BLEND)
        self._context.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)

        self._renderer = Renderer(self._context, self._config.bloch_visuals, WINDOW_SIZE)
        self._camera = Camera(self._config.controls)
        self._state = self._createState(self._store.config)
        self._rotating = bool(self._config.physics.ref_frame)
        self._ui = UIManager(self._store, WINDOW_SIZE, self._createVariables())
        self._trails = TrailRecorder(self._store.config.bloch_visuals)
        self._labels = LabelSet()
        self._field_arrows = FieldArrows(
            self._store.config.axis_arrow, *self._ui.field_arrow_bounds
        )

        self._middle_drag = False
        self._running = True
        self._label_rects: list[tuple[int, pygame.Rect]] = []
        self._printed_warnings: set[str] = set()

        self._updateCaption()
        self._printWarnings(self._config)

    def run(self) -> None:
        """Run the main loop until the window closes."""
        clock = pygame.time.Clock()
        try:
            while self._running:
                max_frame_rate = self._config.bloch_visuals.max_frame_rate
                dt_real = clock.tick(max_frame_rate) / 1000.0
                dt_sim = min(dt_real, MAX_REAL_STEP) * self._config.engine.timespeed

                self._trails.advance(self._state, dt_sim)
                self._field_arrows.update(self._state)
                self._handleEvents()
                self._camera.orbit(dt_real)
                self._ui.tick(dt_real)
                if self._store.takeDirty():
                    self._applyConfig(self._store.config)
                self._draw()
        finally:
            pygame.quit()

    def _initializePygame(self) -> None:
        """Create the resizable OpenGL window."""
        pygame.init()
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
        pygame.display.gl_set_attribute(pygame.GL_SWAP_CONTROL, 1)
        self._screen = pygame.display.set_mode(
            WINDOW_SIZE,
            pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE,
        )
        pygame.display.set_caption(WINDOW_CAPTION)

    def _loadInitialConfig(self) -> Config:
        """Load config, falling back to validated defaults on failure."""
        try:
            return loadConfig(self._config_path)
        except ConfigError as error:
            print(f"config load failed, using defaults: {error}")
            return buildConfig({})

    def _createState(self, config: Config) -> BlochState:
        """Build the Bloch state from the physics and engine sections."""
        physics = config.physics
        return BlochState(
            gamma=physics.gamma,
            b_z=physics.b_z,
            b_1=physics.b_1,
            rf_phase=physics.rf_phase,
            rwa=config.engine.rwa,
            integration_steps_per_period=physics.integration_steps_per_period,
            t1=physics.t1,
            t2=physics.t2,
        )

    def _displayAngles(self) -> tuple[float, float, float]:
        """Return spherical coordinates of the vector shown in the active frame."""
        return _sphericalCoordinates(self._state.getDisplayVector(self._rotating))

    def _createVariables(self) -> list[Variable]:
        """Build the live Bloch-coordinate widgets for the State menu."""
        def formatValue(value: int | float) -> str:
            """Format a displayed coordinate with fixed precision."""
            return formatDec(float(value), 3)

        return [
            Variable("r", lambda: self._displayAngles()[0], formatValue, 1),
            Variable("θ", lambda: self._displayAngles()[1], formatValue, math.pi),
            Variable("φ", lambda: self._displayAngles()[2], formatValue, -math.pi),
        ]

    def _handleEvents(self) -> None:
        """Dispatch one frame of pygame events, after the UI filters them."""
        events, consumed = self._ui.processEvents(pygame.event.get())
        for event in events:
            if event.type == pygame.QUIT:
                self._running = False
            elif event.type == pygame.KEYDOWN:
                self._handleKeyDown(event)
            elif event.type == pygame.KEYUP:
                self._handleKeyUp(event)
            elif event.type == pygame.MOUSEBUTTONDOWN:
                self._handleMouseButtonDown(event)
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 2:
                    self._middle_drag = False
            elif event.type == pygame.MOUSEMOTION:
                if self._middle_drag:
                    self._camera.orbit_disp[0] += event.rel[0] * 2.5e-4
                    self._camera.orbit_disp[1] += event.rel[1] * 2.5e-4
            elif event.type == pygame.MOUSEWHEEL:
                self._camera.zoom(event.y)
            elif event.type == pygame.VIDEORESIZE:
                self._resizeIfChanged(event.size)
            elif event.type == pygame.WINDOWRESIZED:
                self._resizeIfChanged((event.x, event.y))

        if consumed:
            self._camera.keys.reset()

    def _handleKeyDown(self, event: pygame.event.Event) -> None:
        """Handle the frame toggle, reset, and arrow keys."""
        if event.key == pygame.K_f:
            print("F pressed! This will toggle the reference frame in the future.")
        elif event.key == pygame.K_r:
            self._state.reset()
            self._trails.clear()
            self._camera.reset(self._config.controls)

        if event.key == pygame.K_LEFT:
            self._camera.keys.LEFT = True
        elif event.key == pygame.K_RIGHT:
            self._camera.keys.RIGHT = True
        elif event.key == pygame.K_UP:
            self._camera.keys.UP = True
        elif event.key == pygame.K_DOWN:
            self._camera.keys.DOWN = True

    def _handleKeyUp(self, event: pygame.event.Event):
        """Handle arrow keys."""
        if event.key == pygame.K_LEFT:
            self._camera.keys.LEFT = False
        elif event.key == pygame.K_RIGHT:
            self._camera.keys.RIGHT = False
        elif event.key == pygame.K_UP:
            self._camera.keys.UP = False
        elif event.key == pygame.K_DOWN:
            self._camera.keys.DOWN = False

    def _handleMouseButtonDown(self, event: pygame.event.Event) -> None:
        """Start a middle-drag orbit or toggle a clicked label."""
        if event.button == 2:
            self._middle_drag = True
        elif event.button == 1:
            self._toggleLabelAt(event.pos)

    def _toggleLabelAt(self, position: tuple[int, int]) -> None:
        """Toggle the first label whose click rectangle contains the position."""
        for index, rectangle in self._label_rects:
            if _rectContains(rectangle, position):
                self._labels.toggleAt(index)
                return

    def _applyConfig(self, config: Config) -> None:
        """Apply validated runtime changes without disturbing simulation phases."""
        rwa_changed = self._state.rwa != config.engine.rwa
        self._renderer.applyVisuals(config.bloch_visuals)
        self._trails.applyVisuals(config.bloch_visuals)
        self._field_arrows.applyConfig(config.axis_arrow)
        self._camera.applyControls(config.controls)
        self._rotating = config.physics.ref_frame
        physics = config.physics
        self._state.setFields(
            physics.gamma,
            physics.b_z,
            physics.b_1,
            physics.rf_phase,
            config.engine.rwa,
            physics.integration_steps_per_period,
            physics.t1,
            physics.t2,
        )
        if rwa_changed:
            self._trails.clearRotating()
        self._field_arrows.update(self._state)

        self._config = config
        self._printWarnings(config)

    def _resizeIfChanged(self, size: tuple[int, int]) -> None:
        """Resize only when the requested size differs from the current window."""
        target = (max(size[0], 1), max(size[1], 1))
        if tuple(self._screen.get_size()) == target:
            return
        self._resize(target)

    def _resize(self, size: tuple[int, int]) -> None:
        """Resize the window, viewport, overlays, and UI."""
        self._screen = pygame.display.set_mode(
            size,
            pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE,
        )
        self._context.viewport = (0, 0, size[0], size[1])
        self._camera.setAspect(size[0] / max(size[1], 1))
        self._renderer.resize(size)
        self._ui.resize(size)

    def _draw(self) -> None:
        """Render the current state, overlay, and refresh the display."""
        self._renderer.setUiOverlay(self._ui.surface, self._ui.consumeDirty())
        self._label_rects = self._renderer.draw(
            self._camera,
            self._state.getDisplayVector(self._rotating),
            self._labels,
            self._trails,
            self._rotating,
            self._field_arrows,
        )
        pygame.display.flip()

    def _updateCaption(self) -> None:
        """Show the active reference frame in the window title."""
        frame = ROTATING_FRAME if self._rotating else LAB_FRAME
        pygame.display.set_caption(f"{WINDOW_CAPTION} - {frame}")

    def _printWarnings(self, config: Config) -> None:
        """Print each configuration warning at most once per session."""
        messages = [
            *collectPhysicsWarnings(config),
            *collectTrailWarnings(config.bloch_visuals),
        ]
        for message in messages:
            if message not in self._printed_warnings:
                print(f"warning: {message}")
                self._printed_warnings.add(message)


def _sphericalCoordinates(vector: tuple[float, float, float]) -> tuple[float, float, float]:
    """Convert a Bloch-space vector into radius, polar angle, and azimuth."""
    x, y, z = vector
    r = math.sqrt(x * x + y * y + z * z)
    if r == 0.0:
        return 0.0, 0.0, 0.0
    theta = math.acos(max(-1.0, min(1.0, z / r)))
    phi = math.atan2(y, x)
    return r, theta, phi


def _rectContains(rectangle: pygame.Rect, position: tuple[int, int]) -> bool:
    """Return whether a pygame-style rectangle contains a point."""
    left, top, width, height = rectangle
    x, y = position
    return left <= x < left + width and top <= y < top + height
