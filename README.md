# Bloch Sphere Simulator

A single-qubit Bloch sphere simulator with a ModernGL renderer, driven by a static z-field and a linearly polarized radio-frequency field. Runs in a resizable 1280x800 pygame window.

- Lab-frame and rotating-frame views.
- Exact rotating-wave evolution, or the full time-dependent model via RK4.
- Various interactive constants during runtime.

## Requirements

- Python 3.14
- A desktop with OpenGL 3.3+ (Linux Wayland/X11, macOS, or Windows)

Runtime dependencies are listed and pinned in `requirements.txt`.

## Install and run

```sh
git clone https://github.com/faizsahmed2gmaildotcom/BlochSphereSim.git && cd BlochSphereSim
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m blochspheresim
```

The simulator loads `config.yaml` from the current directory. Run the command from the repository
root, or copy `config.yaml` next to where you launch it.

## Controls

| Input               | Action                                                    |
| ------------------- | --------------------------------------------------------- |
| Middle-click + drag | Orbit the camera around the sphere at a constant distance |
| Scroll wheel        | Zoom in/out, clamped to the configured distance limits    |
| `F`                 | Toggle between the lab frame and the rotating frame       |
| `R`                 | Reset the quantum state to `+\|0>`                        |


## Physics

The lab field is the linearly polarized drive

```
B(t) = ( b_1 * cos(frame_phase + rf_phase), 0, b_z )
```

where `frame_phase` accumulates `gamma * b_z * dt`, and the Bloch vector follows
`dv/dt = gamma * v x B(t)`.

- **`rwa: true`** (default): the drive is solved in the frame rotating at the Larmor frequency,
  where it becomes the static field `(b_1 / 2) * (cos rf_phase, -sin rf_phase, 0)`. The state
  rotates about that axis at the Rabi frequency `gamma * b_1 / 2`. This solution is exact for the
  rotating-wave model for any frame time step, so simulation speed does not affect accuracy.
- **`rwa: false`**: the full linearly driven model is integrated with fourth-order Runge-Kutta and
  renormalized every step. See the [RK4 heuristic](research/rk4-heuristic.md) for more.
- When `b_z = 0` the drive is static and both modes rotate exactly about
  `(b_1 * cos(frame_phase + rf_phase), 0, 0)`. Accumulated `frame_phase` keeps field edits
  continuous in both models.
- The exact RWA trajectory keeps running in the background while `rwa` is off, so switching it
  back on resumes the always-RWA state; switching it off starts the full model from the current RWA
  vector. Switching `rwa` clears only the rotating-frame trail.
- `physics.b_1_max_ratio` (default `0.1`) caps the live B1 slider and value at
  `|b_z| * b_1_max_ratio`, limited by the static slider ceiling and bypassed at `b_z = 0`.

## Troubleshooting

- **No window / GL context error**: check that your GPU driver supports OpenGL 3.3+ and that a
  desktop session is available.
- **`pygame` font errors**: install the `pygame-ce` dependency from `requirements.txt`; stock
  `pygame` builds without SDL2_ttf cannot render labels. The import name is still `pygame`.
