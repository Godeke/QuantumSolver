# QuantumSolver

Constraint solver for quantum states using standard quantum gates.

## Requirements

The project targets Python 3.10+ and relies on `pytest` for the test suite. Use a per-project
virtual environment so dependencies remain isolated.

```bash
$ scripts/quantum_solver.sh setup
```

The helper script creates `.venv/`, upgrades `pip`, and installs `requirements-dev.txt`. Run it once
before invoking other commands and rerun whenever dependencies change. Reactivate the environment later
with `source .venv/bin/activate` if you want to run commands manually.

## Usage

1. Prepare a JSON configuration describing the initial and target states. Examples are provided in `examples/bell_state.json`, `examples/fixed_gate_compensation.json`, and `examples/layer_constraints_with_global.json`.
2. Run the solver through the helper script (after `setup`):
   ```bash
   scripts/quantum_solver.sh solver --config examples/bell_state.json
   ```
   Use `--max-layers`, `--allowed-gates`, `--output`, or `--no-timeline` to control execution. For example:
   ```bash
   scripts/quantum_solver.sh solver \
     --config examples/bell_state.json \
     --output artifacts/bell_result.json
   ```
   The `--output -` form prints the persisted result JSON to stdout.
   The CLI renders an ASCII timeline by default to help visualise the state after each gate.

To run the tests, execute:

```bash
scripts/quantum_solver.sh test
```

## Web UI (Quantum Circuit Studio)

For interactive circuit setup and exploration, launch the built-in zero-dependency local web UI:

```bash
scripts/quantum_solver.sh web
```

Or run directly with Python (no virtual environment required):

```bash
PYTHONPATH=src python -m quantum_solver.web --port 8765
```

On Windows PowerShell:

```powershell
$env:PYTHONPATH = "src"
python -m quantum_solver.web --port 8765
```

Pass `--no-browser` if you don't want the browser opened automatically, or `--host` / `--port` to customise the bind address.

### Web UI highlights

- **Clickable circuit grid:** Select a gate from the palette (or press `H`, `X`, `Y`, `Z`, `S`, `Q` for `SX`, `T`, `I`, `K` for `CTRL`, `N` for `NCTRL`, `C` for `CNOT`, `W` for `SWAP`, `E` for eraser) and click cells to pin `fixed_gates` (right-click to clear). Click any layer header (`L1`, `L2`, …) to set `layer_gate_constraints` or insert/duplicate/delete layers while automatically shifting indices.
- **Fast state setup:** Use one-click basis/Bell/GHZ/phase presets, Cartesian math expressions (e.g. `1/sqrt(2)`, `cos(pi/4)`), Polar `(r, θ°)` with quick phase chips, or an interactive Gate Builder to construct initial and target states.
- **Solve & inspect in place:** Press `Ctrl+Enter` to run the solver with a configurable time limit, overlay solved gates directly onto the grid, scrub through intermediate quantum states, view the ASCII timeline, and import/export or save CLI-compatible JSON directly to `examples/`.

## Standalone Quantum Solver (GitHub Pages)

A full vanilla JavaScript port of the solver lives in `docs/` (`docs/index.html`, `docs/quantum-solver.js`, `docs/solver-worker.js`, `docs/app.js`). It runs 100% client-side in a Web Worker with zero server required, supports `localStorage` saves and `#circuit=...` shareable links, and keeps exact parity with the Python solver.

- **Side-by-side comparison locally:** While running `python -m quantum_solver.web`, open `http://127.0.0.1:8765/` for the Python-backed UI and `http://127.0.0.1:8765/standalone/` for the pure-JS browser version (or use the header switcher link).
- **Host on GitHub Pages:** In your GitHub repository go to **Settings → Pages**, set **Source** to **Deploy from a branch**, select branch `main` and folder `/docs`, and save. GitHub Pages will serve `docs/index.html` directly with no build step or server costs.

## Configuration schema

- `num_qubits` (int): Number of qubits in the system.
- `layers` (int): Maximum number of gate applications.
- `initial_state` (list[list[float, float]]): Complex amplitudes expressed as `[real, imag]`.
- `target_state` (list[list[float, float]]): Desired amplitudes in the same format.
- `allowed_gates` (list[str], optional): Gate symbols to explore. Defaults to all supported gates.
- `fixed_gates` (list[object], optional): Gates that are enforced at specific steps. Each entry requires
  a 1-based `step`, a `gate` name, and a list of target qubits under `targets`. The solver honours these
  placements while searching the remaining layers.
- `layer_gate_constraints` (list[object], optional): Restrict which gates may be used at particular steps.
  Each entry provides a 1-based `step` and an `allowed_gates` list specifying the permitted symbols for
  that layer.
- `global_allowed_gates` (list[str], optional): Default gate symbols permitted on any unfixed layer.
  Layer-specific constraints override this list when provided. When `allowed_gates` is omitted, the solver
  automatically uses `global_allowed_gates` as the overall gate set. The solver pads any remaining layers
  with the identity gate when it is permitted so timelines stay aligned with the configured depth.
- `tolerance` (float, optional): Distance threshold for considering the target reached. Defaults to `1e-6`.
- `output_path` (str, optional): Persist solver results as JSON. Equivalent to the `--output` CLI flag.

## Supported gates

- **Single-qubit:** `I`, `X`, `Y`, `Z`, `H`, `S`, `SDG` ($S^\dagger$), `SX` ($\sqrt{X}$), `SXDG` ($\sqrt{X}^\dagger$), `SY` ($\sqrt{Y}$), `T`, `TDG` ($T^\dagger$), `R4` ($\sqrt{T} = P(\pi/8)$)
- **Layer controls:** `CTRL` (`●`, 1-controlled layer modifier — fires other gates in the layer when the control qubit is $|1\rangle$), `NCTRL` (`○`, 0-controlled anti-control modifier — fires when the control qubit is $|0\rangle$)
- **Two-qubit:** `CNOT` (control listed first), `SWAP` (exchanges two qubits; combines with `CTRL`/`NCTRL` for Fredkin `CSWAP`)
