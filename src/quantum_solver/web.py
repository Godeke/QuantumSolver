"""Zero-dependency local web server and JSON API for QuantumSolver."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import re
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import unquote, urlparse
import webbrowser

from .config import parse_amplitudes, parse_config, simulate_layers, simulate_operations, solve_config
from .gates import SUPPORTED_GATES
from .persistence import amplitudes_to_pairs, result_to_payload
from .state import QuantumState
from .timeline import render_timeline


STATIC_DIR = Path(__file__).resolve().parent / "static"
STANDALONE_DIR = Path(__file__).resolve().parents[2] / "docs"
GATE_ORDER = (
    "H",
    "X",
    "Y",
    "Z",
    "S",
    "SDG",
    "SX",
    "SXDG",
    "SY",
    "T",
    "TDG",
    "R4",
    "I",
    "CTRL",
    "NCTRL",
    "CNOT",
    "SWAP",
)
GATE_LABELS = {
    "SDG": "S†",
    "SXDG": "SX†",
    "TDG": "T†",
    "CTRL": "● CTRL",
    "NCTRL": "○ NCTRL",
}
GATE_DESCRIPTIONS = {
    "H": "Hadamard — creates equal superposition",
    "X": "Pauli-X — bit flip (NOT)",
    "Y": "Pauli-Y — bit & phase flip",
    "Z": "Pauli-Z — phase flip (π)",
    "S": "Phase gate — +π/2 Z-rotation",
    "SDG": "S† gate — −π/2 Z-rotation (inverse of S)",
    "SX": "√X gate — +π/2 X-rotation",
    "SXDG": "√X† gate — −π/2 X-rotation (inverse of √X)",
    "SY": "√Y gate — +π/2 Y-rotation",
    "T": "T gate — +π/4 Z-rotation",
    "TDG": "T† gate — −π/4 Z-rotation (inverse of T)",
    "R4": "P(π/8) gate — √T phase rotation (for 4-qubit QFT)",
    "I": "Identity — no-op / pad step",
    "CTRL": "Control dot (●) — turns all other gates in the same layer OFF unless this qubit is |1⟩",
    "NCTRL": "Anti-control dot (○) — turns all other gates in the same layer OFF unless this qubit is |0⟩",
    "CNOT": "Controlled-NOT — flips target when control is |1⟩ (also enables layer controls)",
    "SWAP": "SWAP — exchanges the states of two qubits",
}
SAFE_EXAMPLE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}\.json$")
MAX_BODY_BYTES = 1_048_576  # 1 MiB


def _default_examples_dir() -> Path:
    repo_candidate = Path(__file__).resolve().parents[2] / "examples"
    if repo_candidate.is_dir():
        return repo_candidate
    cwd_candidate = Path.cwd() / "examples"
    if cwd_candidate.is_dir():
        return cwd_candidate
    return repo_candidate


def _state_to_dict(state: QuantumState) -> Dict[str, Any]:
    return {
        "num_qubits": state.num_qubits,
        "amplitudes": amplitudes_to_pairs(state.amplitudes),
        "probabilities": list(state.as_probability_distribution()),
    }


def _gate_metadata() -> List[Dict[str, Any]]:
    ordered_names = [name for name in GATE_ORDER if name in SUPPORTED_GATES]
    for name in SUPPORTED_GATES:
        if name not in ordered_names:
            ordered_names.append(name)
    return [
        {
            "name": name,
            "label": GATE_LABELS.get(name, name),
            "num_qubits": 2 if name in ("CTRL", "NCTRL") else SUPPORTED_GATES[name].num_qubits,
            "arity": SUPPORTED_GATES[name].num_qubits,
            "description": GATE_DESCRIPTIONS.get(name, name),
        }
        for name in ordered_names
    ]


def _list_examples(examples_dir: Path) -> List[Dict[str, Any]]:
    if not examples_dir.is_dir():
        return []
    items: List[Dict[str, Any]] = []
    for path in sorted(examples_dir.glob("*.json")):
        if not path.is_file() or not SAFE_EXAMPLE_NAME_RE.match(path.name):
            continue
        summary: Dict[str, Any] = {"name": path.name}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                summary["num_qubits"] = data.get("num_qubits")
                summary["layers"] = data.get("layers")
                fixed = data.get("fixed_gates")
                summary["fixed_count"] = len(fixed) if isinstance(fixed, list) else 0
                constraints = data.get("layer_gate_constraints")
                summary["constraint_count"] = (
                    len(constraints) if isinstance(constraints, list) else 0
                )
        except (OSError, json.JSONDecodeError):
            summary["invalid"] = True
        items.append(summary)
    return items


def _resolve_example_path(examples_dir: Path, raw_name: str) -> Path:
    name = raw_name.strip()
    if not name.endswith(".json"):
        name = f"{name}.json"
    if not SAFE_EXAMPLE_NAME_RE.match(name):
        raise ValueError(
            "Invalid circuit filename. Use letters, numbers, '.', '_', or '-' ending with .json."
        )
    resolved_dir = examples_dir.resolve()
    target = (resolved_dir / name).resolve()
    if target.parent != resolved_dir:
        raise ValueError("Invalid circuit filename path.")
    return target


class QuantumSolverHTTPServer(ThreadingHTTPServer):
    """Threading HTTP server storing QuantumSolver runtime configuration."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: Tuple[str, int],
        examples_dir: Path,
        static_dir: Path = STATIC_DIR,
        standalone_dir: Path = STANDALONE_DIR,
    ) -> None:
        self.examples_dir = examples_dir
        self.static_dir = static_dir
        self.standalone_dir = standalone_dir
        super().__init__(server_address, QuantumSolverRequestHandler)


class QuantumSolverRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler serving static assets and QuantumSolver REST endpoints."""

    server: QuantumSolverHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # pragma: no cover - quiet logging
        return

    def _send_json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, message: str, status: HTTPStatus) -> None:
        self._send_json({"error": message}, status=status)

    def _send_static_file(self, rel_path: str, *, root_dir: Optional[Path] = None) -> None:
        static_root = (root_dir if root_dir is not None else self.server.static_dir).resolve()
        candidate = (static_root / rel_path).resolve()
        try:
            candidate.relative_to(static_root)
        except ValueError:
            self._send_error_json("Forbidden static path.", HTTPStatus.FORBIDDEN)
            return

        if not candidate.is_file():
            self._send_error_json("File not found.", HTTPStatus.NOT_FOUND)
            return

        content_type, _ = mimetypes.guess_type(str(candidate))
        if not content_type:
            content_type = "application/octet-stream"
        if content_type.startswith("text/") or content_type in (
            "application/javascript",
            "application/json",
        ):
            content_type = f"{content_type}; charset=utf-8"

        data = candidate.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> Any:
        length_header = self.headers.get("Content-Length")
        if length_header is None:
            raise ValueError("Request body is required.")
        try:
            length = int(length_header)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header.") from exc
        if length < 0 or length > MAX_BODY_BYTES:
            raise ValueError(f"Request body exceeds limit of {MAX_BODY_BYTES} bytes.")
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON payload: {exc}") from exc

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            self._send_static_file("index.html")
            return

        if path == "/standalone":
            self.send_response(HTTPStatus.MOVED_PERMANENTLY)
            self.send_header("Location", "/standalone/")
            self.end_headers()
            return

        if path == "/standalone/" or path.startswith("/standalone/"):
            rel = unquote(path[len("/standalone/") :]).lstrip("/") or "index.html"
            self._send_static_file(rel, root_dir=self.server.standalone_dir)
            return

        if path.startswith("/static/"):
            rel = unquote(path[len("/static/") :]).lstrip("/")
            self._send_static_file(rel)
            return

        if path == "/api/meta":
            self._send_json(
                {
                    "gates": _gate_metadata(),
                    "examples": _list_examples(self.server.examples_dir),
                }
            )
            return

        if path == "/api/examples":
            self._send_json({"examples": _list_examples(self.server.examples_dir)})
            return

        if path.startswith("/api/examples/"):
            name = unquote(path[len("/api/examples/") :])
            try:
                target = _resolve_example_path(self.server.examples_dir, name)
            except ValueError as exc:
                self._send_error_json(str(exc), HTTPStatus.BAD_REQUEST)
                return
            if not target.is_file():
                self._send_error_json(f"Example '{name}' not found.", HTTPStatus.NOT_FOUND)
                return
            try:
                config = json.loads(target.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                self._send_error_json(f"Failed to read example: {exc}", HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            self._send_json({"name": target.name, "config": config})
            return

        self._send_error_json("Endpoint not found.", HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()
        except ValueError as exc:
            self._send_error_json(str(exc), HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/solve":
            self._handle_solve(body)
            return

        if path == "/api/simulate":
            self._handle_simulate(body)
            return

        if path == "/api/examples":
            self._handle_save_example(body)
            return

        self._send_error_json("Endpoint not found.", HTTPStatus.NOT_FOUND)

    def _handle_solve(self, body: Any) -> None:
        if not isinstance(body, dict):
            self._send_error_json("Solve payload must be a JSON object.", HTTPStatus.BAD_REQUEST)
            return

        if "config" in body and isinstance(body["config"], dict):
            raw_config = body["config"]
            timeout_raw = body.get("timeout_seconds", 15.0)
        else:
            raw_config = body
            timeout_raw = body.get("timeout_seconds", 15.0)

        timeout_seconds: Optional[float]
        if timeout_raw is None:
            timeout_seconds = None
        else:
            try:
                timeout_seconds = float(timeout_raw)
                if timeout_seconds <= 0 or timeout_seconds > 120:
                    raise ValueError
            except (TypeError, ValueError):
                self._send_error_json(
                    "timeout_seconds must be a number between 0 and 120.",
                    HTTPStatus.BAD_REQUEST,
                )
                return

        try:
            puzzle = parse_config(raw_config)
            start_time = time.perf_counter()
            result = solve_config(puzzle, timeout_seconds=timeout_seconds)
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        except ValueError as exc:
            self._send_error_json(str(exc), HTTPStatus.BAD_REQUEST)
            return

        timeline = render_timeline(
            puzzle.initial_state,
            result.sequence,
            intermediate_states=result.states,
            final_state=result.final_state,
            layer_operations=result.layer_operations,
        )

        self._send_json(
            {
                "result": result_to_payload(result),
                "timed_out": result.timed_out,
                "elapsed_ms": round(elapsed_ms, 2),
                "timeline": timeline,
                "initial_state": _state_to_dict(puzzle.initial_state),
                "target_state": _state_to_dict(puzzle.target_state),
            }
        )

    def _handle_simulate(self, body: Any) -> None:
        if not isinstance(body, dict):
            self._send_error_json("Simulate payload must be a JSON object.", HTTPStatus.BAD_REQUEST)
            return

        try:
            num_qubits = int(body["num_qubits"])
            if num_qubits <= 0:
                raise ValueError
        except (KeyError, TypeError, ValueError):
            self._send_error_json(
                "Simulation requires a positive integer 'num_qubits'.",
                HTTPStatus.BAD_REQUEST,
            )
            return

        bit_order = body.get("bit_order", "msb")
        raw_layers = body.get("layers")
        if raw_layers is not None:
            if not isinstance(raw_layers, list):
                self._send_error_json("'layers' must be a list of operation lists.", HTTPStatus.BAD_REQUEST)
                return
            try:
                initial_state = parse_amplitudes(body.get("initial_state"), "initial")
                layer_steps = simulate_layers(
                    num_qubits, initial_state, raw_layers, bit_order=bit_order
                )
            except ValueError as exc:
                self._send_error_json(str(exc), HTTPStatus.BAD_REQUEST)
                return

            final_state = layer_steps[-1][1] if layer_steps else initial_state
            self._send_json(
                {
                    "initial_state": _state_to_dict(initial_state),
                    "final_state": _state_to_dict(final_state),
                    "steps": [
                        {
                            "layer": index,
                            "operations": [
                                {"gate": op.gate.name, "targets": list(op.targets)}
                                for op in layer_ops
                            ],
                            "state": _state_to_dict(state),
                        }
                        for index, (layer_ops, state) in enumerate(layer_steps, start=1)
                    ],
                }
            )
            return

        raw_ops = body.get("operations", [])
        if not isinstance(raw_ops, list):
            self._send_error_json("'operations' must be a list.", HTTPStatus.BAD_REQUEST)
            return

        try:
            initial_state = parse_amplitudes(body.get("initial_state"), "initial")
            steps = simulate_operations(num_qubits, initial_state, raw_ops, bit_order=bit_order)
        except ValueError as exc:
            self._send_error_json(str(exc), HTTPStatus.BAD_REQUEST)
            return

        final_state = steps[-1][1] if steps else initial_state
        self._send_json(
            {
                "initial_state": _state_to_dict(initial_state),
                "final_state": _state_to_dict(final_state),
                "steps": [
                    {
                        "layer": index,
                        "operation": {
                            "gate": operation.gate.name,
                            "targets": list(operation.targets),
                        },
                        "state": _state_to_dict(state),
                    }
                    for index, (operation, state) in enumerate(steps, start=1)
                ],
            }
        )

    def _handle_save_example(self, body: Any) -> None:
        if not isinstance(body, dict):
            self._send_error_json("Save payload must be a JSON object.", HTTPStatus.BAD_REQUEST)
            return
        name = body.get("name")
        config = body.get("config")
        if not isinstance(name, str) or not name.strip():
            self._send_error_json("A circuit filename 'name' is required.", HTTPStatus.BAD_REQUEST)
            return
        if not isinstance(config, dict):
            self._send_error_json("A valid 'config' object is required.", HTTPStatus.BAD_REQUEST)
            return

        try:
            # Validate config before writing so saved files always run cleanly in CLI.
            parse_config(config)
            target = _resolve_example_path(self.server.examples_dir, name)
        except ValueError as exc:
            self._send_error_json(str(exc), HTTPStatus.BAD_REQUEST)
            return

        self.server.examples_dir.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        self._send_json(
            {
                "saved": target.name,
                "examples": _list_examples(self.server.examples_dir),
            },
            status=HTTPStatus.CREATED,
        )


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    examples_dir: Optional[Path] = None,
    static_dir: Path = STATIC_DIR,
    standalone_dir: Path = STANDALONE_DIR,
) -> QuantumSolverHTTPServer:
    resolved_examples = (
        Path(examples_dir) if examples_dir is not None else _default_examples_dir()
    )
    return QuantumSolverHTTPServer(
        (host, port),
        examples_dir=resolved_examples,
        static_dir=static_dir,
        standalone_dir=standalone_dir,
    )


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Launch the local QuantumSolver web UI for exploring and solving quantum circuits."
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface to bind (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Port to listen on (default: 8765).",
    )
    parser.add_argument(
        "--examples-dir",
        type=Path,
        default=None,
        help="Directory for loading and saving circuit JSON files (default: ./examples).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the UI in the default browser.",
    )
    return parser


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    server = create_server(
        host=args.host,
        port=args.port,
        examples_dir=args.examples_dir,
    )
    bound_host, bound_port = server.server_address[:2]
    url = f"http://{bound_host}:{bound_port}/"
    print(f"QuantumSolver Web UI (Python backend) listening at {url}")
    print(f"Standalone In-Browser JS UI available at         {url}standalone/")
    print("Press Ctrl+C to stop.")

    if not args.no_browser:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down QuantumSolver Web UI.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
