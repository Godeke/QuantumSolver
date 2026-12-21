import json
import math
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from quantum_solver.config import parse_config, simulate_operations
from quantum_solver.solver import GateSequenceSolver
from quantum_solver.state import QuantumState
from quantum_solver.web import create_server


class ConfigAndTimeoutTest(unittest.TestCase):
    def test_parse_config_auto_includes_fixed_gate_when_allowed_omitted(self) -> None:
        raw = {
            "num_qubits": 1,
            "layers": 2,
            "initial_state": [[1.0, 0.0], [0.0, 0.0]],
            "target_state": [[0.0, 0.0], [1.0, 0.0]],
            "fixed_gates": [{"step": 1, "gate": "H", "targets": [0]}],
            "global_allowed_gates": ["Z", "H"],
        }
        puzzle = parse_config(raw)
        self.assertEqual(puzzle.num_qubits, 1)
        self.assertEqual(puzzle.layers, 2)
        self.assertIn("H", puzzle.allowed_gates or [])
        self.assertEqual(puzzle.fixed_gates[0][0].gate.name, "H")

    def test_parse_config_allows_disjoint_fixed_gates_on_same_step(self) -> None:
        raw = {
            "num_qubits": 2,
            "layers": 2,
            "initial_state": [[1, 0], [0, 0], [0, 0], [0, 0]],
            "target_state": [[0, 0], [0, 0], [0, 0], [1, 0]],
            "fixed_gates": [
                {"step": 1, "gate": "X", "targets": [0]},
                {"step": 1, "gate": "X", "targets": [1]},
            ],
            "allowed_gates": ["X"],
        }
        puzzle = parse_config(raw)
        self.assertEqual(len(puzzle.fixed_gates[0]), 2)

    def test_parse_config_rejects_overlapping_fixed_gates_on_same_step(self) -> None:
        raw = {
            "num_qubits": 2,
            "layers": 2,
            "initial_state": [[1, 0], [0, 0], [0, 0], [0, 0]],
            "target_state": [[0, 0], [0, 0], [0, 0], [1, 0]],
            "fixed_gates": [
                {"step": 1, "gate": "X", "targets": [0]},
                {"step": 1, "gate": "Z", "targets": [0]},
            ],
            "allowed_gates": ["X", "Z"],
        }
        with self.assertRaises(ValueError):
            parse_config(raw)

    def test_simulate_operations_creates_bell_state(self) -> None:
        start = QuantumState.from_amplitudes([1.0, 0.0, 0.0, 0.0])
        steps = simulate_operations(
            2,
            start,
            [
                {"gate": "H", "targets": [0]},
                {"gate": "CNOT", "targets": [0, 1]},
            ],
        )
        self.assertEqual(len(steps), 2)
        final_state = steps[-1][1]
        amp = 1.0 / math.sqrt(2.0)
        self.assertAlmostEqual(final_state.amplitudes[0].real, amp, places=7)
        self.assertAlmostEqual(final_state.amplitudes[3].real, amp, places=7)

    def test_solver_cancel_event_aborts_cleanly(self) -> None:
        start = QuantumState.from_amplitudes([1.0, 0.0])
        target = QuantumState.from_amplitudes([0.0, 1.0])
        solver = GateSequenceSolver(num_qubits=1, allowed_gates=["H", "S", "T", "X"])
        cancel = threading.Event()
        cancel.set()
        result = solver.solve(start, target, max_layers=6, cancel_event=cancel)
        self.assertFalse(result.success)
        self.assertTrue(result.timed_out)


class WebApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.examples_dir = Path(self._tmpdir.name)
        sample = {
            "num_qubits": 2,
            "layers": 2,
            "initial_state": [[1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
            "target_state": [
                [1.0 / math.sqrt(2.0), 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [1.0 / math.sqrt(2.0), 0.0],
            ],
            "allowed_gates": ["H", "CNOT"],
            "tolerance": 1e-6,
        }
        (self.examples_dir / "bell_state.json").write_text(
            json.dumps(sample), encoding="utf-8"
        )
        self.server = create_server(host="127.0.0.1", port=0, examples_dir=self.examples_dir)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=2)
        self._tmpdir.cleanup()

    def _get(self, path: str) -> tuple[int, str, bytes]:
        with urlopen(f"{self.base_url}{path}") as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()

    def _post_json(self, path: str, payload: dict) -> tuple[int, dict]:
        data = json.dumps(payload).encode("utf-8")
        req = Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(req) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            try:
                return exc.code, json.loads(exc.read().decode("utf-8"))
            finally:
                exc.close()

    def test_serves_static_ui_assets(self) -> None:
        status, ctype, body = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        self.assertIn(b"QuantumSolver", body)

        status_js, _, body_js = self._get("/static/app.js")
        self.assertEqual(status_js, 200)
        self.assertIn(b"evalMathExpression", body_js)

        status_css, _, body_css = self._get("/static/styles.css")
        self.assertEqual(status_css, 200)
        self.assertIn(b".circuit-grid", body_css)

        status_standalone, ctype_standalone, body_standalone = self._get("/standalone/")
        self.assertEqual(status_standalone, 200)
        self.assertIn("text/html", ctype_standalone)
        self.assertIn(b"In-Browser JS", body_standalone)

        status_engine, _, body_engine = self._get("/standalone/quantum-solver.js")
        self.assertEqual(status_engine, 200)
        self.assertIn(b"GateSequenceSolver", body_engine)

    def test_meta_and_example_loading(self) -> None:
        status, _, raw = self._get("/api/meta")
        self.assertEqual(status, 200)
        meta = json.loads(raw.decode("utf-8"))
        gate_names = [g["name"] for g in meta["gates"]]
        self.assertIn("H", gate_names)
        self.assertIn("CNOT", gate_names)
        self.assertEqual([e["name"] for e in meta["examples"]], ["bell_state.json"])

        status_ex, _, raw_ex = self._get("/api/examples/bell_state.json")
        self.assertEqual(status_ex, 200)
        ex_payload = json.loads(raw_ex.decode("utf-8"))
        self.assertEqual(ex_payload["config"]["num_qubits"], 2)

    def test_solve_endpoint_success_and_validation(self) -> None:
        status, payload = self._post_json(
            "/api/solve",
            {
                "timeout_seconds": 5,
                "config": {
                    "num_qubits": 2,
                    "layers": 2,
                    "initial_state": [[1, 0], [0, 0], [0, 0], [0, 0]],
                    "target_state": [
                        [1 / math.sqrt(2), 0],
                        [0, 0],
                        [0, 0],
                        [1 / math.sqrt(2), 0],
                    ],
                    "allowed_gates": ["H", "CNOT"],
                },
            },
        )
        self.assertEqual(status, 200)
        self.assertTrue(payload["result"]["success"])
        self.assertFalse(payload["timed_out"])
        self.assertEqual(payload["result"]["layers_used"], 2)
        self.assertIn("CNOT q0->q1", payload["timeline"])

        bad_status, bad_payload = self._post_json(
            "/api/solve",
            {"config": {"num_qubits": 0, "layers": 2}},
        )
        self.assertEqual(bad_status, 400)
        self.assertIn("error", bad_payload)

    def test_simulate_endpoint(self) -> None:
        status, payload = self._post_json(
            "/api/simulate",
            {
                "num_qubits": 1,
                "initial_state": [[1, 0], [0, 0]],
                "operations": [
                    {"gate": "H", "targets": [0]},
                    {"gate": "S", "targets": [0]},
                ],
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(payload["steps"]), 2)
        final_amps = payload["final_state"]["amplitudes"]
        self.assertAlmostEqual(final_amps[0][0], 1 / math.sqrt(2), places=6)
        self.assertAlmostEqual(final_amps[1][1], 1 / math.sqrt(2), places=6)

        # Layer-aware simulation with CTRL turning off Y on |00>
        status2, payload2 = self._post_json(
            "/api/simulate",
            {
                "num_qubits": 2,
                "initial_state": [[1, 0], [0, 0], [0, 0], [0, 0]],
                "layers": [
                    [{"gate": "CTRL", "targets": [0]}, {"gate": "Y", "targets": [1]}]
                ],
            },
        )
        self.assertEqual(status2, 200)
        self.assertAlmostEqual(payload2["final_state"]["amplitudes"][0][0], 1.0, places=6)

    def test_save_example_and_reject_path_traversal(self) -> None:
        status, payload = self._post_json(
            "/api/examples",
            {
                "name": "custom_test",
                "config": {
                    "num_qubits": 1,
                    "layers": 2,
                    "initial_state": [[1, 0], [0, 0]],
                    "target_state": [[0, 0], [1, 0]],
                    "allowed_gates": ["X"],
                },
            },
        )
        self.assertEqual(status, 201)
        self.assertEqual(payload["saved"], "custom_test.json")
        self.assertTrue((self.examples_dir / "custom_test.json").is_file())

        bad_status, _ = self._post_json(
            "/api/examples",
            {
                "name": "../escape.json",
                "config": {
                    "num_qubits": 1,
                    "layers": 1,
                    "initial_state": [[1, 0], [0, 0]],
                    "target_state": [[0, 0], [1, 0]],
                    "allowed_gates": ["X"],
                },
            },
        )
        self.assertEqual(bad_status, 400)

        with self.assertRaises(HTTPError) as ctx:
            self._get("/static/..%2F..%2FREADME.md")
        try:
            self.assertIn(ctx.exception.code, (400, 403, 404))
        finally:
            ctx.exception.close()

    def test_baseline_repo_examples_solve_via_api(self) -> None:
        repo_examples = Path(__file__).resolve().parents[1] / "examples"
        baseline_examples = (
            "bell_state.json",
            "fixed_gate_compensation.json",
            "fixed_prefix_minus_state.json",
            "layer_constraints_with_global.json",
        )
        for name in baseline_examples:
            example_path = repo_examples / name
            with self.subTest(example=name):
                config = json.loads(example_path.read_text(encoding="utf-8"))
                status, payload = self._post_json(
                    "/api/solve", {"config": config, "timeout_seconds": 10}
                )
                self.assertEqual(status, 200)
                self.assertTrue(payload["result"]["success"])
                self.assertFalse(payload["timed_out"])


if __name__ == "__main__":
    unittest.main()
