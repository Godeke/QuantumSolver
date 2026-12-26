import json
import math
from pathlib import Path
import shutil
import subprocess
import unittest

from quantum_solver.config import parse_config, simulate_layers, simulate_operations, solve_config
from quantum_solver.persistence import result_to_payload
from quantum_solver.timeline import render_timeline


REPO_ROOT = Path(__file__).resolve().parents[1]
JS_SOLVER_PATH = REPO_ROOT / "docs" / "quantum-solver.js"
NODE_BIN = shutil.which("node")


def _run_js(script: str, stdin_payload: dict) -> dict:
    assert NODE_BIN is not None
    proc = subprocess.run(
        [NODE_BIN, "-e", script, str(JS_SOLVER_PATH)],
        input=json.dumps(stdin_payload),
        text=True,
        capture_output=True,
        check=True,
        timeout=20,
    )
    return json.loads(proc.stdout)


@unittest.skipIf(NODE_BIN is None, "Node.js is required for JS solver parity tests.")
class JsSolverParityTest(unittest.TestCase):
    def _solve_js(self, raw_config: dict, timeout_seconds: float = 10.0) -> dict:
        script = (
            "const fs = require('fs');"
            "const qs = require(process.argv[1]);"
            "const input = JSON.parse(fs.readFileSync(0, 'utf8'));"
            "const out = qs.solveConfig(input.config, { timeoutSeconds: input.timeoutSeconds });"
            "process.stdout.write(JSON.stringify(out));"
        )
        return _run_js(script, {"config": raw_config, "timeoutSeconds": timeout_seconds})

    def _simulate_js(self, payload: dict) -> dict:
        script = (
            "const fs = require('fs');"
            "const qs = require(process.argv[1]);"
            "const input = JSON.parse(fs.readFileSync(0, 'utf8'));"
            "const out = qs.simulateConfig(input);"
            "process.stdout.write(JSON.stringify(out));"
        )
        return _run_js(script, payload)

    def _assert_amplitudes_close(self, py_amps, js_amps, places: int = 7) -> None:
        self.assertEqual(len(py_amps), len(js_amps))
        for (pr, pi), (jr, ji) in zip(py_amps, js_amps):
            self.assertAlmostEqual(pr, jr, places=places)
            self.assertAlmostEqual(pi, ji, places=places)

    def test_all_gates_simulation_parity(self) -> None:
        initial = [[0.3, -0.4], [0.5, 0.2], [-0.1, 0.6], [0.25, -0.15]]
        operations = [
            {"gate": "H", "targets": [0]},
            {"gate": "X", "targets": [1]},
            {"gate": "Y", "targets": [0]},
            {"gate": "Z", "targets": [1]},
            {"gate": "S", "targets": [0]},
            {"gate": "SDG", "targets": [1]},
            {"gate": "SX", "targets": [1]},
            {"gate": "SXDG", "targets": [0]},
            {"gate": "SY", "targets": [1]},
            {"gate": "T", "targets": [0]},
            {"gate": "TDG", "targets": [1]},
            {"gate": "R4", "targets": [0]},
            {"gate": "I", "targets": [1]},
            {"gate": "CNOT", "targets": [0, 1]},
            {"gate": "CNOT", "targets": [1, 0]},
            {"gate": "SWAP", "targets": [0, 1]},
        ]
        py_puzzle = parse_config(
            {
                "num_qubits": 2,
                "layers": 1,
                "initial_state": initial,
                "target_state": initial,
            }
        )
        py_steps = simulate_operations(2, py_puzzle.initial_state, operations)
        js_out = self._simulate_js(
            {"num_qubits": 2, "initial_state": initial, "operations": operations}
        )

        self.assertEqual(len(py_steps), len(js_out["steps"]))
        for (py_op, py_state), js_step in zip(py_steps, js_out["steps"]):
            self.assertEqual(py_op.gate.name, js_step["operation"]["gate"])
            self.assertEqual(list(py_op.targets), js_step["operation"]["targets"])
            py_pairs = [[a.real, a.imag] for a in py_state.amplitudes]
            self._assert_amplitudes_close(py_pairs, js_step["state"]["amplitudes"])

    def test_baseline_examples_match_python_solver(self) -> None:
        examples_dir = REPO_ROOT / "examples"
        baseline = (
            "bell_state.json",
            "fixed_gate_compensation.json",
            "fixed_prefix_minus_state.json",
            "layer_constraints_with_global.json",
        )
        for name in baseline:
            with self.subTest(example=name):
                raw_config = json.loads((examples_dir / name).read_text(encoding="utf-8"))
                puzzle = parse_config(raw_config)
                py_res = solve_config(puzzle, timeout_seconds=10.0)
                py_payload = result_to_payload(py_res)
                py_timeline = render_timeline(
                    puzzle.initial_state,
                    py_res.sequence,
                    intermediate_states=py_res.states,
                    final_state=py_res.final_state,
                )

                js_out = self._solve_js(raw_config, timeout_seconds=10.0)
                js_payload = js_out["result"]

                self.assertEqual(py_payload["success"], js_payload["success"])
                self.assertEqual(py_payload["layers_used"], js_payload["layers_used"])
                self.assertEqual(py_payload["sequence"], js_payload["sequence"])
                self.assertAlmostEqual(py_payload["distance"], js_payload["distance"], places=7)
                self._assert_amplitudes_close(
                    py_payload["final_state"]["amplitudes"],
                    js_payload["final_state"]["amplitudes"],
                )
                # Ensure timeline header and operations match
                self.assertIn("Initial state:", js_out["timeline"])
                self.assertIn("Final state:", js_out["timeline"])
                self.assertEqual(
                    [line for line in py_timeline.splitlines() if line.startswith("Layer ")],
                    [line for line in js_out["timeline"].splitlines() if line.startswith("Layer ")],
                )

    def test_layer_constraints_and_unsolvable_parity(self) -> None:
        constrained_cfg = {
            "num_qubits": 1,
            "layers": 4,
            "initial_state": [[1, 0], [0, 0]],
            "target_state": [[0, 0], [1, 0]],
            "allowed_gates": ["H", "S"],
            "layer_gate_constraints": [{"step": 1, "allowed_gates": ["H"]}],
        }
        py_res = solve_config(parse_config(constrained_cfg))
        js_out = self._solve_js(constrained_cfg)
        self.assertEqual(py_res.success, js_out["result"]["success"])
        self.assertEqual(
            [op.gate.name for op in py_res.sequence],
            [op["gate"] for op in js_out["result"]["sequence"]],
        )

        # Unsolvable within 1 layer
        amp = 1.0 / math.sqrt(2.0)
        impossible_cfg = {
            "num_qubits": 2,
            "layers": 1,
            "initial_state": [[1, 0], [0, 0], [0, 0], [0, 0]],
            "target_state": [[amp, 0], [0, 0], [0, 0], [amp, 0]],
            "allowed_gates": ["H", "CNOT"],
        }
        py_fail = solve_config(parse_config(impossible_cfg))
        js_fail = self._solve_js(impossible_cfg)
        self.assertFalse(py_fail.success)
        self.assertFalse(js_fail["result"]["success"])
        self.assertAlmostEqual(py_fail.distance, js_fail["result"]["distance"], places=7)

    def test_parallel_layers_three_qubit_fixed_z_parity(self) -> None:
        cfg = {
            "num_qubits": 3,
            "layers": 4,
            "initial_state": [[1, 0]] + [[0, 0]] * 7,
            "target_state": [[0, 0]] * 7 + [[1, 0]],
            "fixed_gates": [
                {"step": 2, "gate": "Z", "targets": [0]},
                {"step": 3, "gate": "Z", "targets": [1]},
                {"step": 4, "gate": "Z", "targets": [2]},
            ],
            "global_allowed_gates": ["Z", "X"],
            "tolerance": 1e-6,
        }
        py_res = solve_config(parse_config(cfg), timeout_seconds=10.0)
        py_payload = result_to_payload(py_res)
        js_out = self._solve_js(cfg, timeout_seconds=10.0)
        js_payload = js_out["result"]

        self.assertTrue(py_payload["success"])
        self.assertTrue(js_payload["success"])
        self.assertEqual(py_payload["layers_used"], 4)
        self.assertEqual(js_payload["layers_used"], 4)
        self.assertEqual(py_payload["layers"], js_payload["layers"])
        self.assertAlmostEqual(py_payload["distance"], js_payload["distance"], places=7)
        self._assert_amplitudes_close(
            py_payload["final_state"]["amplitudes"],
            js_payload["final_state"]["amplitudes"],
        )

    def test_five_layer_fixed_y_ctrl_optimal_three_gate_parity(self) -> None:
        cfg = {
            "num_qubits": 3,
            "layers": 5,
            "initial_state": [[1, 0]] + [[0, 0]] * 7,
            "target_state": [[1, 0]] + [[0, 0]] * 7,
            "fixed_gates": [
                {"step": 1, "gate": "Y", "targets": [2]},
                {"step": 2, "gate": "Y", "targets": [1]},
                {"step": 3, "gate": "Y", "targets": [0]},
                {"step": 4, "gate": "Y", "targets": [1]},
                {"step": 5, "gate": "Y", "targets": [2]},
            ],
            "global_allowed_gates": ["X", "CNOT"],
            "tolerance": 1e-6,
        }
        py_res = solve_config(parse_config(cfg), timeout_seconds=10.0)
        py_payload = result_to_payload(py_res)
        js_out = self._solve_js(cfg, timeout_seconds=10.0)
        js_payload = js_out["result"]

        self.assertTrue(py_payload["success"])
        self.assertTrue(js_payload["success"])
        self.assertEqual(py_payload["layers_used"], 5)
        self.assertEqual(py_payload["layers"], js_payload["layers"])
        added_gates = sum(len(layer) for layer in js_payload["layers"]) - 5
        self.assertEqual(added_gates, 3)
        self.assertAlmostEqual(js_payload["distance"], 0.0, places=7)

    def test_bit_order_msb_and_lsb_parity(self) -> None:
        amp = 1.0 / math.sqrt(2.0)
        for bit_order in ("msb", "lsb"):
            with self.subTest(bit_order=bit_order):
                cfg = {
                    "num_qubits": 2,
                    "layers": 3,
                    "initial_state": [[1, 0], [0, 0], [0, 0], [0, 0]],
                    "target_state": [[0, 0], [amp, 0], [-amp, 0], [0, 0]],
                    "allowed_gates": ["H", "X", "CTRL"],
                    "bit_order": bit_order,
                    "tolerance": 1e-6,
                }
                py_res = solve_config(parse_config(cfg), timeout_seconds=5.0)
                py_payload = result_to_payload(py_res)
                js_out = self._solve_js(cfg, timeout_seconds=5.0)
                js_payload = js_out["result"]

                self.assertTrue(py_payload["success"])
                self.assertTrue(js_payload["success"])
                self.assertEqual(py_payload["layers"], js_payload["layers"])
                self._assert_amplitudes_close(
                    py_payload["final_state"]["amplitudes"],
                    js_payload["final_state"]["amplitudes"],
                )

    def test_new_operators_layer_simulation_and_solve_parity(self) -> None:
        # 1. Layer simulation parity with NCTRL, CTRL+NCTRL, and Fredkin (CTRL+SWAP)
        initial_3q = [
            [0.2, 0.1],
            [-0.1, 0.3],
            [0.4, -0.2],
            [0.05, 0.15],
            [-0.3, -0.1],
            [0.25, 0.35],
            [-0.2, 0.45],
            [0.3, -0.25],
        ]
        layers = [
            [
                {"gate": "NCTRL", "targets": [0]},
                {"gate": "SDG", "targets": [1]},
                {"gate": "SY", "targets": [2]},
            ],
            [
                {"gate": "CTRL", "targets": [0]},
                {"gate": "NCTRL", "targets": [1]},
                {"gate": "R4", "targets": [2]},
            ],
            [
                {"gate": "CTRL", "targets": [0]},
                {"gate": "SWAP", "targets": [1, 2]},
            ],
            [
                {"gate": "SXDG", "targets": [0]},
                {"gate": "TDG", "targets": [1]},
            ],
        ]
        py_dummy = parse_config(
            {
                "num_qubits": 3,
                "layers": 1,
                "initial_state": initial_3q,
                "target_state": initial_3q,
            }
        )
        py_layer_steps = simulate_layers(3, py_dummy.initial_state, layers, bit_order="msb")
        js_sim = self._simulate_js(
            {
                "num_qubits": 3,
                "initial_state": initial_3q,
                "layers": layers,
                "bit_order": "msb",
            }
        )
        self.assertEqual(len(py_layer_steps), len(js_sim["steps"]))
        for (_, py_state), js_step in zip(py_layer_steps, js_sim["steps"]):
            py_pairs = [[a.real, a.imag] for a in py_state.amplitudes]
            self._assert_amplitudes_close(py_pairs, js_step["state"]["amplitudes"])

        # 2. Solve parity with SWAP + NCTRL + SDG/TDG/R4
        amp = 1.0 / math.sqrt(2.0)
        cases = [
            {
                "name": "swap_one_layer",
                "config": {
                    "num_qubits": 2,
                    "layers": 2,
                    "initial_state": [[0, 0], [1, 0], [0, 0], [0, 0]],
                    "target_state": [[0, 0], [0, 0], [1, 0], [0, 0]],
                    "allowed_gates": ["SWAP", "H"],
                },
            },
            {
                "name": "nctrl_zero_controlled_flip",
                "config": {
                    "num_qubits": 2,
                    "layers": 1,
                    "initial_state": [[amp, 0], [0, 0], [amp, 0], [0, 0]],
                    "target_state": [[0, 0], [amp, 0], [amp, 0], [0, 0]],
                    "allowed_gates": ["X", "NCTRL"],
                },
            },
            {
                "name": "adjoint_phase_tdg",
                "config": {
                    "num_qubits": 1,
                    "layers": 2,
                    "initial_state": [[1, 0], [0, 0]],
                    "target_state": [[amp, 0], [0.5, -0.5]],
                    "allowed_gates": ["H", "TDG"],
                },
            },
            {
                "name": "r4_phase_synthesis",
                "config": {
                    "num_qubits": 1,
                    "layers": 2,
                    "initial_state": [[1, 0], [0, 0]],
                    "target_state": [
                        [amp, 0],
                        [amp * math.cos(math.pi / 8), amp * math.sin(math.pi / 8)],
                    ],
                    "allowed_gates": ["H", "R4"],
                },
            },
        ]
        for case in cases:
            with self.subTest(case=case["name"]):
                py_res = solve_config(parse_config(case["config"]), timeout_seconds=5.0)
                py_payload = result_to_payload(py_res)
                js_out = self._solve_js(case["config"], timeout_seconds=5.0)
                js_payload = js_out["result"]

                self.assertTrue(py_payload["success"])
                self.assertTrue(js_payload["success"])
                self.assertEqual(py_payload["layers_used"], js_payload["layers_used"])
                self.assertEqual(py_payload["layers"], js_payload["layers"])
                self._assert_amplitudes_close(
                    py_payload["final_state"]["amplitudes"],
                    js_payload["final_state"]["amplitudes"],
                )


if __name__ == "__main__":
    unittest.main()
