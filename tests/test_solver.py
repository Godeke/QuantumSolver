import json
import math
import tempfile
import unittest

from quantum_solver.gates import GateOperation, SUPPORTED_GATES
from quantum_solver.solver import GateSequenceSolver
from quantum_solver.state import QuantumState
from quantum_solver.timeline import render_timeline


class GateSequenceSolverTest(unittest.TestCase):
    def test_single_qubit_x_gate(self) -> None:
        start = QuantumState.from_amplitudes([1.0, 0.0])
        target = QuantumState.from_amplitudes([0.0, 1.0])
        solver = GateSequenceSolver(num_qubits=1, allowed_gates=["X"])
        result = solver.solve(start, target, max_layers=1)
        self.assertTrue(result.success)
        self.assertEqual(len(result.sequence), 1)
        self.assertAlmostEqual(result.distance, 0.0, places=7)
        self.assertEqual(len(result.states), len(result.sequence))
        self.assertEqual(result.states[-1].amplitudes, result.final_state.amplitudes)

    def test_two_qubit_bell_state(self) -> None:
        amp = 1.0 / math.sqrt(2.0)
        start = QuantumState.from_amplitudes([1.0, 0.0, 0.0, 0.0])
        target = QuantumState.from_amplitudes([amp, 0.0, 0.0, amp])
        solver = GateSequenceSolver(num_qubits=2, allowed_gates=["H", "CNOT"])
        result = solver.solve(start, target, max_layers=3)
        self.assertTrue(result.success)
        self.assertLessEqual(len(result.sequence), 2)
        self.assertEqual(len(result.states), len(result.sequence))

    def test_failure_when_layers_too_small(self) -> None:
        amp = 1.0 / math.sqrt(2.0)
        start = QuantumState.from_amplitudes([1.0, 0.0, 0.0, 0.0])
        target = QuantumState.from_amplitudes([amp, 0.0, 0.0, amp])
        solver = GateSequenceSolver(num_qubits=2, allowed_gates=["H", "CNOT"])
        result = solver.solve(start, target, max_layers=1)
        self.assertFalse(result.success)
        self.assertGreater(result.distance, 0.0)
        self.assertEqual(len(result.states), len(result.sequence))

    def test_write_result_persists_sequence(self) -> None:
        from pathlib import Path
        from quantum_solver.persistence import write_result

        start = QuantumState.from_amplitudes([1.0, 0.0])
        target = QuantumState.from_amplitudes([0.0, 1.0])
        solver = GateSequenceSolver(num_qubits=1, allowed_gates=["X"])
        result = solver.solve(start, target, max_layers=1)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "result.json"
            write_result(result, path)

            payload = json.loads(path.read_text())
            self.assertTrue(payload["success"])
            self.assertEqual(payload["sequence"], [{"gate": "X", "targets": [0]}])
            self.assertEqual(len(payload["steps"]), 1)
            self.assertEqual(payload["steps"][0]["operation"], {"gate": "X", "targets": [0]})
            amplitudes = payload["final_state"]["amplitudes"]
            self.assertEqual(amplitudes[0], [0.0, 0.0])
            self.assertEqual(amplitudes[1], [1.0, 0.0])

    def test_render_timeline_no_operations(self) -> None:
        state = QuantumState.from_amplitudes([1.0, 0.0])
        timeline = render_timeline(
            state,
            [],
            intermediate_states=[],
            final_state=state,
        )
        self.assertIn("Timeline: (no operations)", timeline)
        self.assertIn("|0>", timeline)

    def test_render_timeline_with_operations(self) -> None:
        start = QuantumState.from_amplitudes([1.0, 0.0, 0.0, 0.0])
        target_amp = 1.0 / math.sqrt(2.0)
        target = QuantumState.from_amplitudes([target_amp, 0.0, 0.0, target_amp])
        solver = GateSequenceSolver(num_qubits=2, allowed_gates=["H", "CNOT"])
        result = solver.solve(start, target, max_layers=3)
        timeline = render_timeline(
            start,
            result.sequence,
            intermediate_states=result.states,
            final_state=result.final_state,
        )
        self.assertIn("Layer 1", timeline)
        self.assertIn("H q0", timeline)
        self.assertIn("CNOT q0->q1", timeline)
        self.assertIn("Final state:", timeline)

    def test_fixed_gate_requires_compensation(self) -> None:
        start = QuantumState.from_amplitudes([1.0, 0.0])
        target = QuantumState.from_amplitudes([1.0, 0.0])
        fixed = {1: GateOperation(gate=SUPPORTED_GATES["X"], targets=(0,))}
        solver = GateSequenceSolver(num_qubits=1, allowed_gates=["X"], fixed_operations=fixed)
        result = solver.solve(start, target, max_layers=2)
        self.assertTrue(result.success)
        self.assertEqual(len(result.sequence), 2)
        self.assertEqual([op.gate.name for op in result.sequence], ["X", "X"])
        self.assertAlmostEqual(result.distance, 0.0, places=7)
        self.assertEqual(result.final_state.amplitudes, target.amplitudes)

    def test_fixed_gate_beyond_max_layers_raises(self) -> None:
        start = QuantumState.from_amplitudes([1.0, 0.0])
        target = QuantumState.from_amplitudes([1.0, 0.0])
        fixed = {2: GateOperation(gate=SUPPORTED_GATES["X"], targets=(0,))}
        solver = GateSequenceSolver(num_qubits=1, allowed_gates=["X"], fixed_operations=fixed)
        with self.assertRaises(ValueError):
            solver.solve(start, target, max_layers=2)

    def test_global_gate_allowlist_with_fixed_sequence(self) -> None:
        start = QuantumState.from_amplitudes([1.0, 0.0])
        target = QuantumState.from_amplitudes([0.0, 1.0])
        fixed = {
            0: GateOperation(gate=SUPPORTED_GATES["H"], targets=(0,)),
            1: GateOperation(gate=SUPPORTED_GATES["S"], targets=(0,)),
            2: GateOperation(gate=SUPPORTED_GATES["S"], targets=(0,)),
            3: GateOperation(gate=SUPPORTED_GATES["S"], targets=(0,)),
            4: GateOperation(gate=SUPPORTED_GATES["S"], targets=(0,)),
            5: GateOperation(gate=SUPPORTED_GATES["Z"], targets=(0,)),
        }
        solver = GateSequenceSolver(
            num_qubits=1,
            allowed_gates=["H", "S", "Z", "X"],
            fixed_operations=fixed,
            default_layer_gate_allowlist=["H", "S", "Z"],
        )
        result = solver.solve(start, target, max_layers=7)
        self.assertTrue(result.success)
        self.assertEqual(len(result.sequence), 7)
        self.assertEqual([op.gate.name for op in result.sequence[:6]], ["H", "S", "S", "S", "S", "Z"])
        self.assertEqual(result.sequence[6].gate.name, "H")
        self.assertAlmostEqual(result.distance, 0.0, places=7)
        final = result.final_state.amplitudes
        self.assertAlmostEqual(final[0].real, target.amplitudes[0].real, places=7)
        self.assertAlmostEqual(final[1].real, target.amplitudes[1].real, places=7)
        self.assertAlmostEqual(final[0].imag, target.amplitudes[0].imag, places=7)
        self.assertAlmostEqual(final[1].imag, target.amplitudes[1].imag, places=7)

    def test_layer_gate_constraints_still_supported(self) -> None:
        start = QuantumState.from_amplitudes([1.0, 0.0])
        target = QuantumState.from_amplitudes([0.0, 1.0])
        solver = GateSequenceSolver(
            num_qubits=1,
            allowed_gates=["H", "S"],
            layer_gate_allowlists={0: ["H"]},
        )
        result = solver.solve(start, target, max_layers=4)
        self.assertTrue(result.success)
        self.assertEqual([op.gate.name for op in result.sequence], ["H", "S", "S", "H"])
        self.assertAlmostEqual(result.distance, 0.0, places=7)

    def test_puzzle_with_fixed_prefix_and_global_choices(self) -> None:
        start = QuantumState.from_amplitudes([1.0, 0.0])
        target = QuantumState.from_amplitudes([
            complex(1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)),
            0.0,
        ])
        identity = GateOperation(gate=SUPPORTED_GATES["I"], targets=(0,))
        fixed_prefix = {
            0: GateOperation(gate=SUPPORTED_GATES["H"], targets=(0,)),
            1: GateOperation(gate=SUPPORTED_GATES["S"], targets=(0,)),
            2: GateOperation(gate=SUPPORTED_GATES["H"], targets=(0,)),
            3: identity,
            4: GateOperation(gate=SUPPORTED_GATES["S"], targets=(0,)),
            5: GateOperation(gate=SUPPORTED_GATES["S"], targets=(0,)),
            6: GateOperation(gate=SUPPORTED_GATES["S"], targets=(0,)),
            7: GateOperation(gate=SUPPORTED_GATES["S"], targets=(0,)),
        }
        solver = GateSequenceSolver(
            num_qubits=1,
            allowed_gates=["H", "S", "I", "Y", "Z", "X"],
            fixed_operations=fixed_prefix,
            default_layer_gate_allowlist=["S", "H", "Y", "Z", "X", "I"],
        )
        result = solver.solve(start, target, max_layers=14)
        self.assertTrue(result.success)
        self.assertEqual(len(result.sequence), 14)
        self.assertEqual(
            [op.gate.name for op in result.sequence[:8]], ["H", "S", "H", "I", "S", "S", "S", "S"]
        )
        tail = [op.gate.name for op in result.sequence[8:]]
        self.assertEqual(tail, ["S", "H", "I", "I", "I", "I"])
        self.assertAlmostEqual(result.distance, 0.0, places=7)

    def test_layer_gate_constraint_conflict_with_fixed_gate_raises(self) -> None:
        fixed = {0: GateOperation(gate=SUPPORTED_GATES["H"], targets=(0,))}
        layer_constraints = {0: ["S"]}
        with self.assertRaises(ValueError):
            GateSequenceSolver(
                num_qubits=1,
                allowed_gates=["H", "S"],
                fixed_operations=fixed,
                layer_gate_allowlists=layer_constraints,
            )

    def test_parallel_layers_three_qubit_diagonal_fixed_z_puzzle(self) -> None:
        start = QuantumState.from_amplitudes([1.0] + [0.0] * 7)
        target = QuantumState.from_amplitudes([0.0] * 7 + [1.0])
        fixed = {
            1: (GateOperation(gate=SUPPORTED_GATES["Z"], targets=(0,)),),
            2: (GateOperation(gate=SUPPORTED_GATES["Z"], targets=(1,)),),
            3: (GateOperation(gate=SUPPORTED_GATES["Z"], targets=(2,)),),
        }
        solver = GateSequenceSolver(
            num_qubits=3,
            allowed_gates=["Z", "X"],
            fixed_operations=fixed,
            parallel_layers=True,
        )
        result = solver.solve(start, target, max_layers=4)
        self.assertTrue(result.success)
        self.assertEqual(result.layers_used, 4)
        self.assertAlmostEqual(result.distance, 0.0, places=7)
        # Verify each fixed Z gate is present in its pinned layer
        self.assertIn(GateOperation(SUPPORTED_GATES["Z"], (0,)), result.layer_operations[1])
        self.assertIn(GateOperation(SUPPORTED_GATES["Z"], (1,)), result.layer_operations[2])
        self.assertIn(GateOperation(SUPPORTED_GATES["Z"], (2,)), result.layer_operations[3])

        # Verify serial mode still rejects 4 layers
        serial_solver = GateSequenceSolver(
            num_qubits=3,
            allowed_gates=["Z", "X"],
            fixed_operations=fixed,
            parallel_layers=False,
        )
        serial_result = serial_solver.solve(start, target, max_layers=4)
        self.assertFalse(serial_result.success)

    def test_layer_ctrl_turns_off_all_gates_in_layer_when_control_zero(self) -> None:
        from quantum_solver.gates import apply_layer_operations

        ops = (
            GateOperation(SUPPORTED_GATES["CTRL"], (0,)),
            GateOperation(SUPPORTED_GATES["X"], (1,)),
            GateOperation(SUPPORTED_GATES["Y"], (2,)),
        )
        # Control q0 = 0 -> state |000> stays |000>
        s0 = QuantumState.from_amplitudes([1.0] + [0.0] * 7)
        out0 = apply_layer_operations(s0.amplitudes, ops, 3)
        self.assertEqual(out0, s0.amplitudes)

        # Big-Endian (default msb): q0 is leftmost bit -> |100> (index 4) has q0=1
        s1_msb = QuantumState.from_amplitudes([0.0] * 4 + [1.0] + [0.0] * 3)
        out1_msb = apply_layer_operations(s1_msb.amplitudes, ops, 3, bit_order="msb")
        self.assertAlmostEqual(out1_msb[7].imag, 1.0, places=7)
        self.assertAlmostEqual(out1_msb[7].real, 0.0, places=7)

        # Little-Endian (lsb): q0 is rightmost bit -> |001> (index 1) has q0=1
        s1_lsb = QuantumState.from_amplitudes([0.0, 1.0] + [0.0] * 6)
        out1_lsb = apply_layer_operations(s1_lsb.amplitudes, ops, 3, bit_order="lsb")
        self.assertAlmostEqual(out1_lsb[7].imag, 1.0, places=7)
        self.assertAlmostEqual(out1_lsb[7].real, 0.0, places=7)

    def test_big_endian_vs_little_endian_psi_minus_step_evolution(self) -> None:
        amp = 1.0 / math.sqrt(2.0)
        start = QuantumState.from_amplitudes([1.0, 0.0, 0.0, 0.0])
        target = QuantumState.from_amplitudes([0.0, amp, -amp, 0.0])

        # Big-Endian (default): X on q1 moves |00> -> |01>
        x_q1 = GateOperation(SUPPORTED_GATES["X"], (1,))
        self.assertEqual(start.apply(x_q1, bit_order="msb").amplitudes[1], 1.0 + 0j)
        self.assertEqual(start.apply(x_q1, bit_order="lsb").amplitudes[2], 1.0 + 0j)

        solver_msb = GateSequenceSolver(
            num_qubits=2, allowed_gates=["H", "X", "CTRL"], bit_order="msb"
        )
        res_msb = solver_msb.solve(start, target, max_layers=3)
        self.assertTrue(res_msb.success)
        self.assertAlmostEqual(res_msb.distance, 0.0, places=7)
        self.assertAlmostEqual(res_msb.final_state.amplitudes[1].real, amp, places=7)
        self.assertAlmostEqual(res_msb.final_state.amplitudes[2].real, -amp, places=7)

    def test_five_layer_fixed_y_puzzle_finds_optimal_three_gate_solution(self) -> None:
        start = QuantumState.from_amplitudes([1.0] + [0.0] * 7)
        target = QuantumState.from_amplitudes([1.0] + [0.0] * 7)
        fixed = {
            0: (GateOperation(SUPPORTED_GATES["Y"], (2,)),),
            1: (GateOperation(SUPPORTED_GATES["Y"], (1,)),),
            2: (GateOperation(SUPPORTED_GATES["Y"], (0,)),),
            3: (GateOperation(SUPPORTED_GATES["Y"], (1,)),),
            4: (GateOperation(SUPPORTED_GATES["Y"], (2,)),),
        }
        solver = GateSequenceSolver(
            num_qubits=3,
            allowed_gates=["X", "CNOT", "Y"],
            fixed_operations=fixed,
            default_layer_gate_allowlist=["X", "CNOT"],
            parallel_layers=True,
        )
        result = solver.solve(start, target, max_layers=5)
        self.assertTrue(result.success)
        self.assertEqual(result.layers_used, 5)
        self.assertAlmostEqual(result.distance, 0.0, places=7)
        added_gates = sum(len(layer) for layer in result.layer_operations) - 5
        self.assertEqual(added_gates, 3)

    def test_new_single_qubit_operator_identities(self) -> None:
        psi = QuantumState.from_amplitudes([complex(0.6, -0.2), complex(-0.3, 0.7)])

        def assert_states_close(a: QuantumState, b: QuantumState) -> None:
            for za, zb in zip(a.amplitudes, b.amplitudes):
                self.assertAlmostEqual(za.real, zb.real, places=7)
                self.assertAlmostEqual(za.imag, zb.imag, places=7)

        # S * SDG = I, T * TDG = I, SX * SXDG = I
        for g1, g2 in (("S", "SDG"), ("T", "TDG"), ("SX", "SXDG")):
            res = psi.apply(GateOperation(SUPPORTED_GATES[g1], (0,))).apply(
                GateOperation(SUPPORTED_GATES[g2], (0,))
            )
            assert_states_close(res, psi)

        # SY * SY = Y
        sy_sq = psi.apply(GateOperation(SUPPORTED_GATES["SY"], (0,))).apply(
            GateOperation(SUPPORTED_GATES["SY"], (0,))
        )
        y_psi = psi.apply(GateOperation(SUPPORTED_GATES["Y"], (0,)))
        assert_states_close(sy_sq, y_psi)

        # R4 * R4 = T
        r4_sq = psi.apply(GateOperation(SUPPORTED_GATES["R4"], (0,))).apply(
            GateOperation(SUPPORTED_GATES["R4"], (0,))
        )
        t_psi = psi.apply(GateOperation(SUPPORTED_GATES["T"], (0,)))
        assert_states_close(r4_sq, t_psi)

    def test_nctrl_zero_controlled_layer_and_combined_controls(self) -> None:
        from quantum_solver.gates import apply_layer_operations

        ops = (
            GateOperation(SUPPORTED_GATES["NCTRL"], (0,)),
            GateOperation(SUPPORTED_GATES["X"], (1,)),
        )
        # Big-Endian: |00> (idx 0) has q0=0 -> X fires on q1 -> |01> (idx 1)
        s00 = QuantumState.from_amplitudes([1.0, 0.0, 0.0, 0.0])
        out00 = apply_layer_operations(s00.amplitudes, ops, 2, bit_order="msb")
        self.assertAlmostEqual(out00[1].real, 1.0, places=7)

        # Big-Endian: |10> (idx 2) has q0=1 -> NCTRL turns X off -> stays |10>
        s10 = QuantumState.from_amplitudes([0.0, 0.0, 1.0, 0.0])
        out10 = apply_layer_operations(s10.amplitudes, ops, 2, bit_order="msb")
        self.assertEqual(out10, s10.amplitudes)

        # Combined CTRL q0 + NCTRL q1 + X q2 on 3 qubits fires only on |10_> (indices 4 <-> 5)
        mixed_ops = (
            GateOperation(SUPPORTED_GATES["CTRL"], (0,)),
            GateOperation(SUPPORTED_GATES["NCTRL"], (1,)),
            GateOperation(SUPPORTED_GATES["X"], (2,)),
        )
        s100 = QuantumState.from_amplitudes([0.0] * 4 + [1.0] + [0.0] * 3)
        out100 = apply_layer_operations(s100.amplitudes, mixed_ops, 3, bit_order="msb")
        self.assertAlmostEqual(out100[5].real, 1.0, places=7)

        s110 = QuantumState.from_amplitudes([0.0] * 6 + [1.0, 0.0])
        out110 = apply_layer_operations(s110.amplitudes, mixed_ops, 3, bit_order="msb")
        self.assertEqual(out110, s110.amplitudes)

    def test_swap_fredkin_and_solver_synthesis(self) -> None:
        from quantum_solver.gates import apply_layer_operations

        # SWAP exchanges |01> (idx 1) -> |10> (idx 2) in 1 layer
        start = QuantumState.from_amplitudes([0.0, 1.0, 0.0, 0.0])
        target = QuantumState.from_amplitudes([0.0, 0.0, 1.0, 0.0])
        solver = GateSequenceSolver(num_qubits=2, allowed_gates=["SWAP"])
        result = solver.solve(start, target, max_layers=1)
        self.assertTrue(result.success)
        self.assertEqual(result.layers_used, 1)
        self.assertEqual(result.sequence[0].gate.name, "SWAP")
        self.assertEqual(result.sequence[0].targets, (0, 1))

        # Fredkin (CTRL q0 + SWAP q1,q2): |110> (idx 6) -> |101> (idx 5), |010> (idx 2) unchanged
        fredkin = (
            GateOperation(SUPPORTED_GATES["CTRL"], (0,)),
            GateOperation(SUPPORTED_GATES["SWAP"], (1, 2)),
        )
        s110 = QuantumState.from_amplitudes([0.0] * 6 + [1.0, 0.0])
        out110 = apply_layer_operations(s110.amplitudes, fredkin, 3, bit_order="msb")
        self.assertAlmostEqual(out110[5].real, 1.0, places=7)

        s010 = QuantumState.from_amplitudes([0.0, 0.0, 1.0] + [0.0] * 5)
        out010 = apply_layer_operations(s010.amplitudes, fredkin, 3, bit_order="msb")
        self.assertEqual(out010, s010.amplitudes)

        # Timeline rendering includes ○ for NCTRL and × for SWAP
        nctrl_swap_timeline = render_timeline(
            s010,
            [],
            intermediate_states=[QuantumState.from_amplitudes(out110)],
            final_state=QuantumState.from_amplitudes(out110),
            layer_operations=[
                (
                    GateOperation(SUPPORTED_GATES["NCTRL"], (0,)),
                    GateOperation(SUPPORTED_GATES["SWAP"], (1, 2)),
                )
            ],
        )
        self.assertIn("○", nctrl_swap_timeline)
        self.assertIn("×", nctrl_swap_timeline)
        self.assertIn("SWAP q1<->q2", nctrl_swap_timeline)


if __name__ == "__main__":
    unittest.main()
