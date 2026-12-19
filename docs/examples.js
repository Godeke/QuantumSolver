/* Built-in baseline example puzzles bundled for zero-server / GitHub Pages usage. */
(function (root) {
  "use strict";

  root.QUANTUM_SOLVER_EXAMPLES = [
    {
      name: "bell_state.json",
      config: {
        num_qubits: 2,
        layers: 2,
        initial_state: [
          [1.0, 0.0],
          [0.0, 0.0],
          [0.0, 0.0],
          [0.0, 0.0],
        ],
        target_state: [
          [0.7071067811865475, 0.0],
          [0.0, 0.0],
          [0.0, 0.0],
          [0.7071067811865475, 0.0],
        ],
        allowed_gates: ["H", "CNOT"],
        tolerance: 1e-6,
      },
    },
    {
      name: "fixed_gate_compensation.json",
      config: {
        num_qubits: 1,
        layers: 2,
        initial_state: [
          [1.0, 0.0],
          [0.0, 0.0],
        ],
        target_state: [
          [1.0, 0.0],
          [0.0, 0.0],
        ],
        allowed_gates: ["X"],
        fixed_gates: [
          {
            step: 2,
            gate: "X",
            targets: [0],
          },
        ],
        tolerance: 1e-6,
      },
    },
    {
      name: "layer_constraints_with_global.json",
      config: {
        num_qubits: 1,
        layers: 14,
        initial_state: [
          [1.0, 0.0],
          [0.0, 0.0],
        ],
        target_state: [
          [0.7071067811865475, 0.7071067811865475],
          [0.0, 0.0],
        ],
        fixed_gates: [
          { step: 1, gate: "H", targets: [0] },
          { step: 2, gate: "S", targets: [0] },
          { step: 3, gate: "H", targets: [0] },
          { step: 4, gate: "I", targets: [0] },
          { step: 5, gate: "S", targets: [0] },
          { step: 6, gate: "S", targets: [0] },
          { step: 7, gate: "S", targets: [0] },
          { step: 8, gate: "S", targets: [0] },
        ],
        global_allowed_gates: ["S", "H", "Y", "Z", "X", "I"],
        tolerance: 1e-6,
      },
    },
    {
      name: "fixed_prefix_minus_state.json",
      config: {
        num_qubits: 1,
        layers: 20,
        initial_state: [
          [1.0, 0.0],
          [0.0, 0.0],
        ],
        target_state: [
          [-1.4142135623730951, -1.4142135623730951],
          [0.0, 0.0],
        ],
        fixed_gates: [
          { step: 1, gate: "H", targets: [0] },
          { step: 2, gate: "S", targets: [0] },
          { step: 3, gate: "H", targets: [0] },
          { step: 4, gate: "I", targets: [0] },
          { step: 5, gate: "Z", targets: [0] },
          { step: 6, gate: "Z", targets: [0] },
          { step: 7, gate: "I", targets: [0] },
          { step: 8, gate: "S", targets: [0] },
          { step: 9, gate: "S", targets: [0] },
          { step: 10, gate: "S", targets: [0] },
          { step: 11, gate: "S", targets: [0] },
          { step: 12, gate: "I", targets: [0] },
        ],
        global_allowed_gates: ["H", "Y", "S", "Z", "X", "I"],
        tolerance: 1e-6,
      },
    },
  ];
})(typeof globalThis !== "undefined" ? globalThis : this);
