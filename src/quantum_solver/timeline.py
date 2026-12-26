"""ASCII timeline renderer for gate sequences and state evolution."""

from __future__ import annotations

from typing import List, Optional, Sequence, Union

from .gates import GateOperation
from .state import QuantumState


def _format_amplitude(amplitude: complex, *, precision: int = 6) -> str:
    return f"{amplitude.real:.{precision}f}{amplitude.imag:+.{precision}f}i"


def _format_probability(amplitude: complex, *, precision: int = 6) -> str:
    probability = abs(amplitude) ** 2
    return f"{probability:.{precision}f}"


def format_state(state: QuantumState, *, precision: int = 6) -> List[str]:
    lines: List[str] = []
    width = state.num_qubits
    for index, amplitude in enumerate(state.amplitudes):
        label = format(index, f"0{width}b")
        lines.append(
            f"|{label}> amplitude={_format_amplitude(amplitude, precision=precision)}, "
            f"prob={_format_probability(amplitude, precision=precision)}"
        )
    return lines


def _render_layer_lines(
    operations: Union[GateOperation, Sequence[GateOperation]], num_qubits: int, width: int = 7
) -> List[str]:
    ops = (operations,) if isinstance(operations, GateOperation) else tuple(operations)
    center = width // 2
    wires: List[List[str]] = [["─"] * width for _ in range(num_qubits)]

    # Draw vertical connectors first so gate symbols sit on top if needed
    has_ctrl = any(op.gate.name in ("CTRL", "NCTRL") for op in ops)
    if has_ctrl:
        all_qubits = [q for op in ops for q in op.targets]
        if len(all_qubits) >= 2:
            top, bottom = min(all_qubits), max(all_qubits)
            for idx in range(top + 1, bottom):
                if wires[idx][center] == "─":
                    wires[idx][center] = "│"

    for operation in ops:
        if operation.gate.num_qubits == 2 and operation.gate.name.upper() in ("CNOT", "SWAP"):
            first, second = operation.targets
            top, bottom = sorted((first, second))
            for idx in range(top + 1, bottom):
                if wires[idx][center] == "─":
                    wires[idx][center] = "│"

    for operation in ops:
        if operation.gate.name == "CTRL":
            wires[operation.targets[0]][center] = "●"
        elif operation.gate.name == "NCTRL":
            wires[operation.targets[0]][center] = "○"
        elif operation.gate.num_qubits == 1:
            target = operation.targets[0]
            symbol = operation.gate.name[:1] or "?"
            wires[target][center] = symbol
        elif operation.gate.name.upper() == "CNOT":
            control, target = operation.targets
            wires[control][center] = "●"
            wires[target][center] = "X"
        elif operation.gate.name.upper() == "SWAP":
            for qubit in operation.targets:
                wires[qubit][center] = "×"
        else:
            symbol = operation.gate.name[:1] or "?"
            for qubit in operation.targets:
                wires[qubit][center] = symbol

    return [f"q{idx} " + "".join(chars) for idx, chars in enumerate(wires)]


def render_timeline(
    start: QuantumState,
    operations: Sequence[GateOperation],
    *,
    intermediate_states: Sequence[QuantumState],
    final_state: QuantumState,
    precision: int = 6,
    layer_operations: Optional[Sequence[Sequence[GateOperation]]] = None,
) -> str:
    lines: List[str] = []
    lines.append("Initial state:")
    lines.extend(format_state(start, precision=precision))
    lines.append("")

    layers: List[Sequence[GateOperation]]
    if layer_operations is not None:
        layers = [tuple(ops) for ops in layer_operations]
    else:
        layers = [(op,) for op in operations]

    if not layers:
        lines.append("Timeline: (no operations)")
        lines.append("")
        lines.append("Final state:")
        lines.extend(format_state(final_state, precision=precision))
        return "\n".join(lines)

    lines.append("Timeline:")
    for layer_index, (layer_ops, state) in enumerate(zip(layers, intermediate_states), start=1):
        description = ", ".join(op.describe() for op in layer_ops)
        lines.append(f"Layer {layer_index}: {description}")
        for wire_line in _render_layer_lines(layer_ops, start.num_qubits):
            lines.append("    " + wire_line)
        lines.append("    State after layer {}:".format(layer_index))
        for state_line in format_state(state, precision=precision):
            lines.append("        " + state_line)
        lines.append("")

    lines.append("Final state:")
    lines.extend(format_state(final_state, precision=precision))
    return "\n".join(lines)
