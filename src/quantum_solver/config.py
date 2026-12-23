"""Shared puzzle configuration parsing, validation, and solver helpers."""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .gates import GateOperation, SUPPORTED_GATES, apply_layer_operations, normalize_bit_order
from .solver import GateSequenceSolver, LayerOperations, SolverResult
from .state import QuantumState


@dataclass(frozen=True)
class PuzzleConfig:
    """Validated puzzle configuration ready for execution."""

    num_qubits: int
    layers: int
    initial_state: QuantumState
    target_state: QuantumState
    allowed_gates: Optional[List[str]]
    fixed_gates: Dict[int, LayerOperations]
    layer_gate_constraints: Dict[int, List[str]]
    global_allowed_gates: Optional[List[str]]
    tolerance: float = 1e-6
    output_path: Optional[str] = None
    parallel_layers: bool = True
    bit_order: str = "msb"


def parse_amplitudes(raw: Any, label: str) -> QuantumState:
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"Invalid {label} state: expected a list of [real, imag] pairs.")
    try:
        return QuantumState.from_real_imag_pairs(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {label} state: {exc}") from exc


def parse_gate_list(raw: object, *, field_name: str) -> Optional[List[str]]:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"Configuration field '{field_name}' must be a list.")
    cleaned: List[str] = []
    seen: set[str] = set()
    for gate_name in raw:
        if not isinstance(gate_name, str):
            raise ValueError(f"Entries in '{field_name}' must be gate symbols.")
        if gate_name not in seen:
            cleaned.append(gate_name)
            seen.add(gate_name)
    if not cleaned:
        raise ValueError(f"Configuration field '{field_name}' must list at least one gate.")
    return cleaned


def parse_operation(raw: object, *, num_qubits: int, context: str) -> GateOperation:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{context} must be an object with 'gate' and 'targets'.")

    gate_name = raw.get("gate")
    if not isinstance(gate_name, str):
        raise ValueError(f"{context} must specify a gate name.")
    if gate_name not in SUPPORTED_GATES:
        raise ValueError(f"{context} uses unsupported gate '{gate_name}'.")

    targets_raw = raw.get("targets")
    if not isinstance(targets_raw, (list, tuple)):
        raise ValueError(f"{context} must define 'targets' as a list.")
    try:
        targets = tuple(int(target) for target in targets_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context} targets must be integers.") from exc

    for target in targets:
        if target < 0 or target >= num_qubits:
            raise ValueError(
                f"{context} gate '{gate_name}' targets qubit {target}, "
                f"but the solver is configured for {num_qubits} qubits."
            )

    return GateOperation(gate=SUPPORTED_GATES[gate_name], targets=targets)


def parse_fixed_gates(raw: object, *, num_qubits: int) -> Dict[int, LayerOperations]:
    if raw is None:
        return {}
    if not isinstance(raw, list):
        raise ValueError("Configuration field 'fixed_gates' must be a list.")

    grouped: Dict[int, List[GateOperation]] = {}
    used_qubits_by_layer: Dict[int, set[int]] = {}
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            raise ValueError(
                "Each item in 'fixed_gates' must be an object with 'step', 'gate', and 'targets'."
            )

        step_value = item.get("step", item.get("layer"))
        if step_value is None:
            raise ValueError("Fixed gate entry is missing 'step' (1-based index).")
        try:
            step = int(step_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Fixed gate step at index {index} must be an integer.") from exc
        if step <= 0:
            raise ValueError(f"Fixed gate step must be positive; received {step}.")
        layer_index = step - 1

        operation = parse_operation(item, num_qubits=num_qubits, context=f"Fixed gate at step {step}")
        used = used_qubits_by_layer.setdefault(layer_index, set())
        for target in operation.targets:
            if target in used:
                raise ValueError(
                    f"Multiple fixed gates target qubit {target} at step {step}."
                )
            used.add(target)
        grouped.setdefault(layer_index, []).append(operation)

    return {
        layer_idx: tuple(sorted(ops, key=lambda op: min(op.targets)))
        for layer_idx, ops in grouped.items()
    }


def parse_layer_gate_constraints(raw: object) -> Dict[int, List[str]]:
    if raw is None:
        return {}
    if not isinstance(raw, list):
        raise ValueError("Configuration field 'layer_gate_constraints' must be a list.")

    constraints: Dict[int, List[str]] = {}
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            raise ValueError(
                "Entries in 'layer_gate_constraints' must contain 'step' and 'allowed_gates'."
            )
        step_value = item.get("step", item.get("layer"))
        if step_value is None:
            raise ValueError("Layer gate constraint entry is missing 'step' (1-based index).")
        try:
            step = int(step_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Layer gate constraint at index {index} must have integer 'step'."
            ) from exc
        if step <= 0:
            raise ValueError(f"Layer gate constraint step must be positive; received {step}.")
        layer_index = step - 1

        allowed_raw = item.get("allowed_gates") or item.get("allowed")
        allowed = parse_gate_list(allowed_raw, field_name="layer_gate_constraints.allowed_gates")
        if allowed is None:
            raise ValueError(f"Layer gate constraint at step {step} must list 'allowed_gates'.")
        if layer_index in constraints:
            raise ValueError(f"Multiple gate constraints defined for step {step}.")
        constraints[layer_index] = allowed

    return constraints


def parse_config(
    raw: Mapping[str, Any],
    *,
    max_layers_override: Optional[int] = None,
    allowed_gates_override: Optional[Sequence[str]] = None,
) -> PuzzleConfig:
    if not isinstance(raw, Mapping):
        raise ValueError("Configuration must be a JSON object.")

    try:
        num_qubits = int(raw["num_qubits"])
        if num_qubits <= 0:
            raise ValueError
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Configuration must define a positive integer 'num_qubits'.") from exc

    initial_state_raw = raw.get("initial_state")
    target_state_raw = raw.get("target_state")
    if initial_state_raw is None or target_state_raw is None:
        raise ValueError("Configuration must include 'initial_state' and 'target_state'.")

    initial_state = parse_amplitudes(initial_state_raw, "initial")
    target_state = parse_amplitudes(target_state_raw, "target")

    if initial_state.num_qubits != num_qubits or target_state.num_qubits != num_qubits:
        raise ValueError(
            f"State vectors represent {initial_state.num_qubits} and {target_state.num_qubits} qubits, "
            f"but solver is configured for {num_qubits}."
        )

    layers_raw = max_layers_override if max_layers_override is not None else raw.get("layers", 0)
    try:
        max_layers = int(layers_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("Maximum number of layers must be a positive integer.") from exc
    if max_layers <= 0:
        raise ValueError("Maximum number of layers must be a positive integer.")

    allowed_gates: Optional[List[str]] = None
    if allowed_gates_override is not None:
        allowed_gates = parse_gate_list(list(allowed_gates_override), field_name="allowed_gates")
    elif "allowed_gates" in raw and raw["allowed_gates"] is not None:
        allowed_gates = parse_gate_list(raw["allowed_gates"], field_name="allowed_gates")

    fixed_gates = parse_fixed_gates(raw.get("fixed_gates"), num_qubits=num_qubits)
    layer_gate_constraints = parse_layer_gate_constraints(raw.get("layer_gate_constraints"))
    global_layer_gates = parse_gate_list(
        raw.get("global_allowed_gates"), field_name="global_allowed_gates"
    )

    if allowed_gates is None and global_layer_gates is not None:
        allowed_gates = list(global_layer_gates)
    elif allowed_gates is not None and global_layer_gates is not None:
        missing = [gate for gate in global_layer_gates if gate not in allowed_gates]
        if missing:
            raise ValueError(
                f"'global_allowed_gates' contains gates {missing} not present in 'allowed_gates'."
            )

    # Ensure any gate used in fixed_gates or layer_gate_constraints is also in allowed_gates
    # when allowed_gates was auto-derived from global_allowed_gates.
    if (
        allowed_gates_override is None
        and "allowed_gates" not in raw
        and allowed_gates is not None
    ):
        extra_gates: List[str] = []
        for ops in fixed_gates.values():
            for op in ops:
                if op.gate.name not in allowed_gates and op.gate.name not in extra_gates:
                    extra_gates.append(op.gate.name)
        for gate_list in layer_gate_constraints.values():
            for gate_name in gate_list:
                if gate_name not in allowed_gates and gate_name not in extra_gates:
                    extra_gates.append(gate_name)
        if extra_gates:
            allowed_gates = list(allowed_gates) + extra_gates

    try:
        tolerance = float(raw.get("tolerance", 1e-6))
    except (TypeError, ValueError) as exc:
        raise ValueError("Configuration field 'tolerance' must be a number.") from exc
    if tolerance < 0:
        raise ValueError("Configuration field 'tolerance' must be non-negative.")

    parallel_raw = raw.get("parallel_layers", True)
    if not isinstance(parallel_raw, bool):
        raise ValueError("Configuration field 'parallel_layers' must be a boolean.")

    bit_order = normalize_bit_order(raw.get("bit_order", "msb"))

    output_path_raw = raw.get("output_path")
    output_path = str(output_path_raw) if output_path_raw is not None else None

    return PuzzleConfig(
        num_qubits=num_qubits,
        layers=max_layers,
        initial_state=initial_state,
        target_state=target_state,
        allowed_gates=allowed_gates,
        fixed_gates=fixed_gates,
        layer_gate_constraints=layer_gate_constraints,
        global_allowed_gates=global_layer_gates,
        tolerance=tolerance,
        output_path=output_path,
        parallel_layers=parallel_raw,
        bit_order=bit_order,
    )


def build_solver(config: PuzzleConfig) -> GateSequenceSolver:
    return GateSequenceSolver(
        num_qubits=config.num_qubits,
        allowed_gates=config.allowed_gates,
        tolerance=config.tolerance,
        fixed_operations=config.fixed_gates,
        layer_gate_allowlists=config.layer_gate_constraints,
        default_layer_gate_allowlist=config.global_allowed_gates,
        parallel_layers=config.parallel_layers,
        bit_order=config.bit_order,
    )


def solve_config(
    config: PuzzleConfig,
    *,
    timeout_seconds: Optional[float] = None,
    cancel_event: Optional[threading.Event] = None,
) -> SolverResult:
    solver = build_solver(config)
    return solver.solve(
        config.initial_state,
        config.target_state,
        max_layers=config.layers,
        timeout_seconds=timeout_seconds,
        cancel_event=cancel_event,
    )


def simulate_operations(
    num_qubits: int,
    initial_state: QuantumState,
    raw_operations: Sequence[Mapping[str, Any]],
    *,
    bit_order: str = "msb",
) -> List[Tuple[GateOperation, QuantumState]]:
    order = normalize_bit_order(bit_order)
    if initial_state.num_qubits != num_qubits:
        raise ValueError(
            f"State vector represents {initial_state.num_qubits} qubits, expected {num_qubits}."
        )
    steps: List[Tuple[GateOperation, QuantumState]] = []
    current = initial_state.copy()
    for index, raw_op in enumerate(raw_operations, start=1):
        op = parse_operation(raw_op, num_qubits=num_qubits, context=f"Operation {index}")
        current = current.apply(op, bit_order=order)
        steps.append((op, current))
    return steps


def simulate_layers(
    num_qubits: int,
    initial_state: QuantumState,
    raw_layers: Sequence[Sequence[Mapping[str, Any]]],
    *,
    bit_order: str = "msb",
) -> List[Tuple[LayerOperations, QuantumState]]:
    order = normalize_bit_order(bit_order)
    if initial_state.num_qubits != num_qubits:
        raise ValueError(
            f"State vector represents {initial_state.num_qubits} qubits, expected {num_qubits}."
        )
    steps: List[Tuple[LayerOperations, QuantumState]] = []
    current_vec = initial_state.amplitudes
    for layer_index, raw_layer in enumerate(raw_layers, start=1):
        parsed_ops: List[GateOperation] = []
        used_qubits: set[int] = set()
        for raw_op in raw_layer:
            op = parse_operation(raw_op, num_qubits=num_qubits, context=f"Layer {layer_index}")
            for target in op.targets:
                if target in used_qubits:
                    raise ValueError(
                        f"Multiple operations target qubit {target} at layer {layer_index}."
                    )
                used_qubits.add(target)
            parsed_ops.append(op)
        layer_ops = tuple(parsed_ops)
        current_vec = apply_layer_operations(current_vec, layer_ops, num_qubits, bit_order=order)
        steps.append((layer_ops, QuantumState(amplitudes=current_vec, num_qubits=num_qubits)))
    return steps
