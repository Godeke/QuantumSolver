"""Search-based solver to synthesise quantum gate sequences."""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .gates import (
    CONTROL_GATE_NAMES,
    SUPPORTED_GATES,
    SYMMETRIC_TWO_QUBIT_GATES,
    Gate,
    GateOperation,
    apply_layer_operations,
    normalize_bit_order,
)
from .state import QuantumState


AmplitudeKey = Tuple[int, ...]
LayerOperations = Tuple[GateOperation, ...]
LayerCandidate = Tuple[LayerOperations, int]


@dataclass
class SolverResult:
    success: bool
    sequence: List[GateOperation]
    layers_used: int
    final_state: QuantumState
    distance: float
    states: List[QuantumState]
    timed_out: bool = False
    layer_operations: List[LayerOperations] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.layer_operations and self.sequence:
            self.layer_operations = [(op,) for op in self.sequence]

    def as_gate_names(self) -> List[str]:
        return [op.describe() for op in self.sequence]

    def as_layer_descriptions(self) -> List[str]:
        return [", ".join(op.describe() for op in layer) for layer in self.layer_operations]


class GateSequenceSolver:
    """Explore sequences of quantum gates to reach a target state."""

    def __init__(
        self,
        num_qubits: int,
        *,
        allowed_gates: Optional[Iterable[str]] = None,
        tolerance: float = 1e-6,
        quantisation_decimals: int = 8,
        fixed_operations: Optional[
            Dict[int, Union[GateOperation, Sequence[GateOperation]]]
        ] = None,
        layer_gate_allowlists: Optional[Dict[int, Sequence[str]]] = None,
        default_layer_gate_allowlist: Optional[Sequence[str]] = None,
        parallel_layers: bool = True,
        bit_order: str = "msb",
    ) -> None:
        if num_qubits <= 0:
            raise ValueError("Solver must operate on at least one qubit.")
        self.num_qubits = num_qubits
        self.tolerance = tolerance
        self.quantisation_decimals = quantisation_decimals
        self._quantisation_scale = 10**quantisation_decimals
        self.parallel_layers = bool(parallel_layers)
        self.bit_order = normalize_bit_order(bit_order)

        gate_symbols = allowed_gates if allowed_gates is not None else SUPPORTED_GATES.keys()
        gates: List[Gate] = []
        for symbol in gate_symbols:
            if symbol not in SUPPORTED_GATES:
                raise ValueError(f"Gate '{symbol}' is not supported.")
            gates.append(SUPPORTED_GATES[symbol])
        self.gates = gates
        self.operations = self._build_operations()
        self._operations_by_gate: Dict[str, List[GateOperation]] = {}
        for operation in self.operations:
            self._operations_by_gate.setdefault(operation.gate.name, []).append(operation)
        self._identity_operation: Optional[GateOperation] = None
        identity_candidates = self._operations_by_gate.get("I")
        if identity_candidates:
            self._identity_operation = identity_candidates[0]

        self.fixed_operations: Dict[int, LayerOperations] = {}
        if fixed_operations is not None:
            for layer, entry in fixed_operations.items():
                if layer < 0:
                    raise ValueError("Fixed operation layers must be non-negative indices.")
                if isinstance(entry, GateOperation):
                    ops_tuple: LayerOperations = (entry,)
                else:
                    ops_tuple = tuple(entry)
                if not ops_tuple:
                    continue
                if not self.parallel_layers and len(ops_tuple) > 1:
                    raise ValueError(
                        f"Layer {layer} defines {len(ops_tuple)} fixed gates, "
                        "which requires parallel_layers=True."
                    )
                used_qubits: set[int] = set()
                for operation in ops_tuple:
                    for target in operation.targets:
                        if target < 0 or target >= self.num_qubits:
                            raise ValueError(
                                f"Fixed operation '{operation.describe()}' targets invalid qubit {target} "
                                f"for {self.num_qubits}-qubit solver."
                            )
                        if target in used_qubits:
                            raise ValueError(
                                f"Multiple fixed operations target qubit {target} at layer {layer}."
                            )
                        used_qubits.add(target)
                self.fixed_operations[layer] = tuple(
                    sorted(ops_tuple, key=lambda op: min(op.targets))
                )

        self._fixed_layers = sorted(self.fixed_operations.keys())
        gate_names = {gate.name for gate in self.gates}
        self._layer_specific_operations: Dict[int, Tuple[GateOperation, ...]] = {}
        if layer_gate_allowlists is not None:
            for layer, allowed in layer_gate_allowlists.items():
                if layer < 0:
                    raise ValueError("Layer gate constraint indices must be non-negative.")
                allowed_names = tuple(dict.fromkeys(allowed))
                if not allowed_names:
                    raise ValueError(f"Layer gate constraint at layer {layer} must list gates.")
                unknown_gates = [name for name in allowed_names if name not in gate_names]
                if unknown_gates:
                    raise ValueError(
                        f"Layer {layer} constraint references unsupported gates: {unknown_gates}."
                    )
                operations: List[GateOperation] = []
                for name in allowed_names:
                    ops = self._operations_by_gate.get(name)
                    if not ops:
                        raise ValueError(
                            f"Layer {layer} constraint references gate '{name}' "
                            f"which has no operations for {self.num_qubits} qubits."
                        )
                    operations.extend(ops)
                self._layer_specific_operations[layer] = tuple(operations)
        self._default_layer_operations: Optional[Tuple[GateOperation, ...]] = None
        if default_layer_gate_allowlist is not None:
            default_names = tuple(dict.fromkeys(default_layer_gate_allowlist))
            if not default_names:
                raise ValueError("Global gate allowlist must list at least one gate.")
            unknown_default = [name for name in default_names if name not in gate_names]
            if unknown_default:
                raise ValueError(
                    f"Global gate allowlist references unsupported gates: {unknown_default}."
                )
            default_ops: List[GateOperation] = []
            for name in default_names:
                ops = self._operations_by_gate.get(name)
                if not ops:
                    raise ValueError(
                        f"Global gate allowlist references gate '{name}' which has no operations "
                        f"for {self.num_qubits} qubits."
                    )
                default_ops.extend(ops)
            self._default_layer_operations = tuple(default_ops)
        for layer, fixed_ops in self.fixed_operations.items():
            allowed = self._layer_specific_operations.get(layer)
            if allowed is not None:
                for operation in fixed_ops:
                    if operation not in allowed:
                        raise ValueError(
                            f"Layer {layer} has a fixed gate '{operation.gate.name}' "
                            f"that is not allowed by the layer gate constraint."
                        )
        self._layer_combinations_cache: Dict[int, Tuple[LayerCandidate, ...]] = {}
        self._default_layer_combinations: Optional[Tuple[LayerCandidate, ...]] = None

    def _build_operations(self) -> List[GateOperation]:
        operations: List[GateOperation] = []
        for gate in self.gates:
            if gate.num_qubits == 1:
                for target in range(self.num_qubits):
                    operations.append(GateOperation(gate=gate, targets=(target,)))
            elif gate.num_qubits == 2:
                if self.num_qubits < 2:
                    continue
                if gate.name in SYMMETRIC_TWO_QUBIT_GATES:
                    for first in range(self.num_qubits):
                        for second in range(first + 1, self.num_qubits):
                            operations.append(GateOperation(gate=gate, targets=(first, second)))
                else:
                    for control in range(self.num_qubits):
                        for target in range(self.num_qubits):
                            if control == target:
                                continue
                            operations.append(GateOperation(gate=gate, targets=(control, target)))
            else:
                raise NotImplementedError(
                    f"Gate {gate.name} with arity {gate.num_qubits} is not supported in solver."
                )
        return operations

    def _state_key(self, amplitudes: Tuple[complex, ...]) -> AmplitudeKey:
        scale = self._quantisation_scale
        key_parts: List[int] = []
        for amplitude in amplitudes:
            key_parts.append(int(round(amplitude.real * scale)))
            key_parts.append(int(round(amplitude.imag * scale)))
        return tuple(key_parts)

    def _allowed_ops_for_depth(self, depth: int) -> Sequence[GateOperation]:
        constrained = self._layer_specific_operations.get(depth)
        if constrained is not None:
            return constrained
        if self._default_layer_operations is not None:
            return self._default_layer_operations
        return self.operations

    def _build_parallel_combinations(
        self, fixed_ops: LayerOperations, allowed_ops: Sequence[GateOperation]
    ) -> Tuple[LayerCandidate, ...]:
        used_mask = 0
        fixed_has_target_gate = False
        for op in fixed_ops:
            if op.gate.name not in CONTROL_GATE_NAMES and op.gate.name != "I":
                fixed_has_target_gate = True
            for target in op.targets:
                used_mask |= 1 << target

        op_order: Dict[GateOperation, int] = {
            op: idx for idx, op in enumerate(allowed_ops)
        }
        next_order_idx = len(allowed_ops)

        allow_ctrl = self.num_qubits >= 2 and any(
            op.gate.name in ("CTRL", "CNOT") for op in allowed_ops
        )

        identity_op: Optional[GateOperation] = None
        ops_by_min_qubit: List[List[Tuple[GateOperation, int]]] = [
            [] for _ in range(self.num_qubits)
        ]
        seen_keys: set[Tuple[str, Tuple[int, ...]]] = set()

        for op in allowed_ops:
            if op.gate.name == "I":
                if identity_op is None:
                    identity_op = op
                continue
            if op.gate.name in CONTROL_GATE_NAMES and self.num_qubits < 2:
                continue
            op_mask = 0
            for target in op.targets:
                op_mask |= 1 << target
            if op_mask & used_mask:
                continue
            op_key = (op.gate.name, op.targets)
            if op_key in seen_keys:
                continue
            seen_keys.add(op_key)
            ops_by_min_qubit[min(op.targets)].append((op, op_mask))

        # When CNOT is allowed, also allow placing layer-level CTRL dots on free qubits
        # so controls can gate fixed operations or multi-gate layers.
        if allow_ctrl:
            ctrl_gate = SUPPORTED_GATES["CTRL"]
            for qubit in range(self.num_qubits):
                bit = 1 << qubit
                if bit & used_mask:
                    continue
                ctrl_op = GateOperation(gate=ctrl_gate, targets=(qubit,))
                op_key = ("CTRL", (qubit,))
                if op_key in seen_keys:
                    continue
                seen_keys.add(op_key)
                op_order[ctrl_op] = next_order_idx
                next_order_idx += 1
                ops_by_min_qubit[qubit].append((ctrl_op, bit))

        # Backtrack over qubits 0..n-1 so each disjoint subset is produced once.
        combos: List[Tuple[int, Tuple[int, ...], LayerOperations]] = []
        chosen: List[GateOperation] = []

        def backtrack(qubit: int, mask: int, has_target: bool, has_ctrl: bool) -> None:
            if qubit >= self.num_qubits:
                if fixed_ops or chosen:
                    # Skip meaningless layers that contain CTRL dot(s) with no non-I target gate.
                    if has_ctrl and not has_target:
                        return
                    combined = tuple(
                        sorted((*fixed_ops, *chosen), key=lambda item: min(item.targets))
                    )
                    order_key = tuple(op_order[op] for op in chosen)
                    combos.append((len(chosen), order_key, combined))
                elif identity_op is not None:
                    combos.append((1, (op_order[identity_op],), (identity_op,)))
                return

            if mask & (1 << qubit):
                backtrack(qubit + 1, mask, has_target, has_ctrl)
                return

            # Branch 1: leave qubit empty (implicit identity on this wire)
            backtrack(qubit + 1, mask, has_target, has_ctrl)

            # Branch 2: place an operation whose minimum target is `qubit`
            for op, op_mask in ops_by_min_qubit[qubit]:
                if op_mask & mask:
                    continue
                is_ctrl = op.gate.name in CONTROL_GATE_NAMES
                chosen.append(op)
                backtrack(
                    qubit + 1,
                    mask | op_mask,
                    has_target or (not is_ctrl and op.gate.name != "I"),
                    has_ctrl or is_ctrl,
                )
                chosen.pop()

        fixed_has_ctrl = any(op.gate.name in CONTROL_GATE_NAMES for op in fixed_ops)
        backtrack(0, used_mask, fixed_has_target_gate, fixed_has_ctrl)
        # Prefer fewer added gates first, preserving allowed_ops order for ties.
        combos.sort(key=lambda item: (item[0], item[1]))
        return tuple((layer_ops, added) for added, _, layer_ops in combos)

    def _layer_combinations_for_depth(self, depth: int) -> Tuple[LayerCandidate, ...]:
        fixed_ops = self.fixed_operations.get(depth)
        constrained = self._layer_specific_operations.get(depth)

        if fixed_ops is None and constrained is None:
            if self._default_layer_combinations is None:
                allowed = self._allowed_ops_for_depth(depth)
                if self.parallel_layers and self.num_qubits > 1:
                    self._default_layer_combinations = self._build_parallel_combinations((), allowed)
                else:
                    self._default_layer_combinations = tuple(
                        ((op,), 1) for op in allowed if op.gate.name not in CONTROL_GATE_NAMES
                    )
            return self._default_layer_combinations

        cached = self._layer_combinations_cache.get(depth)
        if cached is not None:
            return cached

        allowed = self._allowed_ops_for_depth(depth)
        if self.parallel_layers and self.num_qubits > 1:
            result = self._build_parallel_combinations(fixed_ops or (), allowed)
        elif fixed_ops is not None:
            result = ((fixed_ops, 0),)
        else:
            result = tuple(
                ((op,), 1) for op in allowed if op.gate.name not in CONTROL_GATE_NAMES
            )

        self._layer_combinations_cache[depth] = result
        return result

    def _apply_layer(
        self, state_vector: Tuple[complex, ...], layer_ops: LayerOperations
    ) -> Tuple[complex, ...]:
        return apply_layer_operations(
            state_vector, layer_ops, self.num_qubits, bit_order=self.bit_order
        )

    def _select_identity_for_layer(self, depth: int) -> Optional[LayerOperations]:
        fixed_ops = self.fixed_operations.get(depth)
        if fixed_ops is not None:
            return fixed_ops
        constrained = self._layer_specific_operations.get(depth)
        if constrained is not None:
            for operation in constrained:
                if operation.gate.name == "I":
                    return (operation,)
            return None
        if self._default_layer_operations is not None:
            for operation in self._default_layer_operations:
                if operation.gate.name == "I":
                    return (operation,)
        if self._identity_operation is not None:
            return (self._identity_operation,)
        for operation in self.operations:
            if operation.gate.name == "I":
                return (operation,)
        return None

    def _pad_layers(
        self, layers: Sequence[LayerOperations], *, max_layers: int
    ) -> List[LayerOperations]:
        if len(layers) >= max_layers:
            return list(layers)
        padded = list(layers)
        for depth in range(len(layers), max_layers):
            identity_layer = self._select_identity_for_layer(depth)
            if identity_layer is None:
                break
            padded.append(identity_layer)
        return padded

    def _fixed_layers_satisfied(self, num_layers: int) -> bool:
        if not self._fixed_layers:
            return True
        last_applied_index = num_layers - 1
        for layer in self._fixed_layers:
            if layer > last_applied_index:
                return False
        return True

    def _evolve_layer_states(
        self, start: QuantumState, layers: Sequence[LayerOperations]
    ) -> List[QuantumState]:
        states: List[QuantumState] = []
        current_vec = start.amplitudes
        for layer_ops in layers:
            current_vec = apply_layer_operations(
                current_vec, layer_ops, self.num_qubits, bit_order=self.bit_order
            )
            states.append(QuantumState(amplitudes=current_vec, num_qubits=self.num_qubits))
        return states

    @staticmethod
    def _flatten_layers(layers: Sequence[LayerOperations]) -> List[GateOperation]:
        return [op for layer_ops in layers for op in layer_ops]

    def solve(
        self,
        start: QuantumState,
        target: QuantumState,
        *,
        max_layers: int,
        timeout_seconds: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> SolverResult:
        if start.num_qubits != self.num_qubits or target.num_qubits != self.num_qubits:
            raise ValueError("Solver and states disagree on qubit count.")

        if self._fixed_layers and max(self._fixed_layers) >= max_layers:
            raise ValueError(
                "A fixed gate is defined beyond the configured maximum number of layers."
            )
        if self._layer_specific_operations and max(self._layer_specific_operations) >= max_layers:
            raise ValueError(
                "A layer gate constraint is defined beyond the configured maximum number of layers."
            )

        if timeout_seconds is not None and timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive when provided.")

        initial_distance = start.distance(target)
        if initial_distance <= self.tolerance and not self._fixed_layers:
            return SolverResult(
                success=True,
                sequence=[],
                layers_used=0,
                final_state=start.copy(),
                distance=initial_distance,
                states=[],
                layer_operations=[],
            )

        deadline = (
            time.monotonic() + timeout_seconds if timeout_seconds is not None else None
        )
        timed_out = False
        steps_checked = 0

        # Layer-by-layer search minimizing (layers_used, total_added_gates)
        frontier: Dict[AmplitudeKey, Tuple[Tuple[complex, ...], List[LayerOperations], int]] = {
            self._state_key(start.amplitudes): (start.amplitudes, [], 0)
        }
        best_state = start.copy()
        best_layers: List[LayerOperations] = []
        best_distance = initial_distance

        for depth in range(max_layers):
            if not frontier or timed_out:
                break

            layer_candidates = self._layer_combinations_for_depth(depth)
            ordered_frontier = sorted(frontier.values(), key=lambda entry: entry[2])
            next_frontier: Dict[
                AmplitudeKey, Tuple[Tuple[complex, ...], List[LayerOperations], int]
            ] = {}
            best_solution_cost: Optional[int] = None
            best_solution_layers: Optional[List[LayerOperations]] = None

            for state_vector, applied_layers, current_cost in ordered_frontier:
                if timed_out:
                    break
                if best_solution_cost is not None and current_cost >= best_solution_cost:
                    break

                for layer_ops, layer_added_cost in layer_candidates:
                    if (steps_checked & 0xFF) == 0:
                        if cancel_event is not None and cancel_event.is_set():
                            timed_out = True
                            break
                        if deadline is not None and time.monotonic() >= deadline:
                            timed_out = True
                            break
                    steps_checked += 1

                    new_cost = current_cost + layer_added_cost
                    if best_solution_cost is not None and new_cost >= best_solution_cost:
                        break

                    new_vector = self._apply_layer(state_vector, layer_ops)
                    new_state = QuantumState.from_amplitudes(new_vector, normalise=True)
                    new_distance = new_state.distance(target)
                    new_layers = applied_layers + [layer_ops]
                    if new_distance < best_distance - self.tolerance * 0.1:
                        best_distance = new_distance
                        best_state = new_state
                        best_layers = list(new_layers)

                    if new_distance <= self.tolerance and self._fixed_layers_satisfied(depth + 1):
                        best_solution_cost = new_cost
                        best_solution_layers = new_layers
                        continue

                    if best_solution_cost is None and depth + 1 < max_layers:
                        key = self._state_key(new_state.amplitudes)
                        existing = next_frontier.get(key)
                        if existing is None or new_cost < existing[2]:
                            next_frontier[key] = (new_state.amplitudes, new_layers, new_cost)

            if best_solution_layers is not None:
                final_layers = self._pad_layers(best_solution_layers, max_layers=max_layers)
                states = self._evolve_layer_states(start, final_layers)
                final_state = states[-1] if states else start.copy()
                final_distance = final_state.distance(target)
                return SolverResult(
                    success=True,
                    sequence=self._flatten_layers(final_layers),
                    layers_used=len(best_solution_layers),
                    final_state=final_state,
                    distance=final_distance,
                    states=states,
                    layer_operations=final_layers,
                )

            frontier = next_frontier

        states = self._evolve_layer_states(start, best_layers)
        final_state = states[-1] if states else best_state

        return SolverResult(
            success=False,
            sequence=self._flatten_layers(best_layers),
            layers_used=len(best_layers),
            final_state=final_state,
            distance=best_distance,
            states=states,
            timed_out=timed_out,
            layer_operations=best_layers,
        )
