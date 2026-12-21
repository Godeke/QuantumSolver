"""Command-line interface for the QuantumSolver project."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

from .config import build_solver, parse_config
from .persistence import result_to_payload, write_result
from .timeline import render_timeline


def _load_config(path: str) -> dict:
    if path == "-":
        return json.load(sys.stdin)
    return json.loads(Path(path).read_text())


def _format_complex(value: complex, *, precision: int = 6) -> str:
    real = round(value.real, precision)
    imag = round(value.imag, precision)
    sign = "+" if imag >= 0 else "-"
    return f"{real:.{precision}f} {sign} {abs(imag):.{precision}f}i"


def _print_result(result, num_qubits: int, max_layers: int) -> None:
    if result.success:
        print(f"Solved target state in {result.layers_used} layer(s).")
    else:
        print(f"Failed to reach target within {max_layers} layers.")
    print(f"Final distance: {result.distance:.6e}")

    if result.layer_operations:
        print("Gate sequence:")
        for idx, layer_ops in enumerate(result.layer_operations, start=1):
            print(f"  {idx}. {', '.join(op.describe() for op in layer_ops)}")
    else:
        print("Gate sequence: (empty)")

    print("Final state amplitudes:")
    basis_width = num_qubits
    for index, amplitude in enumerate(result.final_state.amplitudes):
        basis_label = format(index, f"0{basis_width}b")
        print(f"  |{basis_label}> = {_format_complex(amplitude)}")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Search for a sequence of quantum gates that maps one state to another."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to a JSON configuration file or '-' to read from stdin.",
    )
    parser.add_argument(
        "--max-layers",
        type=int,
        help="Override the maximum number of layers supplied in the config file.",
    )
    parser.add_argument(
        "--allowed-gates",
        nargs="+",
        help="Override the allowed gates list supplied in the config file.",
    )
    parser.add_argument(
        "--no-timeline",
        dest="timeline",
        action="store_false",
        help="Disable ASCII timeline output.",
    )
    parser.set_defaults(timeline=True)
    parser.add_argument(
        "--output",
        help="Persist the solver result JSON to this path. Use '-' for stdout.",
    )
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    raw_config = _load_config(args.config)

    try:
        puzzle = parse_config(
            raw_config,
            max_layers_override=args.max_layers,
            allowed_gates_override=args.allowed_gates,
        )
        solver = build_solver(puzzle)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    result = solver.solve(
        puzzle.initial_state,
        puzzle.target_state,
        max_layers=puzzle.layers,
    )
    _print_result(result, num_qubits=puzzle.num_qubits, max_layers=puzzle.layers)
    if args.timeline:
        print()
        timeline = render_timeline(
            puzzle.initial_state,
            result.sequence,
            intermediate_states=result.states,
            final_state=result.final_state,
            layer_operations=result.layer_operations,
        )
        print(timeline)
    output_path = args.output if args.output is not None else puzzle.output_path
    if output_path:
        payload = result_to_payload(result)
        if output_path == "-":
            json.dump(payload, sys.stdout, indent=2)
            sys.stdout.write("\n")
        else:
            write_result(result, output_path)
            print(f"Persisted result to {output_path}")
    return 0 if result.success else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
