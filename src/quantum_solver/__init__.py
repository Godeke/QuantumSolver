"""QuantumSolver package exposing state evolution utilities and solver entry points."""

from .config import PuzzleConfig, build_solver, parse_config, simulate_operations, solve_config
from .gates import SUPPORTED_GATES, Gate, GateOperation
from .persistence import result_to_payload, write_result
from .state import QuantumState
from .solver import GateSequenceSolver, SolverResult
from .timeline import render_timeline

__all__ = [
    "PuzzleConfig",
    "QuantumState",
    "Gate",
    "GateOperation",
    "SUPPORTED_GATES",
    "GateSequenceSolver",
    "SolverResult",
    "build_solver",
    "parse_config",
    "simulate_operations",
    "solve_config",
    "result_to_payload",
    "write_result",
    "render_timeline",
]
