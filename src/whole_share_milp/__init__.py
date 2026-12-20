"""Whole-share integer portfolio optimizer and halted-symbol rebalancer.

Provides exact SciPy HiGHS MILP integer allocation with automatic graceful
fallback to a zero-dependency deterministic two-phase Greedy Marginal-TE
solver, enforcing strict ``frozen_weight`` safety for halted symbols.
"""
from __future__ import annotations

from .solver import (
    AssetAllocation,
    AssetSpec,
    DEFAULT_COST_BPS,
    DEFAULT_LAM_CASH,
    DEFAULT_W_MAX,
    FrozenExceedsBudgetError,
    HAS_SCIPY_MILP,
    RebalanceResult,
    WholeShareError,
    export_csv,
    export_markdown,
    get_demo_basket,
    solve_greedy_te,
    solve_milp_highs,
    solve_naive_floor,
    solve_whole_share,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AssetSpec",
    "AssetAllocation",
    "RebalanceResult",
    "WholeShareError",
    "FrozenExceedsBudgetError",
    "HAS_SCIPY_MILP",
    "DEFAULT_COST_BPS",
    "DEFAULT_W_MAX",
    "DEFAULT_LAM_CASH",
    "solve_whole_share",
    "solve_milp_highs",
    "solve_greedy_te",
    "solve_naive_floor",
    "export_csv",
    "export_markdown",
    "get_demo_basket",
]
