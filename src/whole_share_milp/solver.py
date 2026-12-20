"""Core whole-share integer portfolio optimization and halted-symbol rebalancing engine.

Mathematical formulation:
  1. Halted / Frozen Symbols (``frozen_weight`` iron rule):
     - Halted holdings keep their exact integer ``current_shares`` (``delta_shares = 0``).
     - Frozen notional is ``F = sum_{i in H} current_shares_i * price_i``.
     - If ``F > B``, raises ``FrozenExceedsBudgetError`` (fail-closed; never sells halted shares).
     - Residual budget ``B_rem = B - F`` is allocated across active (non-halted) symbols
       with renormalized active target weights ``w_i_tilde = w_i / sum_{j in A} w_j``.
  2. Exact MILP via ``scipy.optimize.milp`` (HiGHS):
     - Minimizes the unit-simplex L1 weight deviation including the zero-target cash sleeve:
         min  sum_{i in A} |n_i * p_i / B_rem - w_i_tilde|
              + lam_cash * (1 - sum_{i in A} n_i * p_i / B_rem)
         s.t. sum_{i in A} n_i * p_i <= B_rem
              0 <= n_i <= floor(w_max * B / p_i),   n_i integer
     - Default ``lam_cash = 1 - 1e-4`` (configurable) acts as a lexicographic tie-breaker on
       the exact unit-simplex L1 norm (``lam_cash = 1``), avoiding degenerate overweight ties
       while eliminating small-account cash drag.
  3. Zero-Dependency Two-Phase Greedy Marginal-TE (L2) Solver:
     - Pure Python standard library fallback (and standalone solver when SciPy is absent).
     - Phase 1 minimizes pure stock L2 tracking error ``sum_i (w_act_i - w_tgt_i)^2``.
     - Phase 2 minimizes full ``(N+1)``-simplex L2 error including uninvested cash ``w_cash^2``.
"""
from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

try:
    import numpy as _np
    from scipy.optimize import (
        Bounds as _Bounds,
        LinearConstraint as _LinearConstraint,
        milp as _scipy_milp,
    )

    HAS_SCIPY_MILP = True
except Exception:  # pragma: no cover - verified explicitly in zero-dep CI matrix & mocks
    _np = None  # type: ignore[assignment]
    _Bounds = None  # type: ignore[assignment]
    _LinearConstraint = None  # type: ignore[assignment]
    _scipy_milp = None  # type: ignore[assignment]
    HAS_SCIPY_MILP = False

DEFAULT_COST_BPS: float = 10.0
DEFAULT_W_MAX: float = 1.0
DEFAULT_LAM_CASH: float = 1.0 - 1e-4
DEFAULT_TIME_LIMIT: float = 5.0
SYMBOL_RE = re.compile(r"^[A-Za-z0-9^][A-Za-z0-9._^/-]{0,23}$")


class WholeShareError(ValueError):
    """Base validation or domain error for whole-share portfolio optimization."""


class FrozenExceedsBudgetError(WholeShareError):
    """Raised when halted/frozen holdings exceed total portfolio budget."""

    def __init__(
        self,
        frozen_notional: float,
        budget: float,
        frozen_symbols: Sequence[str] = (),
    ) -> None:
        self.frozen_notional = float(frozen_notional)
        self.budget = float(budget)
        self.frozen_symbols = tuple(frozen_symbols)
        syms = ", ".join(self.frozen_symbols) if self.frozen_symbols else "halted assets"
        super().__init__(
            f"Frozen notional (${self.frozen_notional:,.2f} across {syms}) exceeds "
            f"total budget (${self.budget:,.2f}); halted positions cannot be sold."
        )


def _check_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or value is None:
        raise WholeShareError(f"{name} must be a finite number, got {value!r}.")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise WholeShareError(f"{name} must be a finite number, got {value!r}.") from exc
    if not math.isfinite(out):
        raise WholeShareError(f"{name} must be finite, got {value!r}.")
    return out


def _check_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or value is None:
        raise WholeShareError(f"{name} must be a non-negative integer, got {value!r}.")
    if isinstance(value, int):
        if value < 0:
            raise WholeShareError(f"{name} must be >= 0, got {value}.")
        return value
    if isinstance(value, float) and math.isfinite(value) and abs(value - round(value)) < 1e-9:
        iv = int(round(value))
        if iv < 0:
            raise WholeShareError(f"{name} must be >= 0, got {value}.")
        return iv
    raise WholeShareError(f"{name} must be a non-negative integer, got {value!r}.")


def _clean_symbol(raw: Any) -> str:
    if not isinstance(raw, str):
        raise WholeShareError(f"symbol must be a non-empty string, got {raw!r}.")
    sym = raw.strip().upper()
    if not sym or not SYMBOL_RE.match(sym):
        raise WholeShareError(f"invalid symbol: {raw!r}.")
    return sym


@dataclass(frozen=True)
class AssetSpec:
    """Single-asset input specification for whole-share portfolio rebalancing."""

    symbol: str
    price: float
    target_weight: float
    current_shares: int = 0
    halted: bool = False

    def __post_init__(self) -> None:
        sym = _clean_symbol(self.symbol)
        px = _check_finite_float(self.price, f"{sym}.price")
        if px <= 0.0:
            raise WholeShareError(f"{sym}.price must be > 0, got {px}.")
        tw = _check_finite_float(self.target_weight, f"{sym}.target_weight")
        if tw < 0.0:
            raise WholeShareError(f"{sym}.target_weight must be >= 0, got {tw}.")
        cur = _check_nonneg_int(self.current_shares, f"{sym}.current_shares")
        object.__setattr__(self, "symbol", sym)
        object.__setattr__(self, "price", px)
        object.__setattr__(self, "target_weight", tw)
        object.__setattr__(self, "current_shares", cur)
        object.__setattr__(self, "halted", bool(self.halted))


@dataclass(frozen=True)
class AssetAllocation:
    """Per-symbol whole-share allocation and trade order delta."""

    symbol: str
    action: str
    halted: bool
    price: float
    current_shares: int
    target_shares: int
    delta_shares: int
    naive_shares: int
    target_weight: float
    actual_weight: float
    naive_weight: float
    weight_diff_bps: float
    target_notional_usd: float
    trade_notional_usd: float
    estimated_cost_usd: float

    def to_dict(self) -> dict[str, Any]:
        """Convert allocation row to a JSON-serializable dictionary."""
        return {
            "symbol": self.symbol,
            "action": self.action,
            "halted": self.halted,
            "price_usd": round(self.price, 4),
            "current_shares": self.current_shares,
            "target_shares": self.target_shares,
            "delta_shares": self.delta_shares,
            "naive_shares": self.naive_shares,
            "target_weight": round(self.target_weight, 6),
            "target_weight_pct": round(self.target_weight * 100.0, 4),
            "actual_weight": round(self.actual_weight, 6),
            "actual_weight_pct": round(self.actual_weight * 100.0, 4),
            "naive_weight_pct": round(self.naive_weight * 100.0, 4),
            "weight_diff_bps": round(self.weight_diff_bps, 2),
            "target_notional_usd": round(self.target_notional_usd, 2),
            "trade_notional_usd": round(self.trade_notional_usd, 2),
            "estimated_cost_usd": round(self.estimated_cost_usd, 2),
        }


@dataclass(frozen=True)
class RebalanceResult:
    """Full portfolio whole-share rebalance result with Naive Floor comparison."""

    solver_used: str
    has_scipy_milp: bool
    budget: float
    w_max: float
    cost_bps: float
    lam_cash: float
    allocations: tuple[AssetAllocation, ...]
    invested_usd: float
    cash_left_usd: float
    cash_drag_pct: float
    naive_invested_usd: float
    naive_cash_left_usd: float
    naive_cash_drag_pct: float
    cash_drag_saved_usd: float
    cash_drag_saved_pct: float
    l1_weight_error_bps: float
    naive_l1_weight_error_bps: float
    l2_weight_error_bps: float
    naive_l2_weight_error_bps: float
    active_positions: int
    naive_active_positions: int
    total_symbols: int
    frozen_count: int
    frozen_symbols: tuple[str, ...]
    frozen_notional_usd: float
    frozen_weight_pct: float
    residual_budget_usd: float
    buy_notional_usd: float
    sell_notional_usd: float
    gross_traded_notional_usd: float
    one_way_turnover_pct: float
    estimated_cost_usd: float
    estimated_cost_bps: float

    @property
    def shares(self) -> dict[str, int]:
        """Mapping from symbol to solved integer target shares."""
        return {a.symbol: a.target_shares for a in self.allocations}

    @property
    def deltas(self) -> dict[str, int]:
        """Mapping from symbol to integer trade share delta."""
        return {a.symbol: a.delta_shares for a in self.allocations}

    def get(self, symbol: str) -> AssetAllocation:
        """Retrieve a single symbol's allocation record."""
        key = _clean_symbol(symbol)
        for alloc in self.allocations:
            if alloc.symbol == key:
                return alloc
        raise KeyError(f"Symbol {key!r} not found in RebalanceResult.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary metrics and order rows into a JSON-ready dictionary."""
        return {
            "summary": {
                "solver_used": self.solver_used,
                "has_scipy_milp": self.has_scipy_milp,
                "budget_usd": round(self.budget, 2),
                "w_max": round(self.w_max, 6),
                "cost_bps": round(self.cost_bps, 2),
                "lam_cash": round(self.lam_cash, 6),
                "invested_usd": round(self.invested_usd, 2),
                "cash_left_usd": round(self.cash_left_usd, 2),
                "cash_drag_pct": round(self.cash_drag_pct, 4),
                "naive_invested_usd": round(self.naive_invested_usd, 2),
                "naive_cash_left_usd": round(self.naive_cash_left_usd, 2),
                "naive_cash_drag_pct": round(self.naive_cash_drag_pct, 4),
                "cash_drag_saved_usd": round(self.cash_drag_saved_usd, 2),
                "cash_drag_saved_pct": round(self.cash_drag_saved_pct, 4),
                "l1_weight_error_bps": round(self.l1_weight_error_bps, 2),
                "naive_l1_weight_error_bps": round(self.naive_l1_weight_error_bps, 2),
                "l2_weight_error_bps": round(self.l2_weight_error_bps, 2),
                "naive_l2_weight_error_bps": round(self.naive_l2_weight_error_bps, 2),
                "active_positions": self.active_positions,
                "naive_active_positions": self.naive_active_positions,
                "total_symbols": self.total_symbols,
                "frozen_count": self.frozen_count,
                "frozen_symbols": list(self.frozen_symbols),
                "frozen_notional_usd": round(self.frozen_notional_usd, 2),
                "frozen_weight_pct": round(self.frozen_weight_pct, 4),
                "residual_budget_usd": round(self.residual_budget_usd, 2),
                "buy_notional_usd": round(self.buy_notional_usd, 2),
                "sell_notional_usd": round(self.sell_notional_usd, 2),
                "gross_traded_notional_usd": round(self.gross_traded_notional_usd, 2),
                "one_way_turnover_pct": round(self.one_way_turnover_pct, 4),
                "estimated_cost_usd": round(self.estimated_cost_usd, 2),
                "estimated_cost_bps": round(self.estimated_cost_bps, 2),
            },
            "allocations": [a.to_dict() for a in self.allocations],
        }


def _validate_vector_inputs(
    prices: Sequence[float],
    target_weights: Sequence[float],
    budget: float,
    w_max: float,
    max_shares: Sequence[int] | None,
) -> tuple[list[float], list[float], float, list[int]]:
    p_list = [_check_finite_float(p, f"prices[{i}]") for i, p in enumerate(prices)]
    w_list = [_check_finite_float(w, f"target_weights[{i}]") for i, w in enumerate(target_weights)]
    if len(p_list) != len(w_list):
        raise WholeShareError(
            f"prices length ({len(p_list)}) must match target_weights length ({len(w_list)})."
        )
    b = _check_finite_float(budget, "budget")
    if b < 0.0:
        raise WholeShareError(f"budget must be >= 0, got {b}.")
    wm = _check_finite_float(w_max, "w_max")
    if wm <= 0.0 or wm > 1.0 + 1e-12:
        raise WholeShareError(f"w_max must be in (0, 1.0], got {wm}.")
    wm = min(1.0, wm)

    for i, p in enumerate(p_list):
        if p <= 0.0:
            raise WholeShareError(f"prices[{i}] must be > 0, got {p}.")
    for i, w in enumerate(w_list):
        if w < 0.0:
            raise WholeShareError(f"target_weights[{i}] must be >= 0, got {w}.")

    w_sum = sum(w_list)
    if w_sum > 0.0:
        w_norm = [w / w_sum for w in w_list]
    else:
        w_norm = [0.0 for _ in w_list]

    if max_shares is not None:
        if len(max_shares) != len(p_list):
            raise WholeShareError(
                f"max_shares length ({len(max_shares)}) must match prices length ({len(p_list)})."
            )
        mx = [
            _check_nonneg_int(m, f"max_shares[{i}]") if w > 0.0 else 0
            for i, (m, w) in enumerate(zip(max_shares, w_norm))
        ]
    else:
        mx = [
            max(0, int(math.floor(wm * b / p + 1e-12))) if (b > 0.0 and w > 0.0) else 0
            for p, w in zip(p_list, w_norm)
        ]

    return p_list, w_norm, b, mx


def solve_naive_floor(
    prices: Sequence[float],
    target_weights: Sequence[float],
    budget: float,
    w_max: float = DEFAULT_W_MAX,
    *,
    max_shares: Sequence[int] | None = None,
) -> list[int]:
    """Naive floor truncation: ``n_i = min(max_n_i, floor(budget * w_i / p_i))``."""
    p_list, w_norm, b, mx = _validate_vector_inputs(
        prices, target_weights, budget, w_max, max_shares
    )
    if b <= 0.0 or not p_list:
        return [0] * len(p_list)

    shares: list[int] = []
    for p, w, cap in zip(p_list, w_norm, mx):
        if w <= 0.0 or cap <= 0:
            shares.append(0)
        else:
            raw = int(math.floor(b * w / p + 1e-12))
            shares.append(max(0, min(raw, cap)))

    # Guard against tiny floating-point edge overrun if sum(w_norm) ~ 1 + eps
    while sum(sh * p for sh, p in zip(shares, p_list)) > b + 1e-9:
        nz = [i for i, sh in enumerate(shares) if sh > 0]
        if not nz:
            break
        drop_i = max(nz, key=lambda i: (shares[i] * p_list[i] / b) - w_norm[i])
        shares[drop_i] -= 1
    return shares


def solve_greedy_te(
    prices: Sequence[float],
    target_weights: Sequence[float],
    budget: float,
    w_max: float = DEFAULT_W_MAX,
    *,
    max_shares: Sequence[int] | None = None,
) -> list[int]:
    """Deterministic zero-dependency Two-Phase Greedy Marginal-TE (L2) integer solver.

    Starts from Naive Floor (respecting ``w_max`` / ``max_shares``):
      - Phase 1: Iteratively adds 1 share maximizing strict reduction in stock-only L2
        weight tracking error ``sum_i (w_actual_i - w_target_i)^2``.
      - Phase 2: Iteratively adds 1 share maximizing strict reduction in full
        ``(N+1)``-simplex L2 weight error ``sum_i (w_actual_i - w_target_i)^2 + w_cash^2``.
    """
    p_list, w_norm, b, mx = _validate_vector_inputs(
        prices, target_weights, budget, w_max, max_shares
    )
    n = len(p_list)
    if b <= 0.0 or n == 0 or all(cap <= 0 or w <= 0.0 for cap, w in zip(mx, w_norm)):
        return [0] * n

    shares = solve_naive_floor(p_list, w_norm, b, w_max, max_shares=mx)
    invested = sum(sh * p for sh, p in zip(shares, p_list))
    rem = max(0.0, b - invested)
    cur_w = [(sh * p) / b for sh, p in zip(shares, p_list)]

    # Phase 1: strict reduction in pure stock L2 tracking error
    while True:
        best_i = -1
        best_delta = 0.0
        for i in range(n):
            if w_norm[i] <= 0.0 or shares[i] >= mx[i]:
                continue
            if p_list[i] <= rem + 1e-9:
                dw = p_list[i] / b
                delta = (cur_w[i] + dw - w_norm[i]) ** 2 - (cur_w[i] - w_norm[i]) ** 2
                if delta < best_delta - 1e-15:
                    best_delta = delta
                    best_i = i
        if best_i < 0:
            break
        shares[best_i] += 1
        invested = sum(sh * p for sh, p in zip(shares, p_list))
        rem = max(0.0, b - invested)
        cur_w[best_i] = (shares[best_i] * p_list[best_i]) / b

    # Phase 2: strict reduction in full (N+1)-simplex L2 error including uninvested cash
    cash_w = rem / b
    while True:
        best_i = -1
        best_delta = 0.0
        for i in range(n):
            if w_norm[i] <= 0.0 or shares[i] >= mx[i]:
                continue
            if p_list[i] <= rem + 1e-9:
                dw = p_list[i] / b
                d_stock = (cur_w[i] + dw - w_norm[i]) ** 2 - (cur_w[i] - w_norm[i]) ** 2
                d_cash = (cash_w - dw) ** 2 - (cash_w ** 2)
                delta = d_stock + d_cash
                if delta < best_delta - 1e-15:
                    best_delta = delta
                    best_i = i
        if best_i < 0:
            break
        shares[best_i] += 1
        invested = sum(sh * p for sh, p in zip(shares, p_list))
        rem = max(0.0, b - invested)
        cur_w[best_i] = (shares[best_i] * p_list[best_i]) / b
        cash_w = rem / b

    # Hard budget invariant guard against floating-point edge drift
    while sum(sh * p for sh, p in zip(shares, p_list)) > b + 1e-9:
        nz = [i for i, sh in enumerate(shares) if sh > 0]
        if not nz:
            break
        drop_i = max(nz, key=lambda i: (shares[i] * p_list[i] / b) - w_norm[i])
        shares[drop_i] -= 1

    return shares


def _solve_milp_with_status(
    prices: Sequence[float],
    target_weights: Sequence[float],
    budget: float,
    w_max: float = DEFAULT_W_MAX,
    *,
    lam_cash: float = DEFAULT_LAM_CASH,
    max_shares: Sequence[int] | None = None,
    time_limit: float = DEFAULT_TIME_LIMIT,
    fallback: bool = True,
) -> tuple[list[int], str]:
    p_list, w_norm, b, mx = _validate_vector_inputs(
        prices, target_weights, budget, w_max, max_shares
    )
    lam = _check_finite_float(lam_cash, "lam_cash")
    if lam < 0.0:
        raise WholeShareError(f"lam_cash must be >= 0, got {lam}.")
    tl = _check_finite_float(time_limit, "time_limit")
    if tl <= 0.0:
        raise WholeShareError(f"time_limit must be > 0, got {tl}.")

    n = len(p_list)
    scipy_ready = bool(HAS_SCIPY_MILP and _np is not None and _scipy_milp is not None)

    if b <= 0.0 or n == 0 or all(cap <= 0 or w <= 0.0 for cap, w in zip(mx, w_norm)):
        if not scipy_ready and not fallback:
            raise ImportError(
                "SciPy and NumPy are required for exact MILP solving. "
                "Install with: pip install 'whole-share-milp[milp]'"
            )
        return ([0] * n, "scipy_highs_milp" if scipy_ready else "greedy_te_min_fallback")

    if not scipy_ready:
        if not fallback:
            raise ImportError(
                "SciPy and NumPy are required for exact MILP solving. "
                "Install with: pip install 'whole-share-milp[milp]'"
            )
        return (
            solve_greedy_te(p_list, w_norm, b, w_max, max_shares=mx),
            "greedy_te_min_fallback",
        )

    p_arr = _np.array(p_list, dtype=_np.float64)
    w_arr = _np.array(w_norm, dtype=_np.float64)
    mx_arr = _np.array(mx, dtype=_np.int64)

    # Decision vector x = [n_0..n_{N-1}, d_0..d_{N-1}]
    # Minimize: sum_i d_i + lam_cash * (1 - sum_i n_i * p_i / B)
    #   <=> min sum_i (-lam_cash * p_i / B) * n_i + sum_i d_i
    # Subject to:
    #    (p_i / B) * n_i - d_i <=  w_i
    #   -(p_i / B) * n_i - d_i <= -w_i
    #    sum_i p_i * n_i       <=  B
    c = _np.concatenate([-lam * p_arr / b, _np.ones(n, dtype=_np.float64)])
    integrality = _np.concatenate([_np.ones(n, dtype=_np.int8), _np.zeros(n, dtype=_np.int8)])
    lb = _np.zeros(2 * n, dtype=_np.float64)
    ub = _np.concatenate([mx_arr.astype(_np.float64), _np.full(n, _np.inf, dtype=_np.float64)])

    a_mat = _np.zeros((2 * n + 1, 2 * n), dtype=_np.float64)
    u_vec = _np.zeros(2 * n + 1, dtype=_np.float64)
    for i in range(n):
        a_mat[i, i] = p_arr[i] / b
        a_mat[i, n + i] = -1.0
        u_vec[i] = w_arr[i]

        a_mat[n + i, i] = -p_arr[i] / b
        a_mat[n + i, n + i] = -1.0
        u_vec[n + i] = -w_arr[i]

    a_mat[2 * n, :n] = p_arr
    u_vec[2 * n] = b

    try:
        res = _scipy_milp(
            c=c,
            integrality=integrality,
            bounds=_Bounds(lb, ub),
            constraints=_LinearConstraint(a_mat, -_np.inf, u_vec),
            options={"time_limit": tl},
        )
    except Exception:
        if not fallback:
            raise
        return (
            solve_greedy_te(p_list, w_norm, b, w_max, max_shares=mx),
            "greedy_te_min_fallback",
        )

    if not res.success or res.x is None:
        if not fallback:
            raise WholeShareError(f"SciPy HiGHS MILP failed to converge: {res.message}")
        return (
            solve_greedy_te(p_list, w_norm, b, w_max, max_shares=mx),
            "greedy_te_min_fallback",
        )

    shares_arr = _np.round(res.x[:n]).astype(_np.int64)
    shares_arr = _np.clip(shares_arr, 0, mx_arr)

    # Guard against tiny floating-point budget violation
    while float(_np.dot(shares_arr, p_arr)) > b + 1e-9:
        nz = _np.where(shares_arr > 0)[0]
        if len(nz) == 0:
            break
        over = (shares_arr[nz] * p_arr[nz] / b) - w_arr[nz]
        drop_i = nz[int(_np.argmax(over))]
        shares_arr[drop_i] -= 1

    return ([int(x) for x in shares_arr], "scipy_highs_milp")


def solve_milp_highs(
    prices: Sequence[float],
    target_weights: Sequence[float],
    budget: float,
    w_max: float = DEFAULT_W_MAX,
    *,
    lam_cash: float = DEFAULT_LAM_CASH,
    max_shares: Sequence[int] | None = None,
    time_limit: float = DEFAULT_TIME_LIMIT,
    fallback: bool = True,
) -> list[int]:
    """Solve exact whole-share MILP via SciPy HiGHS (with optional Greedy fallback).

    Parameters
    ----------
    prices:
        Positive per-share reference prices.
    target_weights:
        Non-negative target portfolio weights (automatically normalized if sum > 0).
    budget:
        Total available cash/portfolio notional (``>= 0``).
    w_max:
        Configurable single-name weight cap in ``(0, 1.0]``.
    lam_cash:
        Cash-drag penalty weight on the ``(N+1)``-simplex L1 objective. Default
        ``1 - 1e-4`` preserves unit-simplex L1 optimality while breaking zero-cost
        overweight ties.
    max_shares:
        Optional explicit per-asset integer share upper bounds.
    time_limit:
        HiGHS solver wall-clock time limit in seconds.
    fallback:
        If ``True`` (default), gracefully falls back to ``solve_greedy_te`` when SciPy
        is unavailable or fails to converge. If ``False``, raises ``ImportError`` or
        ``WholeShareError``.
    """
    shares, _ = _solve_milp_with_status(
        prices,
        target_weights,
        budget,
        w_max,
        lam_cash=lam_cash,
        max_shares=max_shares,
        time_limit=time_limit,
        fallback=fallback,
    )
    return shares


def _coerce_assets(
    assets: Sequence[AssetSpec | Mapping[str, Any]],
    halted_symbols: Sequence[str] | None = None,
) -> list[AssetSpec]:
    extra_halted = {_clean_symbol(s) for s in (halted_symbols or ())}
    out: list[AssetSpec] = []
    seen: set[str] = set()
    for idx, item in enumerate(assets):
        if isinstance(item, AssetSpec):
            spec = AssetSpec(
                symbol=item.symbol,
                price=item.price,
                target_weight=item.target_weight,
                current_shares=item.current_shares,
                halted=item.halted or (item.symbol in extra_halted),
            )
        elif isinstance(item, Mapping):
            raw_sym = item.get("symbol") if "symbol" in item else item.get("ticker")
            raw_tw = item.get("target_weight")
            if raw_tw is None and "target_weight_pct" in item:
                raw_tw = _check_finite_float(
                    item["target_weight_pct"], f"assets[{idx}].target_weight_pct"
                ) / 100.0
            spec = AssetSpec(
                symbol=raw_sym,  # type: ignore[arg-type]
                price=item.get("price"),  # type: ignore[arg-type]
                target_weight=0.0 if raw_tw is None else raw_tw,
                current_shares=item.get("current_shares", 0),
                halted=bool(item.get("halted", False))
                or bool(item.get("frozen", False)),
            )
            if spec.symbol in extra_halted and not spec.halted:
                spec = AssetSpec(
                    symbol=spec.symbol,
                    price=spec.price,
                    target_weight=spec.target_weight,
                    current_shares=spec.current_shares,
                    halted=True,
                )
        else:
            raise WholeShareError(
                f"assets[{idx}] must be an AssetSpec or mapping, got {type(item).__name__}."
            )

        if spec.symbol in seen:
            raise WholeShareError(f"Duplicate symbol in asset list: {spec.symbol}.")
        seen.add(spec.symbol)
        out.append(spec)
    return out


def solve_whole_share(
    assets: Sequence[AssetSpec | Mapping[str, Any]],
    budget: float,
    *,
    w_max: float = DEFAULT_W_MAX,
    cost_bps: float = DEFAULT_COST_BPS,
    method: str = "auto",
    lam_cash: float = DEFAULT_LAM_CASH,
    halted_symbols: Sequence[str] | None = None,
    time_limit: float = DEFAULT_TIME_LIMIT,
) -> RebalanceResult:
    """Solve whole-share integer allocation with ``frozen_weight`` halt safety.

    Parameters
    ----------
    assets:
        Sequence of ``AssetSpec`` instances (or equivalent dicts).
    budget:
        Total portfolio budget in USD (``>= 0``).
    w_max:
        Configurable single-name weight cap relative to total portfolio budget ``B``.
    cost_bps:
        Per-side (per-trade-leg) execution cost in basis points applied to
        ``abs(trade_notional)``.
    method:
        One of ``"auto"`` (SciPy HiGHS MILP with graceful Greedy fallback),
        ``"milp"`` (strict SciPy HiGHS MILP), ``"greedy"`` (zero-dep Greedy TE-Min),
        or ``"naive"`` (Naive Floor baseline).
    lam_cash:
        Cash-drag penalty coefficient in the MILP objective (default ``1 - 1e-4``).
    halted_symbols:
        Optional extra iterable of ticker symbols to mark as halted/frozen.
    time_limit:
        HiGHS solver time limit in seconds.
    """
    b = _check_finite_float(budget, "budget")
    if b < 0.0:
        raise WholeShareError(f"budget must be >= 0, got {b}.")
    wm = _check_finite_float(w_max, "w_max")
    if wm <= 0.0 or wm > 1.0 + 1e-12:
        raise WholeShareError(f"w_max must be in (0, 1.0], got {wm}.")
    wm = min(1.0, wm)
    cbps = _check_finite_float(cost_bps, "cost_bps")
    if cbps < 0.0:
        raise WholeShareError(f"cost_bps must be >= 0, got {cbps}.")
    lam = _check_finite_float(lam_cash, "lam_cash")
    if lam < 0.0:
        raise WholeShareError(f"lam_cash must be >= 0, got {lam}.")
    mode = str(method).strip().lower()
    if mode not in {"auto", "milp", "greedy", "naive"}:
        raise WholeShareError(
            f"method must be one of 'auto', 'milp', 'greedy', 'naive'; got {method!r}."
        )

    specs = _coerce_assets(assets, halted_symbols=halted_symbols)

    # 1. Partition halted (frozen_weight iron rule) vs active tradable assets
    frozen_specs = [s for s in specs if s.halted]
    active_specs = [s for s in specs if not s.halted]

    frozen_notional = sum(s.current_shares * s.price for s in frozen_specs)
    frozen_syms = tuple(s.symbol for s in frozen_specs)
    if frozen_notional > b + 1e-6:
        raise FrozenExceedsBudgetError(frozen_notional, b, frozen_syms)

    residual_budget = max(0.0, b - frozen_notional)

    # 2. Renormalize active target weights strictly over residual budget B_rem = B - F
    active_prices = [s.price for s in active_specs]
    active_raw_sum = sum(s.target_weight for s in active_specs)
    if active_raw_sum > 0.0 and residual_budget > 0.0:
        active_w_renorm = [s.target_weight / active_raw_sum for s in active_specs]
    else:
        active_w_renorm = [0.0 for _ in active_specs]

    # Single-name cap applies relative to TOTAL portfolio budget B
    active_max_shares = [
        max(0, int(math.floor(wm * b / p + 1e-12))) if (b > 0.0 and w > 0.0) else 0
        for p, w in zip(active_prices, active_w_renorm)
    ]

    naive_active = solve_naive_floor(
        active_prices, active_w_renorm, residual_budget, wm, max_shares=active_max_shares
    )

    if mode == "naive":
        solved_active = list(naive_active)
        solver_used = "naive_floor"
    elif mode == "greedy":
        solved_active = solve_greedy_te(
            active_prices, active_w_renorm, residual_budget, wm, max_shares=active_max_shares
        )
        solver_used = "greedy_te_min"
    elif mode == "milp":
        solved_active, solver_used = _solve_milp_with_status(
            active_prices,
            active_w_renorm,
            residual_budget,
            wm,
            lam_cash=lam,
            max_shares=active_max_shares,
            time_limit=time_limit,
            fallback=False,
        )
    else:  # "auto"
        solved_active, solver_used = _solve_milp_with_status(
            active_prices,
            active_w_renorm,
            residual_budget,
            wm,
            lam_cash=lam,
            max_shares=active_max_shares,
            time_limit=time_limit,
            fallback=True,
        )

    active_lookup: dict[str, tuple[int, int, float]] = {
        s.symbol: (tgt_sh, nv_sh, w_rn)
        for s, tgt_sh, nv_sh, w_rn in zip(
            active_specs, solved_active, naive_active, active_w_renorm
        )
    }

    # 3. Assemble per-symbol allocations and portfolio-level comparison metrics
    rows: list[AssetAllocation] = []
    invested_usd = 0.0
    naive_invested_usd = 0.0
    buy_notional_usd = 0.0
    sell_notional_usd = 0.0
    l1_err = 0.0
    naive_l1_err = 0.0
    l2_sq = 0.0
    naive_l2_sq = 0.0
    active_pos = 0
    naive_pos = 0

    for spec in specs:
        px = spec.price
        cur_sh = spec.current_shares
        if spec.halted:
            tgt_sh = cur_sh
            nv_sh = cur_sh
            eff_tgt_w = (cur_sh * px / b) if b > 0.0 else 0.0
            action = "FROZEN"
        else:
            tgt_sh, nv_sh, w_rn = active_lookup[spec.symbol]
            eff_tgt_w = (w_rn * (residual_budget / b)) if b > 0.0 else 0.0
            delta_tmp = tgt_sh - cur_sh
            if delta_tmp > 0:
                action = "BUY"
            elif delta_tmp < 0:
                action = "SELL"
            else:
                action = "HOLD"

        delta_sh = tgt_sh - cur_sh
        tgt_notional = tgt_sh * px
        nv_notional = nv_sh * px
        trade_notional = delta_sh * px
        abs_trade = abs(trade_notional)
        est_cost = abs_trade * (cbps / 10000.0)

        actual_w = (tgt_notional / b) if b > 0.0 else 0.0
        nv_w = (nv_notional / b) if b > 0.0 else 0.0

        invested_usd += tgt_notional
        naive_invested_usd += nv_notional
        if trade_notional > 0.0:
            buy_notional_usd += trade_notional
        elif trade_notional < 0.0:
            sell_notional_usd += -trade_notional

        dw = actual_w - eff_tgt_w
        nv_dw = nv_w - eff_tgt_w
        l1_err += abs(dw)
        naive_l1_err += abs(nv_dw)
        l2_sq += dw * dw
        naive_l2_sq += nv_dw * nv_dw

        if tgt_sh > 0:
            active_pos += 1
        if nv_sh > 0:
            naive_pos += 1

        rows.append(
            AssetAllocation(
                symbol=spec.symbol,
                action=action,
                halted=spec.halted,
                price=px,
                current_shares=cur_sh,
                target_shares=tgt_sh,
                delta_shares=delta_sh,
                naive_shares=nv_sh,
                target_weight=eff_tgt_w,
                actual_weight=actual_w,
                naive_weight=nv_w,
                weight_diff_bps=dw * 10000.0,
                target_notional_usd=tgt_notional,
                trade_notional_usd=trade_notional,
                estimated_cost_usd=est_cost,
            )
        )

    cash_left = max(0.0, b - invested_usd)
    naive_cash_left = max(0.0, b - naive_invested_usd)
    cash_drag_pct = (cash_left / b * 100.0) if b > 0.0 else 0.0
    naive_cash_drag_pct = (naive_cash_left / b * 100.0) if b > 0.0 else 0.0
    cash_drag_saved_usd = naive_cash_left - cash_left
    cash_drag_saved_pct = naive_cash_drag_pct - cash_drag_pct

    gross_traded = buy_notional_usd + sell_notional_usd
    est_cost_total = gross_traded * (cbps / 10000.0)
    est_cost_bps = (est_cost_total / b * 10000.0) if b > 0.0 else 0.0
    one_way_turnover_pct = (0.5 * gross_traded / b * 100.0) if b > 0.0 else 0.0
    frozen_weight_pct = (frozen_notional / b * 100.0) if b > 0.0 else 0.0

    return RebalanceResult(
        solver_used=solver_used,
        has_scipy_milp=HAS_SCIPY_MILP,
        budget=b,
        w_max=wm,
        cost_bps=cbps,
        lam_cash=lam,
        allocations=tuple(rows),
        invested_usd=invested_usd,
        cash_left_usd=cash_left,
        cash_drag_pct=cash_drag_pct,
        naive_invested_usd=naive_invested_usd,
        naive_cash_left_usd=naive_cash_left,
        naive_cash_drag_pct=naive_cash_drag_pct,
        cash_drag_saved_usd=cash_drag_saved_usd,
        cash_drag_saved_pct=cash_drag_saved_pct,
        l1_weight_error_bps=l1_err * 10000.0,
        naive_l1_weight_error_bps=naive_l1_err * 10000.0,
        l2_weight_error_bps=math.sqrt(l2_sq) * 10000.0,
        naive_l2_weight_error_bps=math.sqrt(naive_l2_sq) * 10000.0,
        active_positions=active_pos,
        naive_active_positions=naive_pos,
        total_symbols=len(rows),
        frozen_count=len(frozen_specs),
        frozen_symbols=frozen_syms,
        frozen_notional_usd=frozen_notional,
        frozen_weight_pct=frozen_weight_pct,
        residual_budget_usd=residual_budget,
        buy_notional_usd=buy_notional_usd,
        sell_notional_usd=sell_notional_usd,
        gross_traded_notional_usd=gross_traded,
        one_way_turnover_pct=one_way_turnover_pct,
        estimated_cost_usd=est_cost_total,
        estimated_cost_bps=est_cost_bps,
    )


def export_csv(result: RebalanceResult) -> str:
    """Export a ``RebalanceResult`` as an RFC 4180 compliant CSV order sheet."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\r\n")
    writer.writerow(
        [
            "symbol",
            "action",
            "halted",
            "current_shares",
            "target_shares",
            "delta_shares",
            "naive_shares",
            "price_usd",
            "target_notional_usd",
            "trade_notional_usd",
            "target_weight_pct",
            "actual_weight_pct",
            "weight_diff_bps",
            "estimated_cost_usd",
        ]
    )
    for row in result.allocations:
        writer.writerow(
            [
                row.symbol,
                row.action,
                "true" if row.halted else "false",
                row.current_shares,
                row.target_shares,
                row.delta_shares,
                row.naive_shares,
                f"{row.price:.4f}",
                f"{row.target_notional_usd:.2f}",
                f"{row.trade_notional_usd:.2f}",
                f"{row.target_weight * 100.0:.4f}",
                f"{row.actual_weight * 100.0:.4f}",
                f"{row.weight_diff_bps:.2f}",
                f"{row.estimated_cost_usd:.2f}",
            ]
        )
    return buf.getvalue()


def export_markdown(
    result: RebalanceResult,
    *,
    title: str = "Whole-Share MILP Rebalance Order Sheet",
) -> str:
    """Export a ``RebalanceResult`` as a clean GitHub-Flavored Markdown report."""
    lines = [
        f"# {title}",
        "",
        "## Summary (Optimized vs Naive Floor)",
        "",
        f"- **Solver**: `{result.solver_used}` | **Budget**: `${result.budget:,.2f}` | "
        f"**Single-Name Cap (`w_max`)**: `{result.w_max * 100.0:.1f}%` | "
        f"**Per-Side Cost**: `{result.cost_bps:.1f} bps`",
        f"- **Halted (`frozen_weight`)**: `{result.frozen_count}` symbol(s) "
        f"(`${result.frozen_notional_usd:,.2f}` / `{result.frozen_weight_pct:.2f}%`, "
        f"residual budget `${result.residual_budget_usd:,.2f}`)",
        f"- **Cash Drag**: `${result.cash_left_usd:,.2f}` (`{result.cash_drag_pct:.2f}%`) "
        f"vs Naive `${result.naive_cash_left_usd:,.2f}` (`{result.naive_cash_drag_pct:.2f}%`) "
        f"-> **Saved `${result.cash_drag_saved_usd:,.2f}`** (`{result.cash_drag_saved_pct:+.2f}%`)",
        f"- **L1 Weight Error**: `{result.l1_weight_error_bps:.1f} bps` vs Naive "
        f"`{result.naive_l1_weight_error_bps:.1f} bps` | **Active Positions**: "
        f"`{result.active_positions}/{result.total_symbols}` "
        f"(Naive `{result.naive_active_positions}/{result.total_symbols}`)",
        f"- **Turnover & Est. Cost**: Buy `${result.buy_notional_usd:,.2f}` / "
        f"Sell `${result.sell_notional_usd:,.2f}` | One-way turnover "
        f"`{result.one_way_turnover_pct:.2f}%` | Est. cost "
        f"**`${result.estimated_cost_usd:,.2f}`** (`{result.estimated_cost_bps:.2f} bps`)",
        "",
        "## Whole-Share Order Sheet",
        "",
        "| Symbol | Action | Halted | Cur Sh | Tgt Sh | Delta | Naive Sh | "
        "Price ($) | Tgt Notional ($) | Trade ($) | Tgt W% | Act W% | Est Cost ($) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result.allocations:
        delta_str = f"+{row.delta_shares}" if row.delta_shares > 0 else str(row.delta_shares)
        lines.append(
            f"| {row.symbol} | {row.action} | {'YES' if row.halted else 'no'} | "
            f"{row.current_shares} | {row.target_shares} | {delta_str} | {row.naive_shares} | "
            f"{row.price:.2f} | {row.target_notional_usd:,.2f} | {row.trade_notional_usd:+,.2f} | "
            f"{row.target_weight * 100.0:.2f}% | {row.actual_weight * 100.0:.2f}% | "
            f"{row.estimated_cost_usd:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


# Built-in synthetic 30-stock quality basket with realistic high-price dispersion
# ($55 to $1,850 illustrative reference prices; strictly synthetic demo data).
_DEMO_QUALITY30_PRICES: tuple[tuple[str, float], ...] = (
    ("AMZN", 1850.00),
    ("GOOGL", 1320.00),
    ("BLK", 495.00),
    ("LMT", 390.00),
    ("ADBE", 330.00),
    ("NFLX", 325.00),
    ("MA", 298.00),
    ("COST", 294.00),
    ("UNH", 292.00),
    ("AAPL", 285.00),
    ("AVGO", 270.00),
    ("NEE", 240.00),
    ("NVDA", 235.00),
    ("AMT", 228.00),
    ("BRK.B", 226.00),
    ("HD", 218.00),
    ("MCD", 198.00),
    ("V", 188.00),
    ("UNP", 181.00),
    ("HON", 177.00),
    ("CRM", 163.00),
    ("MSFT", 158.00),
    ("JNJ", 146.00),
    ("DIS", 145.00),
    ("JPM", 139.00),
    ("PEP", 137.00),
    ("LLY", 131.00),
    ("PG", 125.00),
    ("WMT", 118.00),
    ("KO", 55.00),
)


def get_demo_basket() -> list[AssetSpec]:
    """Return the built-in synthetic 30-stock equal-weight quality basket."""
    w = 1.0 / len(_DEMO_QUALITY30_PRICES)
    return [
        AssetSpec(symbol=sym, price=px, target_weight=w)
        for sym, px in _DEMO_QUALITY30_PRICES
    ]
