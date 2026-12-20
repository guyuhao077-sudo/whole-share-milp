"""Command-line interface for ``whole-share-milp``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from . import __version__
from .solver import (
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
    solve_whole_share,
)


def _parse_halted_args(raw_halted: Sequence[str] | None) -> list[str]:
    out: list[str] = []
    for entry in raw_halted or ():
        for part in entry.split(","):
            sym = part.strip()
            if sym:
                out.append(sym)
    return out


def _load_basket_json(path_str: str) -> tuple[list[AssetSpec], dict[str, Any]]:
    """Load assets from JSON file (or '-' for stdin).

    Supports:
      1. List of asset objects: ``[{"symbol": "AAPL", "price": 285.0, "target_weight": 0.1}, ...]``
      2. Object with ``"items"`` or ``"assets"`` list (plus optional defaults)
      3. Object with ``"target_weights"`` and ``"prices"`` maps (plus optional
         ``"current_shares"`` and ``"halted_symbols"``)
    """
    if path_str == "-":
        raw_text = sys.stdin.read()
    else:
        p = Path(path_str)
        if not p.exists():
            raise WholeShareError(f"Input file not found: {path_str}")
        raw_text = p.read_text(encoding="utf-8")

    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise WholeShareError(f"Invalid JSON input: {exc}") from exc

    meta: dict[str, Any] = {}
    if isinstance(payload, list):
        if not payload:
            raise WholeShareError("Input basket list must not be empty.")
        raw_items = payload
    elif isinstance(payload, dict):
        meta = payload
        if "items" in payload or "assets" in payload:
            raw_items = payload.get("items") if "items" in payload else payload.get("assets")
            if not isinstance(raw_items, list) or not raw_items:
                raise WholeShareError("'items'/'assets' must be a non-empty list.")
        elif "target_weights" in payload and "prices" in payload:
            tw = payload["target_weights"]
            px = payload["prices"]
            cs = payload.get("current_shares") or {}
            halted = set(
                str(s).strip().upper()
                for s in (payload.get("halted_symbols") or payload.get("frozen_symbols") or ())
            )
            if not isinstance(tw, dict) or not isinstance(px, dict) or not isinstance(cs, dict):
                raise WholeShareError(
                    "'target_weights', 'prices', and 'current_shares' must be JSON objects."
                )
            px_u = {str(k).strip().upper(): v for k, v in px.items()}
            tw_u = {str(k).strip().upper(): v for k, v in tw.items()}
            cs_u = {str(k).strip().upper(): v for k, v in cs.items()}
            keys: list[str] = []
            seen: set[str] = set()
            for k in list(tw_u.keys()) + list(cs_u.keys()) + sorted(halted):
                if k not in seen:
                    seen.add(k)
                    keys.append(k)
            raw_items = []
            for sym in keys:
                if sym not in px_u:
                    raise WholeShareError(f"Missing price for symbol {sym!r}.")
                raw_items.append(
                    {
                        "symbol": sym,
                        "price": px_u[sym],
                        "target_weight": tw_u.get(sym, 0.0),
                        "current_shares": cs_u.get(sym, 0),
                        "halted": sym in halted,
                    }
                )
        else:
            raise WholeShareError(
                "JSON object must contain 'items'/'assets' list or "
                "'target_weights' + 'prices' mappings."
            )
    else:
        raise WholeShareError("JSON input must be a list or object.")

    extra_halted = set(
        str(s).strip().upper()
        for s in (meta.get("halted_symbols") or meta.get("frozen_symbols") or ())
    )
    specs: list[AssetSpec] = []
    for idx, it in enumerate(raw_items):
        if not isinstance(it, dict):
            raise WholeShareError(f"Asset entry [{idx}] must be a JSON object.")
        sym_raw = it.get("symbol") if "symbol" in it else it.get("ticker")
        tw_val = it.get("target_weight")
        if tw_val is None and "target_weight_pct" in it:
            tw_val = float(it["target_weight_pct"]) / 100.0
        halted_flag = bool(it.get("halted", False)) or bool(it.get("frozen", False))
        spec = AssetSpec(
            symbol=sym_raw,  # type: ignore[arg-type]
            price=it.get("price"),  # type: ignore[arg-type]
            target_weight=0.0 if tw_val is None else tw_val,
            current_shares=it.get("current_shares", 0),
            halted=halted_flag,
        )
        if spec.symbol in extra_halted and not spec.halted:
            spec = AssetSpec(
                symbol=spec.symbol,
                price=spec.price,
                target_weight=spec.target_weight,
                current_shares=spec.current_shares,
                halted=True,
            )
        specs.append(spec)
    return specs, meta


def _format_terminal_summary(result: RebalanceResult, *, max_rows: int = 15) -> str:
    lines = [
        "whole-share-milp — Whole-Share Integer Portfolio Optimizer",
        "-" * 68,
        f"Solver         : {result.solver_used} (SciPy HiGHS available: {result.has_scipy_milp})",
        f"Budget         : ${result.budget:,.2f}  |  w_max: {result.w_max * 100.0:.1f}%  |  cost: {result.cost_bps:.1f} bps",
        f"Halted Frozen  : {result.frozen_count} symbol(s) (${result.frozen_notional_usd:,.2f}, residual ${result.residual_budget_usd:,.2f})",
        "-" * 68,
        f"Cash Drag      : {result.cash_drag_pct:6.3f}% (${result.cash_left_usd:9,.2f})  "
        f"vs Naive {result.naive_cash_drag_pct:6.3f}% (${result.naive_cash_left_usd:9,.2f})",
        f"Cash Saved     : ${result.cash_drag_saved_usd:,.2f} ({result.cash_drag_saved_pct:+.3f}%)",
        f"L1 Weight Err  : {result.l1_weight_error_bps:7.1f} bps  vs Naive {result.naive_l1_weight_error_bps:7.1f} bps",
        f"Active Names   : {result.active_positions}/{result.total_symbols}  vs Naive {result.naive_active_positions}/{result.total_symbols}",
        f"Turnover/Cost  : {result.one_way_turnover_pct:.2f}% one-way  |  Est. cost ${result.estimated_cost_usd:,.2f} ({result.estimated_cost_bps:.2f} bps)",
        "-" * 68,
        f"{'Symbol':<8} {'Act':<6} {'Cur':>5} {'Tgt':>5} {'Delta':>6} {'Naive':>5} {'Price':>9} {'Tgt $':>10} {'Act W%':>7}",
    ]
    shown = result.allocations[:max_rows]
    for r in shown:
        d_str = f"+{r.delta_shares}" if r.delta_shares > 0 else str(r.delta_shares)
        lines.append(
            f"{r.symbol:<8} {r.action:<6} {r.current_shares:>5} {r.target_shares:>5} "
            f"{d_str:>6} {r.naive_shares:>5} {r.price:>9.2f} {r.target_notional_usd:>10,.2f} "
            f"{r.actual_weight * 100.0:>6.2f}%"
        )
    if len(result.allocations) > max_rows:
        lines.append(f"... ({len(result.allocations) - max_rows} more rows; use --csv, --md, or --json for full output)")
    return "\n".join(lines)


def _run_solve(args: argparse.Namespace) -> int:
    specs, meta = _load_basket_json(args.input)
    budget = args.budget
    if budget is None:
        raw_b = meta.get("budget") if "budget" in meta else meta.get("budget_usd")
        if raw_b is None:
            raise WholeShareError("Missing --budget (and no 'budget' field in input JSON).")
        budget = float(raw_b)

    w_max = args.w_max if args.w_max is not None else float(meta.get("w_max", DEFAULT_W_MAX))
    cost_bps = (
        args.cost_bps if args.cost_bps is not None else float(meta.get("cost_bps", DEFAULT_COST_BPS))
    )
    halted_extra = _parse_halted_args(args.halted)

    result = solve_whole_share(
        specs,
        budget,
        w_max=w_max,
        cost_bps=cost_bps,
        method=args.method,
        lam_cash=args.lam_cash,
        halted_symbols=halted_extra,
    )

    if args.csv:
        Path(args.csv).write_text(export_csv(result), encoding="utf-8")
    if args.md:
        Path(args.md).write_text(export_markdown(result), encoding="utf-8")

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(_format_terminal_summary(result, max_rows=30))
        if args.csv:
            print(f"\nWrote CSV order sheet -> {args.csv}")
        if args.md:
            print(f"Wrote Markdown report -> {args.md}")
    return 0


def _run_demo(args: argparse.Namespace) -> int:
    basket = get_demo_basket()
    halted_extra = _parse_halted_args(args.halted)

    result_opt = solve_whole_share(
        basket,
        args.budget,
        w_max=args.w_max,
        cost_bps=args.cost_bps,
        method=args.method,
        lam_cash=args.lam_cash,
        halted_symbols=halted_extra,
    )
    result_greedy = solve_whole_share(
        basket,
        args.budget,
        w_max=args.w_max,
        cost_bps=args.cost_bps,
        method="greedy",
        halted_symbols=halted_extra,
    )

    if args.json:
        payload = {
            "demo": "synthetic_quality30",
            "budget_usd": args.budget,
            "w_max": args.w_max,
            "result": result_opt.to_dict(),
            "greedy_reference": result_greedy.to_dict()["summary"],
        }
        print(json.dumps(payload, indent=2))
        return 0

    lines = [
        f"Synthetic 30-Stock Quality Basket Demo (Budget = ${args.budget:,.2f}, w_max = {args.w_max * 100.0:.1f}%)",
        "=" * 74,
        f"{'Method':<26} {'Cash Drag':>11} {'Idle Cash':>12} {'L1 Error':>12} {'Active':>8}",
        "-" * 74,
        f"{'Naive Floor (baseline)':<26} {result_opt.naive_cash_drag_pct:>10.3f}% "
        f"${result_opt.naive_cash_left_usd:>10,.2f} {result_opt.naive_l1_weight_error_bps:>9.1f} bps "
        f"{result_opt.naive_active_positions:>4}/{result_opt.total_symbols}",
        f"{'Greedy TE-Min (zero-dep)':<26} {result_greedy.cash_drag_pct:>10.3f}% "
        f"${result_greedy.cash_left_usd:>10,.2f} {result_greedy.l1_weight_error_bps:>9.1f} bps "
        f"{result_greedy.active_positions:>4}/{result_greedy.total_symbols}",
    ]
    if result_opt.solver_used == "scipy_highs_milp":
        lines.append(
            f"{'SciPy HiGHS MILP (exact)':<26} {result_opt.cash_drag_pct:>10.3f}% "
            f"${result_opt.cash_left_usd:>10,.2f} {result_opt.l1_weight_error_bps:>9.1f} bps "
            f"{result_opt.active_positions:>4}/{result_opt.total_symbols}"
        )
    elif not HAS_SCIPY_MILP:
        lines.append(
            "(Tip: install optional exact MILP solver via `pip install 'whole-share-milp[milp]'`)"
        )
    lines.extend(
        [
            "=" * 74,
            f"Cash Drag Compression : {result_opt.naive_cash_drag_pct:.2f}% -> "
            f"{result_opt.cash_drag_pct:.3f}% (saved ${result_opt.cash_drag_saved_usd:,.2f})",
            f"L1 Error Reduction    : {result_opt.naive_l1_weight_error_bps:.1f} bps -> "
            f"{result_opt.l1_weight_error_bps:.1f} bps",
            "",
            _format_terminal_summary(result_opt, max_rows=10),
        ]
    )
    print("\n".join(lines))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="whole-share-milp",
        description=(
            "Whole-share integer portfolio optimizer (SciPy HiGHS MILP + zero-dep "
            "Greedy TE-min) with halted-symbol frozen_weight safety."
        ),
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_solve = sub.add_parser(
        "solve", help="Solve whole-share rebalance from a JSON basket file."
    )
    p_solve.add_argument(
        "--input", "-i", required=True, help="Path to basket JSON file (or '-' for stdin)."
    )
    p_solve.add_argument(
        "--budget", "-b", type=float, default=None, help="Total portfolio budget in USD."
    )
    p_solve.add_argument(
        "--w-max",
        type=float,
        default=None,
        help=f"Single-name weight cap in (0, 1.0] (default: {DEFAULT_W_MAX}).",
    )
    p_solve.add_argument(
        "--cost-bps",
        type=float,
        default=None,
        help=f"Per-side execution cost in bps (default: {DEFAULT_COST_BPS}).",
    )
    p_solve.add_argument(
        "--halted",
        action="append",
        default=[],
        help="Halted/frozen symbol(s) to preserve exact current_shares (repeatable or comma-separated).",
    )
    p_solve.add_argument(
        "--method",
        choices=["auto", "milp", "greedy", "naive"],
        default="auto",
        help="Optimization solver backend (default: auto).",
    )
    p_solve.add_argument(
        "--lam-cash",
        type=float,
        default=DEFAULT_LAM_CASH,
        help=f"MILP cash-drag penalty weight (default: {DEFAULT_LAM_CASH}).",
    )
    p_solve.add_argument("--csv", default=None, help="Write RFC 4180 CSV order sheet to path.")
    p_solve.add_argument("--md", default=None, help="Write Markdown report to path.")
    p_solve.add_argument("--json", action="store_true", help="Print machine-readable JSON to stdout.")

    p_demo = sub.add_parser(
        "demo",
        help="Run built-in synthetic 30-stock quality basket demo comparing Naive Floor vs Greedy vs MILP.",
    )
    p_demo.add_argument(
        "--budget", "-b", type=float, default=25000.0, help="Demo budget in USD (default: 25000)."
    )
    p_demo.add_argument(
        "--w-max", type=float, default=0.15, help="Single-name weight cap (default: 0.15)."
    )
    p_demo.add_argument(
        "--cost-bps", type=float, default=DEFAULT_COST_BPS, help="Per-side cost in bps (default: 10)."
    )
    p_demo.add_argument(
        "--halted",
        action="append",
        default=[],
        help="Optional halted symbol(s) for demo.",
    )
    p_demo.add_argument(
        "--method",
        choices=["auto", "milp", "greedy", "naive"],
        default="auto",
        help="Solver method (default: auto).",
    )
    p_demo.add_argument(
        "--lam-cash",
        type=float,
        default=DEFAULT_LAM_CASH,
        help=f"MILP cash-drag penalty weight (default: {DEFAULT_LAM_CASH}).",
    )
    p_demo.add_argument("--json", action="store_true", help="Print JSON output.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning POSIX exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "solve":
            return _run_solve(args)
        if args.command == "demo":
            return _run_demo(args)
        parser.error(f"Unknown command: {args.command}")
        return 2
    except FrozenExceedsBudgetError as exc:
        print(f"Error [FROZEN_EXCEEDS_BUDGET]: {exc}", file=sys.stderr)
        return 2
    except (WholeShareError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
