"""Comprehensive test suite for whole-share-milp (works in both zero-dep and [milp] installs)."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

import whole_share_milp
from whole_share_milp import (
    AssetSpec,
    FrozenExceedsBudgetError,
    HAS_SCIPY_MILP,
    RebalanceResult,
    WholeShareError,
    __version__,
    export_csv,
    export_markdown,
    get_demo_basket,
    solve_greedy_te,
    solve_milp_highs,
    solve_naive_floor,
    solve_whole_share,
)
from whole_share_milp import solver as solver_mod
from whole_share_milp.cli import main as cli_main


def test_package_version_and_exports() -> None:
    assert __version__ == "0.1.0"
    for name in (
        "AssetSpec",
        "RebalanceResult",
        "solve_whole_share",
        "solve_milp_highs",
        "solve_greedy_te",
        "solve_naive_floor",
        "export_csv",
        "export_markdown",
    ):
        assert hasattr(whole_share_milp, name)


@pytest.mark.parametrize("budget", [10_000.0, 25_000.0, 50_000.0])
def test_auto_and_greedy_dominate_naive_floor_across_budgets(budget: float) -> None:
    basket = get_demo_basket()
    res_auto = solve_whole_share(basket, budget, w_max=0.15, cost_bps=10.0, method="auto")
    res_greedy = solve_whole_share(basket, budget, w_max=0.15, cost_bps=10.0, method="greedy")

    for res in (res_auto, res_greedy):
        assert isinstance(res, RebalanceResult)
        assert res.invested_usd <= budget + 1e-6
        assert res.cash_drag_pct < res.naive_cash_drag_pct
        assert res.cash_drag_saved_usd > 0.0
        assert res.l1_weight_error_bps < res.naive_l1_weight_error_bps
        assert res.active_positions >= res.naive_active_positions

    if budget == 25_000.0:
        assert res_auto.naive_cash_drag_pct > 19.0
        assert res_auto.cash_drag_pct < 0.1


@pytest.mark.skipif(not HAS_SCIPY_MILP, reason="requires optional [milp] dependencies (scipy, numpy)")
@pytest.mark.parametrize("budget", [10_000.0, 25_000.0, 50_000.0])
def test_milp_highs_strictly_dominates_naive_floor(budget: float) -> None:
    basket = get_demo_basket()
    res = solve_whole_share(basket, budget, w_max=0.15, cost_bps=10.0, method="milp")
    assert res.solver_used == "scipy_highs_milp"
    assert res.invested_usd <= budget + 1e-6
    assert res.cash_drag_pct < res.naive_cash_drag_pct
    assert res.cash_drag_saved_usd > 0.0
    assert res.l1_weight_error_bps < res.naive_l1_weight_error_bps

    # Direct vector API matches solve_whole_share active shares
    prices = [a.price for a in basket]
    weights = [a.target_weight for a in basket]
    sh_milp = solve_milp_highs(prices, weights, budget, w_max=0.15, fallback=False)
    sh_naive = solve_naive_floor(prices, weights, budget, w_max=0.15)
    assert [a.target_shares for a in res.allocations] == sh_milp
    assert [a.naive_shares for a in res.allocations] == sh_naive


@pytest.mark.skipif(not HAS_SCIPY_MILP, reason="requires optional [milp] dependencies (scipy, numpy)")
def test_milp_beats_or_ties_greedy_l1_simplex_objective() -> None:
    basket = get_demo_basket()
    budget = 10_000.0
    res_milp = solve_whole_share(basket, budget, w_max=0.15, method="milp")
    res_greedy = solve_whole_share(basket, budget, w_max=0.15, method="greedy")
    lam = res_milp.lam_cash
    obj_milp = (res_milp.l1_weight_error_bps / 10000.0) + lam * (res_milp.cash_drag_pct / 100.0)
    obj_greedy = (res_greedy.l1_weight_error_bps / 10000.0) + lam * (res_greedy.cash_drag_pct / 100.0)
    assert obj_milp <= obj_greedy + 1e-9


def test_greedy_fallback_when_scipy_mocked_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(solver_mod, "HAS_SCIPY_MILP", False)
    monkeypatch.setattr(solver_mod, "_scipy_milp", None)
    monkeypatch.setattr(solver_mod, "_np", None)

    basket = get_demo_basket()
    res = solve_whole_share(basket, 25_000.0, w_max=0.15, method="auto")
    assert res.solver_used == "greedy_te_min_fallback"
    assert res.cash_drag_pct < 0.1
    assert res.cash_drag_saved_usd > 4_000.0

    # Vector MILP call with fallback=True also returns Greedy solution seamlessly
    prices = [a.price for a in basket]
    weights = [a.target_weight for a in basket]
    sh_fb = solve_milp_highs(prices, weights, 25_000.0, w_max=0.15, fallback=True)
    sh_gr = solve_greedy_te(prices, weights, 25_000.0, w_max=0.15)
    assert sh_fb == sh_gr

    # Explicit method="milp" or fallback=False fails fast with helpful ImportError
    with pytest.raises(ImportError, match=r"whole-share-milp\[milp\]"):
        solve_whole_share(basket, 25_000.0, method="milp")
    with pytest.raises(ImportError, match=r"whole-share-milp\[milp\]"):
        solve_milp_highs(prices, weights, 25_000.0, fallback=False)


def test_greedy_fallback_when_highs_returns_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    if not HAS_SCIPY_MILP:
        pytest.skip("SciPy not installed; already covered by zero-dep fallback test")

    class _DummyRes:
        success = False
        x = None
        message = "simulated failure"

    monkeypatch.setattr(solver_mod, "_scipy_milp", lambda *a, **kw: _DummyRes())
    basket = get_demo_basket()
    res = solve_whole_share(basket, 25_000.0, w_max=0.15, method="auto")
    assert res.solver_used == "greedy_te_min_fallback"
    assert res.invested_usd <= 25_000.0 + 1e-6


def test_frozen_weight_halted_symbol_exact_delta_zero() -> None:
    assets = [
        AssetSpec("PEP", price=140.0, target_weight=0.25, current_shares=30, halted=True),
        AssetSpec("AAPL", price=285.0, target_weight=0.25, current_shares=10),
        AssetSpec("MSFT", price=160.0, target_weight=0.25, current_shares=15),
        AssetSpec("KO", price=55.0, target_weight=0.25, current_shares=20),
    ]
    budget = 15_000.0
    res = solve_whole_share(assets, budget, w_max=0.40, cost_bps=10.0, method="auto")

    pep = res.get("PEP")
    assert pep.halted is True
    assert pep.action == "FROZEN"
    assert pep.current_shares == 30
    assert pep.target_shares == 30
    assert pep.delta_shares == 0
    assert pep.naive_shares == 30
    assert pep.trade_notional_usd == 0.0
    assert pep.estimated_cost_usd == 0.0
    assert res.frozen_count == 1
    assert res.frozen_symbols == ("PEP",)
    assert res.frozen_notional_usd == pytest.approx(4_200.0)
    assert res.residual_budget_usd == pytest.approx(10_800.0)
    assert res.invested_usd <= budget + 1e-6

    # Active target weights renormalized over residual budget: 3 equal active names -> 1/3 * 10800 / 15000 = 0.24
    for sym in ("AAPL", "MSFT", "KO"):
        row = res.get(sym)
        assert row.halted is False
        assert row.target_weight == pytest.approx(0.24, abs=1e-6)


def test_halted_symbols_override_parameter() -> None:
    assets = [
        AssetSpec("PEP", price=150.0, target_weight=0.5, current_shares=20, halted=False),
        AssetSpec("KO", price=50.0, target_weight=0.5, current_shares=10, halted=False),
    ]
    res = solve_whole_share(assets, 10_000.0, halted_symbols=["pep"])
    assert res.get("PEP").action == "FROZEN"
    assert res.get("PEP").delta_shares == 0
    assert res.get("PEP").target_shares == 20
    assert res.get("KO").target_shares == 140  # (10000 - 3000) / 50 = 140


def test_frozen_exceeds_budget_raises_explicit_error() -> None:
    assets = [
        AssetSpec("PEP", price=150.0, target_weight=0.5, current_shares=100, halted=True),
        AssetSpec("KO", price=50.0, target_weight=0.5, current_shares=0),
    ]
    with pytest.raises(FrozenExceedsBudgetError) as exc_info:
        solve_whole_share(assets, 10_000.0)
    err = exc_info.value
    assert err.frozen_notional == pytest.approx(15_000.0)
    assert err.budget == pytest.approx(10_000.0)
    assert err.frozen_symbols == ("PEP",)


def test_single_name_w_max_constraint_enforced() -> None:
    assets = [
        AssetSpec("BIG", price=100.0, target_weight=0.80),
        AssetSpec("SMALL", price=50.0, target_weight=0.20),
    ]
    budget = 10_000.0
    w_max = 0.30
    for method in ("greedy", "auto"):
        res = solve_whole_share(assets, budget, w_max=w_max, method=method)
        for alloc in res.allocations:
            assert alloc.actual_weight <= w_max + 1e-9
            assert alloc.target_notional_usd <= w_max * budget + 1e-6


def test_zero_budget_and_empty_edge_cases() -> None:
    # Zero budget with no halted holdings -> liquidates active holdings cleanly
    assets = [
        AssetSpec("AAPL", price=200.0, target_weight=0.5, current_shares=5),
        AssetSpec("KO", price=50.0, target_weight=0.5, current_shares=10),
    ]
    res_zero = solve_whole_share(assets, 0.0, cost_bps=10.0)
    assert res_zero.invested_usd == 0.0
    assert res_zero.cash_drag_pct == 0.0
    assert res_zero.one_way_turnover_pct == 0.0
    assert res_zero.get("AAPL").target_shares == 0
    assert res_zero.get("AAPL").delta_shares == -5
    assert res_zero.get("AAPL").action == "SELL"
    assert res_zero.sell_notional_usd == pytest.approx(1_500.0)
    assert res_zero.estimated_cost_usd == pytest.approx(1.50)

    # Zero budget with non-zero halted holding -> FrozenExceedsBudgetError
    halted_assets = [AssetSpec("PEP", price=100.0, target_weight=1.0, current_shares=1, halted=True)]
    with pytest.raises(FrozenExceedsBudgetError):
        solve_whole_share(halted_assets, 0.0)

    # Empty basket -> clean empty result
    res_empty = solve_whole_share([], 10_000.0)
    assert res_empty.total_symbols == 0
    assert res_empty.invested_usd == 0.0
    assert res_empty.cash_drag_pct == pytest.approx(100.0)

    # All halted basket within budget -> exact frozen hold
    res_all_halted = solve_whole_share(halted_assets, 500.0)
    assert res_all_halted.get("PEP").target_shares == 1
    assert res_all_halted.get("PEP").delta_shares == 0
    assert res_all_halted.cash_left_usd == pytest.approx(400.0)


def test_zero_target_weight_liquidation_never_buys() -> None:
    assets = [
        AssetSpec("EXIT", price=50.0, target_weight=0.0, current_shares=20),
        AssetSpec("KEEP", price=100.0, target_weight=1.0, current_shares=0),
    ]
    res = solve_whole_share(assets, 2_050.0, method="auto")
    assert res.get("EXIT").target_shares == 0
    assert res.get("EXIT").action == "SELL"
    assert res.get("EXIT").delta_shares == -20
    assert res.get("KEEP").target_shares == 20


def test_input_validation_rejects_bad_values() -> None:
    with pytest.raises(WholeShareError):
        AssetSpec("AAPL", price=-10.0, target_weight=0.5)
    with pytest.raises(WholeShareError):
        AssetSpec("AAPL", price=float("nan"), target_weight=0.5)
    with pytest.raises(WholeShareError):
        AssetSpec("AAPL", price=100.0, target_weight=-0.1)
    with pytest.raises(WholeShareError):
        AssetSpec("AAPL", price=100.0, target_weight=0.5, current_shares=-1)
    with pytest.raises(WholeShareError):
        AssetSpec("=CMD", price=100.0, target_weight=0.5)
    with pytest.raises(WholeShareError):
        solve_whole_share([AssetSpec("A", 100.0, 0.5), AssetSpec("A", 100.0, 0.5)], 1_000.0)
    with pytest.raises(WholeShareError):
        solve_whole_share([AssetSpec("A", 100.0, 1.0)], -100.0)
    with pytest.raises(WholeShareError):
        solve_whole_share([AssetSpec("A", 100.0, 1.0)], 1_000.0, w_max=0.0)
    with pytest.raises(WholeShareError):
        solve_whole_share([AssetSpec("A", 100.0, 1.0)], 1_000.0, method="bogus")


def test_turnover_and_cost_accounting_exact() -> None:
    assets = [
        AssetSpec("AAA", price=100.0, target_weight=0.5, current_shares=100),  # sells 50 -> $5,000
        AssetSpec("BBB", price=50.0, target_weight=0.5, current_shares=0),     # buys 100 -> $5,000
    ]
    res = solve_whole_share(assets, 10_000.0, cost_bps=10.0, method="auto")
    assert res.buy_notional_usd == pytest.approx(5_000.0)
    assert res.sell_notional_usd == pytest.approx(5_000.0)
    assert res.gross_traded_notional_usd == pytest.approx(10_000.0)
    assert res.one_way_turnover_pct == pytest.approx(50.0)
    # 10 bps per leg on $10,000 gross traded = $10.00
    assert res.estimated_cost_usd == pytest.approx(10.0)
    assert sum(a.estimated_cost_usd for a in res.allocations) == pytest.approx(res.estimated_cost_usd)


def test_export_csv_rfc4180_integrity() -> None:
    assets = [
        AssetSpec("PEP", price=137.0, target_weight=0.25, current_shares=10, halted=True),
        AssetSpec("BRK.B", price=226.0, target_weight=0.35, current_shares=5),
        AssetSpec("KO", price=55.0, target_weight=0.40, current_shares=0),
    ]
    res = solve_whole_share(assets, 10_000.0, cost_bps=10.0)
    csv_text = export_csv(res)

    # RFC 4180 CRLF line endings
    assert "\r\n" in csv_text
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 3
    expected_cols = [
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
    assert list(rows[0].keys()) == expected_cols
    by_sym = {r["symbol"]: r for r in rows}
    assert by_sym["PEP"]["action"] == "FROZEN"
    assert by_sym["PEP"]["halted"] == "true"
    assert by_sym["PEP"]["delta_shares"] == "0"
    assert by_sym["BRK.B"]["halted"] == "false"


def test_export_markdown_integrity() -> None:
    basket = get_demo_basket()[:5]
    res = solve_whole_share(basket, 10_000.0, w_max=0.35)
    md = export_markdown(res, title="Custom Test Order Sheet")
    assert md.startswith("# Custom Test Order Sheet")
    assert "| Symbol | Action | Halted |" in md
    assert "Cash Drag" in md
    for spec in basket:
        assert f"| {spec.symbol} |" in md


def test_cli_demo_and_json_schema(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["demo", "--budget", "25000"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Synthetic 30-Stock Quality Basket Demo" in out
    assert "Cash Drag Compression" in out

    rc_json = cli_main(["demo", "--budget", "25000", "--json"])
    assert rc_json == 0
    data = json.loads(capsys.readouterr().out)
    assert data["demo"] == "synthetic_quality30"
    assert data["budget_usd"] == 25000.0
    summary = data["result"]["summary"]
    assert summary["cash_drag_pct"] < 0.1
    assert summary["cash_drag_saved_usd"] > 4000.0
    assert len(data["result"]["allocations"]) == 30


def test_cli_solve_exports_halted_and_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    basket_path = tmp_path / "basket.json"
    csv_path = tmp_path / "orders.csv"
    md_path = tmp_path / "orders.md"
    payload = {
        "target_weights": {"AAPL": 0.4, "MSFT": 0.3, "PEP": 0.3},
        "prices": {"AAPL": 285.0, "MSFT": 158.0, "PEP": 137.0},
        "current_shares": {"AAPL": 10, "MSFT": 10, "PEP": 20},
    }
    basket_path.write_text(json.dumps(payload), encoding="utf-8")

    rc = cli_main(
        [
            "solve",
            "--input",
            str(basket_path),
            "--budget",
            "15000",
            "--w-max",
            "0.50",
            "--cost-bps",
            "10",
            "--halted",
            "PEP",
            "--method",
            "auto",
            "--csv",
            str(csv_path),
            "--md",
            str(md_path),
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert "summary" in out and "allocations" in out
    assert out["summary"]["frozen_count"] == 1
    assert out["summary"]["frozen_symbols"] == ["PEP"]
    pep_row = next(a for a in out["allocations"] if a["symbol"] == "PEP")
    assert pep_row["action"] == "FROZEN"
    assert pep_row["delta_shares"] == 0
    assert pep_row["target_shares"] == 20

    assert csv_path.exists()
    assert md_path.exists()
    assert "PEP,FROZEN,true,20,20,0" in csv_path.read_text(encoding="utf-8")
    assert "| PEP | FROZEN | YES |" in md_path.read_text(encoding="utf-8")

    # Frozen notional ($2,740) > budget ($1,000) -> explicit non-zero exit code 2
    rc_frozen = cli_main(
        [
            "solve",
            "--input",
            str(basket_path),
            "--budget",
            "1000",
            "--halted",
            "PEP",
        ]
    )
    assert rc_frozen == 2
    assert "FROZEN_EXCEEDS_BUDGET" in capsys.readouterr().err

    # Missing file -> non-zero exit code 1
    rc_missing = cli_main(["solve", "--input", str(tmp_path / "missing.json"), "--budget", "5000"])
    assert rc_missing == 1
