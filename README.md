# whole-share-milp

[![CI](https://github.com/guyuhao077-sudo/whole-share-milp/actions/workflows/ci.yml/badge.svg)](https://github.com/guyuhao077-sudo/whole-share-milp/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Zero Mandatory Deps](https://img.shields.io/badge/core%20deps-0%20(stdlib)-brightgreen.svg)](pyproject.toml)

**Whole-Share Integer Portfolio Optimizer & Halted-Symbol (`frozen_weight`) Rebalancer.**

Small and mid-sized accounts ($10K–$50K) trading diversified high-price stock baskets suffer massive **10%–32% idle cash drag** under naive share flooring (`floor(B * w_i / p_i)`). `whole-share-milp` compresses that cash drag to **`< 0.1%`** while minimizing portfolio tracking error using:

1. **Exact SciPy HiGHS MILP** (`scipy.optimize.milp`, optional `[milp]` extra) minimizing unit-simplex L1 weight deviation + cash drag under exact integer share counts and configurable single-name caps (`w_max`).
2. **Zero-Dependency Two-Phase Greedy Marginal-TE (L2) Solver** (pure Python stdlib) with automatic graceful fallback whenever SciPy/NumPy are absent.
3. **Strict `frozen_weight` Halted-Symbol Safety** guaranteeing suspended/halted tickers hold exact existing share counts (`delta_shares = 0`) and fail closed (`FrozenExceedsBudgetError`) if frozen holdings exceed budget.

> **Interactive Visual Studio**: Explore live budget curves, Ledoit-Wolf ex-ante tracking error, and Naive vs Greedy vs HiGHS MILP allocations in the browser at **[Portfolio Optimizer Studio](https://guyuhao077-sudo.github.io/16-portfolio-optimizer/portfolio_optimizer.html)**.

---

## 10-Second Quickstart

### Install

```bash
# Zero-dependency install (pure Python stdlib Greedy TE-Min solver)
pip install git+https://github.com/guyuhao077-sudo/whole-share-milp.git

# Full install with exact SciPy HiGHS MILP solver
pip install "whole-share-milp[milp] @ git+https://github.com/guyuhao077-sudo/whole-share-milp.git"
```

### Run the Live Terminal Demo

```bash
whole-share-milp demo --budget 25000
```

### CLI Rebalance with Halted-Symbol Protection & Exports

```bash
whole-share-milp solve \
  --input examples/sample_basket.json \
  --budget 25000 \
  --w-max 0.15 \
  --cost-bps 10 \
  --halted PEP \
  --method auto \
  --csv orders.csv \
  --md orders.md
```

### Python API

```python
from whole_share_milp import (
    AssetSpec,
    export_csv,
    export_markdown,
    solve_whole_share,
)

assets = [
    AssetSpec("AMZN", price=1850.0, target_weight=0.20, current_shares=1),
    AssetSpec("GOOGL", price=1320.0, target_weight=0.20, current_shares=1),
    AssetSpec("AAPL", price=285.0, target_weight=0.20, current_shares=10),
    AssetSpec("PEP", price=137.0, target_weight=0.20, current_shares=25, halted=True),
    AssetSpec("KO", price=55.0, target_weight=0.20, current_shares=40),
]

result = solve_whole_share(
    assets,
    budget=25_000.0,
    w_max=0.35,
    cost_bps=10.0,
    method="auto",  # Uses SciPy HiGHS MILP when installed, else Greedy TE-Min
)

print(f"Solver: {result.solver_used}")
print(f"Cash drag: {result.cash_drag_pct:.3f}% (saved ${result.cash_drag_saved_usd:,.2f} vs Naive)")
print(f"L1 weight error: {result.l1_weight_error_bps:.1f} bps (Naive: {result.naive_l1_weight_error_bps:.1f} bps)")
print(f"PEP delta (halted): {result.get('PEP').delta_shares} shares ({result.get('PEP').action})")
```

---

## Benchmark: Synthetic 30-Stock Quality Basket (`w_max = 15%`)

Equal-weight 30-stock synthetic basket with realistic nominal price dispersion (`$55`–`$1,850`), reproducible via `whole-share-milp demo --budget <B>`:

| Budget | Method | Cash Drag (%) | Idle Cash ($) | Cash Saved ($) | L1 Weight Error (bps) | Active Names |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **$10,000** | Naive Floor | 31.610% | $3,161.00 | — | 3,161.0 | 26 / 30 |
| **$10,000** | Greedy TE-Min *(zero-dep)* | 0.170% | $17.00 | +$3,144.00 | 2,511.7 | 28 / 30 |
| **$10,000** | **SciPy HiGHS MILP** | **0.110%** | **$11.00** | **+$3,150.00** | **2,255.7** | **28 / 30** |
| **$25,000** | Naive Floor | 20.344% | $5,086.00 | — | 2,034.4 | 28 / 30 |
| **$25,000** | Greedy TE-Min *(zero-dep)* | 0.016% | $4.00 | +$5,082.00 | 1,200.3 | 29 / 30 |
| **$25,000** | **SciPy HiGHS MILP** | **0.016%** | **$4.00** | **+$5,082.00** | **1,200.3** | **29 / 30** |
| **$50,000** | Naive Floor | 9.426% | $4,713.00 | — | 942.6 | 29 / 30 |
| **$50,000** | Greedy TE-Min *(zero-dep)* | 0.000% | $0.00 | +$4,713.00 | 460.9 | 30 / 30 |
| **$50,000** | **SciPy HiGHS MILP** | **0.012%** | **$6.00** | **+$4,707.00** | **446.4** | **30 / 30** |

---

## Mathematical Formulation & `frozen_weight` Halt Safety

### 1. The `frozen_weight` Halted-Symbol Iron Rule

When one or more symbols $i \in H$ are halted or suspended during a rebalance:

- **Exact Share Preservation**: Halted positions keep their exact integer `current_shares` (`delta_shares = 0`, `action = "FROZEN"`, zero phantom sells or buys).
- **Fail-Closed Budget Guard**: Frozen notional is $F = \sum_{i \in H} n_i^{\text{cur}} p_i$. If $F > B$, `solve_whole_share` explicitly raises `FrozenExceedsBudgetError` (CLI exit code `2`) rather than silently emitting impossible sell orders.
- **Residual Budget Renormalization**: Remaining tradable capital $B_{\text{rem}} = B - F$ is allocated across active symbols $i \in A$ with renormalized target weights:
  $$\tilde{w}_i = \frac{w_i}{\sum_{j \in A} w_j}, \quad i \in A$$
  while single-name concentration caps $n_i p_i \le w_{\max} B$ remain anchored to total portfolio equity $B$.

### 2. Exact SciPy HiGHS MILP Formulation

On active symbols $A$ over residual budget $B_{\text{rem}}$:

$$\min_{n_i \in \mathbb{Z}_{\ge 0},\; d_i \ge 0} \; \sum_{i \in A} d_i + \lambda_{\text{cash}} \left(1 - \sum_{i \in A} \frac{n_i p_i}{B_{\text{rem}}}\right)$$

subject to:

$$-d_i \le \frac{n_i p_i}{B_{\text{rem}}} - \tilde{w}_i \le d_i \quad \forall i \in A, \qquad \sum_{i \in A} n_i p_i \le B_{\text{rem}}, \qquad 0 \le n_i \le \left\lfloor \frac{w_{\max} B}{p_i} \right\rfloor$$

At $\lambda_{\text{cash}} = 1$, this is the exact L1 distance on the $(N+1)$-asset simplex (active stocks + zero-target cash sleeve). The configurable default `lam_cash = 1 - 1e-4` acts as a lexicographic tie-breaker so zero-cost overweight ties resolve in favor of lower individual stock L1 deviation.

### 3. Zero-Dependency Two-Phase Greedy Marginal-TE Fallback

When SciPy/NumPy are not installed (or `--method greedy` is requested):
- **Phase 1**: Starting from Naive Floor, iteratively adds 1 affordable share maximizing strict reduction in stock-only L2 tracking error $\sum_i (w_i^{\text{act}} - \tilde{w}_i)^2$.
- **Phase 2**: Iteratively adds 1 affordable share maximizing strict reduction in full $(N+1)$-simplex L2 error $\sum_i (w_i^{\text{act}} - \tilde{w}_i)^2 + w_{\text{cash}}^2$.

### 4. Cost & Turnover Convention

- `one_way_turnover_pct = 0.5 * (buy_notional + sell_notional) / budget * 100`
- `estimated_cost_usd = (buy_notional + sell_notional) * cost_bps / 10_000` (per-side execution cost applied to every traded leg so per-order costs sum exactly to portfolio `estimated_cost_usd`).

---

## 中文简介

`whole-share-milp` 是一个面向中小资金账户（$10K–$50K）的**整股混合整数规划（MILP）组合优化与停牌冻结调仓工具**：

- **零强制依赖 + 自动降级**：核心仅依赖 Python 标准库（内置确定性两阶段 Greedy 边际追踪误差最小化求解器）；安装可选扩展 `whole-share-milp[milp]` 后自动启用 **SciPy HiGHS 精确 MILP**，缺失 SciPy 时自动无痛回退。
- **消除小资金现金拖累**：在 30 只高价分散股票篮子（$25,000 预算、`w_max = 15%`）下，将朴素向下取整（Naive Floor）高达 **20.34%（$5,086）** 的闲置现金拖累压缩至 **0.016%（$4）**，同时 L1 权重偏离由 `2,034.4 bps` 降至 `1,200.3 bps`。
- **停牌 `frozen_weight` 铁律**：停牌标的严格保持原股数不变（`delta_shares = 0`），剩余预算 `B_rem = B - F` 在可交易标的中重新归一；若冻结持仓市值超过总预算，显式抛出 `FrozenExceedsBudgetError` 闭环拒单。
- **即用导出与 CLI**：内置 `whole-share-milp demo` / `solve` 命令、JSON 机读输出、RFC 4180 CSV 与 Markdown 下单表导出；在线交互演示见 [Portfolio Optimizer Studio](https://guyuhao077-sudo.github.io/16-portfolio-optimizer/portfolio_optimizer.html)。

---

## License

[MIT License](LICENSE) © 2026 Gu Yuhao
