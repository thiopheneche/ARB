"""
Cross-Rollup Dual-Decomposed Optimal Routing Engine
===================================================
Synthesizes:
  1. "An Efficient Algorithm for Optimal Routing Through Constant Function Market Makers"
     (Diamandis, Evans, Chitra, Angeris, 2023; CFMMRouter.jl)
  2. "Cross-Rollup MEV: Non-Atomic Arbitrage Across L2 Blockchains"
     (Gogol, Messias, Miori, Tessone, Livshits, arXiv:2406.02172)

Mathematical Formulation (in USD-normalized asset units, 1 unit == $1):
  Maximize:
      sum_j Psi_global[j]
      - sum_{k=1}^K sum_{j=1}^n [ 0.5 * rho[k,j] * (Psi[k,j])^2
                                  + rho[k,j] * (I[k,j] - I_target[k,j]) * Psi[k,j] ]
      - sum_{k active} Gas_k

  Subject to:
      Psi_global = sum_{k=1}^K Psi[k] >= 0              (Global Delta-Neutrality)
      Psi[k] = sum_{i in M_k} A_i (Lambda_i - Delta_i)  (Per-Rollup CFMM flow balance)
      Psi[k] >= -I[k]                                   (Per-Rollup local inventory cap)
      phi_i(R_i + gamma_eff_i * Delta_i - Lambda_i) >= phi_i(R_i)
          where gamma_eff_i = gamma_i * (1 - beta_k)    (Non-atomic slippage/latency buffer)

Dual Decomposition:
  - Global unified clearing price:       nu >= 1        (shape: n)
  - Per-Rollup local shadow price:       mu[k] > 0      (shape: K x n)
  - Dual objective (strictly convex, C^1 smooth, embarrassingly parallel across K Rollups):
      g(nu, mu) = sum_{k=1}^K [
          sum_{j=1}^n phi*_{k,j}(nu[j] - mu[k,j])       # Closed-form inventory/rebal conjugate
        + sum_{i in M_k} arb_i(A_i^T mu[k])             # Closed-form per-pool V2/V3 subproblem
      ]
  Solved via L-BFGS-B in milliseconds, followed by discrete real-time Gas pruning.
"""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from cfmm_router import CFMM, ProductTwoCoin, UniV3Pool

try:
    import cvxpy as cp
except ImportError:
    cp = None


@dataclass
class RollupState:
    """Represents a single Rollup / L1 execution domain."""
    name: str
    block_number: int
    pools: List[CFMM]                  # pools indexed against global canonical token list
    inventory_usd: np.ndarray          # I[k, j]: available USD inventory per global token j
    target_inventory_usd: np.ndarray   # I_target[k, j]: desired target USD inventory per token j
    skew_penalty_rho: np.ndarray       # rho[k, j] > 0: quadratic skew/rebalancing cost (1/$)
    slippage_buffer_bps: float         # beta_k in bps: non-atomic latency/adverse-selection cushion
    gas_price_gwei: float
    native_usd: float
    base_gas_usd: float                # fixed L2+L1 tx overhead when chain is active
    per_hop_gas_usd: float             # incremental gas cost per active pool swap on this chain


@dataclass
class CrossRollupResult:
    method: str
    solve_time_ms: float
    active_chains: List[str]
    global_clearing_prices: np.ndarray     # nu * ref_prices_usd
    local_shadow_prices: Dict[str, np.ndarray]  # mu[k] * ref_prices_usd
    per_chain_flows_usd: Dict[str, np.ndarray]  # exact forward Psi[k] in USD
    global_net_flow_usd: np.ndarray        # sum_k Psi[k] in USD (Delta-neutral >= 0)
    gross_arb_profit_usd: float            # exact forward profit using TRUE on-chain gamma (no beta_k)
    buffered_arb_profit_usd: float         # conservative profit after non-atomic slippage buffer beta_k
    rebalancing_benefit_usd: float         # -Delta Phi (positive when trade reduces inventory skew!)
    total_gas_usd: float
    net_arb_profit_usd: float              # gross_arb_profit_usd - total_gas_usd
    net_risk_adjusted_usd: float           # buffered_arb_profit_usd + rebalancing_benefit_usd - total_gas_usd
    dual_objective_usd: float
    per_chain_trades: Dict[str, List[dict]]
    converged: bool
    message: str


def _apply_scale_and_buffer(pools: Sequence[CFMM], prices_usd: np.ndarray, beta_bps: float) -> List[CFMM]:
    """Scale pool into USD units (1 unit == $1) and apply non-atomic slippage buffer beta_k."""
    buf_mult = 1.0 - beta_bps / 10_000.0
    out: List[CFMM] = []
    for p in pools:
        i0, i1 = p.tokens
        sp = p.scaled(float(prices_usd[i0]), float(prices_usd[i1]))
        sp.gamma = sp.gamma * buf_mult
        out.append(sp)
    return out


def _eval_single_rollup(
    scaled_pools: List[CFMM],
    mu_k: np.ndarray,
    nu: np.ndarray,
    inv_k: np.ndarray,
    tgt_k: np.ndarray,
    rho_k: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Evaluate one Rollup's contribution to the dual objective and gradients:
      - Inventory conjugate: phi*_k(nu - mu_k)
      - Local CFMM pools:    sum_{i in M_k} arb_i(A_i^T mu_k)
    Returns: (val_k, x_star_k, pool_net_k)
    """
    # 1. Closed-form inventory & rebalancing conjugate per asset j:
    #    x* = max(-I, (I_target - I) + (nu - mu) / rho)
    delta_p = nu - mu_k
    skew = inv_k - tgt_k
    x_star = np.maximum(-inv_k, -skew + delta_p / rho_k)
    phi_conj = float(np.sum(delta_p * x_star - 0.5 * rho_k * (x_star ** 2) - rho_k * skew * x_star))

    # 2. Local CFMM arbitrage subproblems (independent closed-form per pool)
    n = len(nu)
    pool_net = np.zeros(n, dtype=float)
    arb_val = 0.0
    for p in scaled_pools:
        i0, i1 = p.tokens
        d, l = p.find_arb(float(mu_k[i0]), float(mu_k[i1]))
        net0 = l[0] - d[0]
        net1 = l[1] - d[1]
        if net0 != 0.0 or net1 != 0.0:
            arb_val += mu_k[i0] * net0 + mu_k[i1] * net1
            pool_net[i0] += net0
            pool_net[i1] += net1

    return phi_conj + arb_val, x_star, pool_net


def solve_cross_rollup_dual(
    rollups: Sequence[RollupState],
    tokens: Sequence[str],
    prices_usd: Sequence[float],
    parallel: bool = True,
    maxiter: int = 3000,
    gtol: float = 1e-8,
) -> CrossRollupResult:
    """
    Solves the Cross-Rollup Non-Atomic Arbitrage & Inventory Rebalancing convex program
    via Dual Decomposition + L-BFGS-B.
    """
    t0 = time.perf_counter()
    c = np.asarray(prices_usd, dtype=float)
    n = len(c)
    K = len(rollups)

    # Pre-scale pools per Rollup with USD normalization + non-atomic slippage buffer beta_k
    scaled_by_chain = [
        _apply_scale_and_buffer(r.pools, c, r.slippage_buffer_bps) for r in rollups
    ]

    # Variable vector z = [nu (n), mu_0 (n), ..., mu_{K-1} (n)] -> length (K + 1) * n
    z0 = np.ones((K + 1) * n, dtype=float) * (1.0 + 1e-5)
    # Bounds: nu >= 1.0 (from Psi_global >= 0), mu_k >= 0.05 (strictly positive local prices)
    bounds = [(1.0, None)] * n + [(0.05, None)] * (K * n)

    pool_exec = ThreadPoolExecutor(max_workers=min(K, 8)) if (parallel and K > 1) else None
    last_z = [None]
    last_fg = [None]

    def eval_dual(z: np.ndarray) -> Tuple[float, np.ndarray]:
        if last_z[0] is not None and np.array_equal(z, last_z[0]):
            return last_fg[0]
        nu = z[:n]
        mus = [z[(k + 1) * n:(k + 2) * n] for k in range(K)]

        if pool_exec is not None:
            futs = [
                pool_exec.submit(
                    _eval_single_rollup,
                    scaled_by_chain[k],
                    mus[k],
                    nu,
                    rollups[k].inventory_usd,
                    rollups[k].target_inventory_usd,
                    rollups[k].skew_penalty_rho,
                )
                for k in range(K)
            ]
            chain_out = [f.result() for f in futs]
        else:
            chain_out = [
                _eval_single_rollup(
                    scaled_by_chain[k],
                    mus[k],
                    nu,
                    rollups[k].inventory_usd,
                    rollups[k].target_inventory_usd,
                    rollups[k].skew_penalty_rho,
                )
                for k in range(K)
            ]

        total_val = 0.0
        grad = np.zeros_like(z)
        grad_nu = np.zeros(n, dtype=float)
        for k, (val_k, x_star_k, pool_net_k) in enumerate(chain_out):
            total_val += val_k
            grad_nu += x_star_k
            grad[(k + 1) * n:(k + 2) * n] = pool_net_k - x_star_k
        grad[:n] = grad_nu

        last_z[0] = z.copy()
        last_fg[0] = (total_val, grad)
        return total_val, grad

    try:
        res = minimize(
            eval_dual,
            z0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": maxiter, "maxfun": 40000, "ftol": 0.0, "gtol": gtol, "maxcor": 25},
        )
    finally:
        if pool_exec is not None:
            pool_exec.shutdown(wait=False)

    z_opt = res.x
    nu_opt = z_opt[:n]
    mus_opt = [z_opt[(k + 1) * n:(k + 2) * n] for k in range(K)]

    # Reconstruct exact trades and verify BOTH:
    #   (a) conservative buffered execution (with beta_k)
    #   (b) exact raw on-chain forward execution (true gamma_i without beta_k)
    per_chain_trades: Dict[str, List[dict]] = {}
    per_chain_flows_usd: Dict[str, np.ndarray] = {}
    per_chain_buf_flows_usd: Dict[str, np.ndarray] = {}
    local_shadow_prices: Dict[str, np.ndarray] = {}

    total_gas = 0.0
    total_rebal_benefit = 0.0
    active_chains: List[str] = []

    for k, r in enumerate(rollups):
        mu_k = mus_opt[k]
        local_shadow_prices[r.name] = mu_k * c
        trades_k: List[dict] = []
        exact_flow_usd = np.zeros(n, dtype=float)
        buf_flow_usd = np.zeros(n, dtype=float)

        for idx_p, (orig_p, sp) in enumerate(zip(r.pools, scaled_by_chain[k])):
            i0, i1 = orig_p.tokens
            d_s, l_s = sp.find_arb(float(mu_k[i0]), float(mu_k[i1]))
            if d_s[0] < 1e-4 and d_s[1] < 1e-4:
                continue
            if d_s[0] >= d_s[1]:
                local_in, tok_in, tok_out = 0, i0, i1
                amt_in = float(d_s[0]) / c[i0]
            else:
                local_in, tok_in, tok_out = 1, i1, i0
                amt_in = float(d_s[1]) / c[i1]

            # Exact forward output on TRUE on-chain pool (gamma_i)
            amt_out_true = orig_p.forward_out(local_in, amt_in)
            # Buffered forward output (with non-atomic slippage buffer beta_k)
            amt_out_buf = sp.forward_out(local_in, amt_in * c[tok_in]) / c[tok_out]

            usd_in = amt_in * c[tok_in]
            usd_out_true = amt_out_true * c[tok_out]
            usd_out_buf = amt_out_buf * c[tok_out]

            exact_flow_usd[tok_in] -= usd_in
            exact_flow_usd[tok_out] += usd_out_true
            buf_flow_usd[tok_in] -= usd_in
            buf_flow_usd[tok_out] += usd_out_buf

            trades_k.append({
                "chain": r.name,
                "pool_idx": idx_p,
                "dex": orig_p.dex,
                "pool_type": orig_p.pool_type,
                "address": orig_p.address,
                "fee_bps": round((1.0 - orig_p.gamma) * 10000, 2),
                "token_in": tokens[tok_in],
                "token_out": tokens[tok_out],
                "amount_in": amt_in,
                "amount_out": amt_out_true,
                "usd_in": usd_in,
                "usd_out": usd_out_true,
            })

        per_chain_trades[r.name] = trades_k
        per_chain_flows_usd[r.name] = exact_flow_usd
        per_chain_buf_flows_usd[r.name] = buf_flow_usd

        if trades_k:
            active_chains.append(r.name)
            total_gas += r.base_gas_usd + len(trades_k) * r.per_hop_gas_usd

        # Rebalancing benefit = -(Delta Phi) = Phi(0) - Phi(Psi_k)
        skew = r.inventory_usd - r.target_inventory_usd
        delta_phi = float(np.sum(0.5 * r.skew_penalty_rho * (exact_flow_usd ** 2) + r.skew_penalty_rho * skew * exact_flow_usd))
        total_rebal_benefit += (-delta_phi)

    global_net_usd = sum(per_chain_flows_usd.values(), np.zeros(n, dtype=float))
    global_buf_usd = sum(per_chain_buf_flows_usd.values(), np.zeros(n, dtype=float))
    gross_arb = float(np.sum(global_net_usd))
    buf_arb = float(np.sum(global_buf_usd))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return CrossRollupResult(
        method="CrossRollup_Dual_LBFGSB",
        solve_time_ms=elapsed_ms,
        active_chains=active_chains,
        global_clearing_prices=nu_opt * c,
        local_shadow_prices=local_shadow_prices,
        per_chain_flows_usd=per_chain_flows_usd,
        global_net_flow_usd=global_net_usd,
        gross_arb_profit_usd=gross_arb,
        buffered_arb_profit_usd=buf_arb,
        rebalancing_benefit_usd=total_rebal_benefit,
        total_gas_usd=total_gas,
        net_arb_profit_usd=gross_arb - total_gas,
        net_risk_adjusted_usd=buf_arb + total_rebal_benefit - total_gas,
        dual_objective_usd=float(res.fun),
        per_chain_trades=per_chain_trades,
        converged=bool(res.success),
        message=str(res.message),
    )


def solve_cross_rollup_gas_aware(
    rollups: Sequence[RollupState],
    tokens: Sequence[str],
    prices_usd: Sequence[float],
    min_leg_profit_usd: float = 0.0,
) -> CrossRollupResult:
    """
    Outer discrete Gas-aware optimizer:
      1. Solves the full multi-chain dual problem in milliseconds.
      2. Tests dropping high-gas chains (e.g. Ethereum L1 when L1 gas exceeds its
         marginal spread contribution) and pruning tiny dust legs whose volume
         cannot pay for their incremental per-hop gas.
      3. Returns the best gas-adjusted risk-aware execution plan.
    """
    best = solve_cross_rollup_dual(rollups, tokens, prices_usd)
    cur_rollups = list(rollups)

    # Greedy backward chain pruning: at each step, pick the SINGLE chain removal
    # that maximizes net_risk_adjusted_usd (so high-gas Ethereum L1 is dropped first!)
    while len(cur_rollups) > 1:
        best_step = None
        best_subset = None
        for drop_idx, r_drop in enumerate(cur_rollups):
            if r_drop.name not in best.active_chains:
                continue
            subset = [r for i, r in enumerate(cur_rollups) if i != drop_idx]
            cand = solve_cross_rollup_dual(subset, tokens, prices_usd)
            if cand.net_risk_adjusted_usd > best.net_risk_adjusted_usd + 1e-4:
                if best_step is None or cand.net_risk_adjusted_usd > best_step.net_risk_adjusted_usd:
                    best_step = cand
                    best_subset = subset
        if best_step is None:
            break
        best = best_step
        cur_rollups = best_subset
    rollups = cur_rollups

    # Iteratively prune dust pool legs whose trade volume * 50bps cannot pay per_hop_gas
    pruned_rollups = []
    changed = False
    for r in rollups:
        active_trades = best.per_chain_trades.get(r.name, [])
        if not active_trades:
            pruned_rollups.append(r)
            continue
        # Keep pools that had significant volume (at least enough to beat per_hop_gas)
        min_vol = max(r.per_hop_gas_usd * 20.0, min_leg_profit_usd)
        keep_ids = {t["pool_idx"] for t in active_trades if t["usd_in"] >= min_vol}
        if 0 < len(keep_ids) < len(active_trades):
            changed = True
            new_r = RollupState(
                name=r.name,
                block_number=r.block_number,
                pools=[r.pools[i] for i in sorted(keep_ids)],
                inventory_usd=r.inventory_usd,
                target_inventory_usd=r.target_inventory_usd,
                skew_penalty_rho=r.skew_penalty_rho,
                slippage_buffer_bps=r.slippage_buffer_bps,
                gas_price_gwei=r.gas_price_gwei,
                native_usd=r.native_usd,
                base_gas_usd=r.base_gas_usd,
                per_hop_gas_usd=r.per_hop_gas_usd,
            )
            pruned_rollups.append(new_r)
        else:
            pruned_rollups.append(r)

    if changed:
        res_pruned = solve_cross_rollup_dual(pruned_rollups, tokens, prices_usd)
        if res_pruned.net_risk_adjusted_usd > best.net_risk_adjusted_usd:
            best = res_pruned

    return best


def solve_cross_rollup_cvxpy(
    rollups: Sequence[RollupState],
    tokens: Sequence[str],
    prices_usd: Sequence[float],
) -> Tuple[float, float, Dict[str, np.ndarray]]:
    """
    Ground-truth CVXPY primal solver for unit-testing strong duality of
    `solve_cross_rollup_dual` (supports V2 and multi-tick V3).
    Returns: (primal_opt_val, solve_time_ms, per_chain_psi_usd)
    """
    if cp is None:
        raise RuntimeError("cvxpy not installed")
    t0 = time.perf_counter()
    c = np.asarray(prices_usd, dtype=float)
    n = len(c)

    cons = []
    psi_chains = []
    obj_terms = []

    for r in rollups:
        scaled_pools = _apply_scale_and_buffer(r.pools, c, r.slippage_buffer_bps)
        psi_k = cp.Variable(n)
        psi_chains.append(psi_k)
        # Hard inventory cap: Psi_k >= -I_k
        cons.append(psi_k >= -r.inventory_usd)

        # Quadratic inventory skew penalty: -0.5*rho*psi^2 - rho*(I - I_tgt)*psi
        skew = r.inventory_usd - r.target_inventory_usd
        quad_pen = 0.5 * cp.sum(cp.multiply(r.skew_penalty_rho, cp.square(psi_k)))
        lin_pen = cp.sum(cp.multiply(r.skew_penalty_rho * skew, psi_k))
        obj_terms.append(-(quad_pen + lin_pen))

        net_terms = [[] for _ in range(n)]
        for p in scaled_pools:
            i0, i1 = p.tokens
            if isinstance(p, ProductTwoCoin):
                d = cp.Variable(2, nonneg=True)
                l = cp.Variable(2, nonneg=True)
                new_r = p.R + p.gamma * d - l
                cons.append(new_r >= 0)
                cons.append(cp.geo_mean(new_r) >= math.sqrt(float(p.R[0] * p.R[1])))
                net_terms[i0].append(l[0] - d[0])
                net_terms[i1].append(l[1] - d[1])
            elif isinstance(p, UniV3Pool):
                valid_ticks = [t for t in p.ticks if t.L > 0.0]
                K_t = len(valid_ticks)
                if K_t > 0:
                    dt = cp.Variable((K_t, 2), nonneg=True)
                    lt = cp.Variable((K_t, 2), nonneg=True)
                    r0_a = np.array([t.r0 for t in valid_ticks])
                    r1_a = np.array([t.r1 for t in valid_ticks])
                    al_a = np.array([t.alpha for t in valid_ticks])
                    be_a = np.array([t.beta for t in valid_ticks])
                    L_a = np.array([t.L for t in valid_ticks])
                    r0_n = r0_a + p.gamma * dt[:, 0] - lt[:, 0]
                    r1_n = r1_a + p.gamma * dt[:, 1] - lt[:, 1]
                    cons.append(r0_n >= 0)
                    cons.append(r1_n >= 0)
                    u = r0_n + al_a
                    v = r1_n + be_a
                    cons.append(cp.SOC(u + v, cp.vstack([u - v, 2.0 * L_a]), axis=0))
                    d_sum = cp.sum(dt, axis=0)
                    l_sum = cp.sum(lt, axis=0)
                    net_terms[i0].append(l_sum[0] - d_sum[0])
                    net_terms[i1].append(l_sum[1] - d_sum[1])

        chain_pool_net = cp.hstack([cp.sum(ts) if ts else cp.Constant(0.0) for ts in net_terms])
        cons.append(psi_k == chain_pool_net)

    psi_global = cp.sum(psi_chains)
    cons.append(psi_global >= 0)
    prob = cp.Problem(cp.Maximize(cp.sum(psi_global) + cp.sum(obj_terms)), cons)
    prob.solve(solver=cp.CLARABEL)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    flows = {r.name: np.asarray(pk.value, dtype=float) for r, pk in zip(rollups, psi_chains)}
    return float(prob.value), elapsed_ms, flows


# ------------------------------------------------------------------------------
# Strong Duality Self-Test (Dual Decomposition vs CVXPY Ground Truth)
# ------------------------------------------------------------------------------


def _self_test():
    print("=== Cross-Rollup Strong Duality Verification (Dual L-BFGS-B vs CVXPY) ===")
    tokens = ["WETH", "USDC"]
    prices = np.array([2000.0, 1.0])

    # Arbitrum: WETH cheap ($1985), plenty of USDC, low slippage buffer (1 bps)
    arb_pools = [
        ProductTwoCoin(tokens=(0, 1), gamma=0.9995, R=np.array([500.0, 992_500.0]), dex="Arb_V2", address="0xarb1"),
        UniV3Pool.from_tick_ranges(
            tokens=(0, 1), gamma=0.9995, current_price=1986.0,
            tick_ranges=[(1970.0, 1995.0, 8000.0), (1995.0, 2020.0, 8000.0)],
            dex="Arb_V3", address="0xarb2",
        ),
    ]
    # Base: WETH expensive ($2015), skewed inventory (holding excess WETH=$15k vs target $10k!)
    base_pools = [
        ProductTwoCoin(tokens=(0, 1), gamma=0.9995, R=np.array([400.0, 806_000.0]), dex="Base_V2", address="0xbase1"),
    ]
    # Optimism: WETH $2002, tight WETH inventory cap ($2,000!) to test active hard box constraint!
    op_pools = [
        ProductTwoCoin(tokens=(0, 1), gamma=0.9995, R=np.array([300.0, 600_600.0]), dex="OP_V2", address="0xop1"),
    ]

    rho = np.array([2e-6, 2e-6])
    rollups = [
        RollupState("arbitrum", 1, arb_pools, np.array([10_000.0, 10_000.0]), np.array([10_000.0, 10_000.0]), rho, 1.0, 0.02, 2000.0, 0.005, 0.003),
        RollupState("base",     1, base_pools, np.array([15_000.0, 5_000.0]),  np.array([10_000.0, 10_000.0]), rho, 3.0, 0.01, 2000.0, 0.008, 0.004),
        RollupState("optimism", 1, op_pools,   np.array([2_000.0, 10_000.0]),  np.array([10_000.0, 10_000.0]), rho, 3.0, 0.01, 2000.0, 0.008, 0.004),
    ]

    r_dual = solve_cross_rollup_dual(rollups, tokens, prices)
    cvx_val, cvx_ms, cvx_flows = solve_cross_rollup_cvxpy(rollups, tokens, prices)

    primal_obj_from_dual = r_dual.buffered_arb_profit_usd + r_dual.rebalancing_benefit_usd
    print(f"  Dual L-BFGS-B: dual_val=${r_dual.dual_objective_usd:.6f}, primal_obj=${primal_obj_from_dual:.6f}, time={r_dual.solve_time_ms:.2f}ms")
    print(f"  CVXPY Primal:  opt_val =${cvx_val:.6f}, time={cvx_ms:.2f}ms ({cvx_ms / max(r_dual.solve_time_ms, 1e-6):.1f}x slower)")
    print(f"  Global Clearing Prices (nu): WETH=${r_dual.global_clearing_prices[0]:.4f}, USDC=${r_dual.global_clearing_prices[1]:.6f}")
    print(f"  Global Net Flow (Delta-Neutral >= 0): WETH=${r_dual.global_net_flow_usd[0]:+.4f}, USDC=${r_dual.global_net_flow_usd[1]:+.4f}")
    for r in rollups:
        f_d = r_dual.per_chain_flows_usd[r.name]
        f_c = cvx_flows[r.name]
        mu = r_dual.local_shadow_prices[r.name]
        print(f"    [{r.name:8s}] shadow_ETH=${mu[0]:.2f} | Dual flow=[ETH ${f_d[0]:+9.2f}, USDC ${f_d[1]:+9.2f}] | CVXPY=[ETH ${f_c[0]:+9.2f}, USDC ${f_c[1]:+9.2f}]")

    assert abs(r_dual.dual_objective_usd - cvx_val) < 1e-2, f"Mismatch: {r_dual.dual_objective_usd} vs {cvx_val}"
    assert np.all(r_dual.global_net_flow_usd >= -1e-2), f"Delta neutrality violated: {r_dual.global_net_flow_usd}"
    print("\nSTRONG DUALITY SELF-TEST PASSED!")


if __name__ == "__main__":
    _self_test()
