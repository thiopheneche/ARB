"""
Live Simultaneous 4-Chain Cross-Rollup MEV Scanner & Rebalancing Simulator
==========================================================================
Fetches live single-block snapshots of Arbitrum, Optimism, Base, and Ethereum
CONCURRENTLY (same wall-clock second), aligns shared canonical assets, and runs
the Cross-Rollup Dual-Decomposed Optimal Router across three live scenarios:

  Scenario 1: L2-Only Balanced Inventory (Arbitrum + Optimism + Base)
              -> Pure non-atomic cross-rollup arbitrage with latency buffers & real gas.
  Scenario 2: Full 4-Chain (L1 + L2) with Gas-Aware Chain Pruning
              -> Automatically tests whether Ethereum L1 spread beats L1 gas + 12s latency.
  Scenario 3: Skewed L2 Inventory -> Organic Delta-Neutral Cross-Rollup Rebalancing
              -> Shows local shadow price shift mu[k] rebalancing inventory without bridging.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple

import numpy as np

from cfmm_router import CFMM, ProductTwoCoin, UniV3Pool
from cross_rollup_router import (
    CrossRollupResult,
    RollupState,
    solve_cross_rollup_dual,
    solve_cross_rollup_gas_aware,
)
from fetch_onchain import fetch_chain_snapshot

# Canonical fungible cross-rollup assets (note: WBTC and cbBTC kept separate!)
CANONICAL_ASSETS = ["WETH", "USDC", "USDT", "DAI", "WBTC", "cbBTC", "wstETH", "LINK", "UNI"]

# Realistic non-atomic latency/adverse-selection buffers (bps) reflecting block times
# Arbitrum: 0.25s blocks | Base & Optimism: 2.0s blocks | Ethereum L1: 12.0s blocks
DEFAULT_SLIPPAGE_BUFFER_BPS = {
    "arbitrum": 1.0,
    "optimism": 2.0,
    "base":     2.0,
    "ethereum": 6.0,
}


def compute_chain_gas_params(chain: str, gas_gwei: float, native_usd: float) -> Tuple[float, float]:
    """Returns (base_gas_usd, per_hop_gas_usd) from live RPC gasPrice + L1 blob fee."""
    exec_base = 65_000 * gas_gwei * 1e-9 * native_usd
    exec_hop = 95_000 * gas_gwei * 1e-9 * native_usd
    if chain in ("base", "optimism"):
        # OP-Stack post-Dencun L1 blob data fee (~$0.003 - $0.005 per tx)
        return exec_base + 0.004, exec_hop + 0.001
    elif chain == "arbitrum":
        # Arbitrum L1 poster fee (~$0.006 per tx)
        return exec_base + 0.006, exec_hop + 0.002
    else:
        return exec_base, exec_hop


def build_aligned_pools(
    snap: dict, global_tokens: List[str]
) -> List[CFMM]:
    tok_to_idx = {t: i for i, t in enumerate(global_tokens)}
    cfmms: List[CFMM] = []
    for p in snap["pools"]:
        t0, t1 = p["token0"], p["token1"]
        if t0 not in tok_to_idx or t1 not in tok_to_idx:
            continue
        i0, i1 = tok_to_idx[t0], tok_to_idx[t1]
        label = f"{snap['chain']}:{p['dex']}:{t0}/{t1}"
        if p["pool_type"] == "V2":
            cfmms.append(
                ProductTwoCoin(
                    tokens=(i0, i1),
                    gamma=float(p["gamma"]),
                    R=np.array([p["reserve0"], p["reserve1"]], dtype=float),
                    name=label,
                    address=p["address"],
                    dex=p["dex"],
                    pool_type="V2",
                )
            )
        elif p["pool_type"] == "V3":
            cfmms.append(
                UniV3Pool.from_tick_ranges(
                    tokens=(i0, i1),
                    gamma=float(p["gamma"]),
                    current_price=float(p["current_price"]),
                    tick_ranges=[(r[0], r[1], r[2]) for r in p["tick_ranges"]],
                    name=label,
                    address=p["address"],
                    dex=p["dex"],
                )
            )
    return cfmms


def print_cross_chain_price_matrix(snapshots: Dict[str, dict], shared_tokens: List[str]):
    chains = list(snapshots.keys())
    print("\n" + "=" * 86)
    print("SIMULTANEOUS CROSS-ROLLUP REFERENCE PRICE MATRIX (Same Wall-Clock Second)")
    print("=" * 86)
    header = f"{'Asset':8s} | " + " | ".join(f"{c.upper():>12s}" for c in chains) + " | Max L2 Spread"
    print(header)
    print("-" * len(header))
    for tok in shared_tokens:
        vals = []
        l2_vals = []
        for c in chains:
            pr = snapshots[c]["ref_prices_usd"].get(tok)
            if pr is not None:
                vals.append(f"${pr:11.4f}" if pr < 10000 else f"${pr:11.2f}")
                if c != "ethereum":
                    l2_vals.append((c, pr))
            else:
                vals.append(f"{'--':>12s}")
        if len(l2_vals) >= 2:
            lo_c, lo_p = min(l2_vals, key=lambda x: x[1])
            hi_c, hi_p = max(l2_vals, key=lambda x: x[1])
            bps = (hi_p / lo_p - 1.0) * 10000.0
            spread_str = f"{bps:6.2f} bps ({lo_c[:3]}->{hi_c[:3]})"
        else:
            spread_str = "--"
        print(f"{tok:8s} | " + " | ".join(vals) + f" | {spread_str}")


def print_result(title: str, res: CrossRollupResult, tokens: List[str], rollups: List[RollupState]):
    print(f"\n{'=' * 86}")
    print(f"SCENARIO: {title}")
    print(f"{'=' * 86}")
    print(
        f"  Solve Time: {res.solve_time_ms:.2f} ms | Active Chains: {res.active_chains} | "
        f"Status: {'CONVERGED' if res.converged else res.message}"
    )
    print(
        f"  Exact On-Chain Gross Arb Profit: ${res.gross_arb_profit_usd:+10.4f}  "
        f"(Buffered w/ non-atomic cushion: ${res.buffered_arb_profit_usd:+10.4f})"
    )
    print(
        f"  Inventory Rebalancing Benefit:   ${res.rebalancing_benefit_usd:+10.4f}  |  "
        f"Real-Time Multi-Chain Gas: ${res.total_gas_usd:8.4f}"
    )
    print(
        f"  Net Cash Arb Profit (Gross-Gas): ${res.net_arb_profit_usd:+10.4f}  |  "
        f"Net Risk+Rebal Adjusted:   ${res.net_risk_adjusted_usd:+10.4f}"
    )

    # Print global Delta-neutral net flows
    nonzero_global = [(tokens[i], res.global_net_flow_usd[i]) for i in range(len(tokens)) if abs(res.global_net_flow_usd[i]) > 1e-3]
    if nonzero_global:
        g_str = ", ".join(f"{t}: ${v:+.3f}" for t, v in nonzero_global)
        print(f"  Global Net Flow (Delta-Neutral): {g_str}")

    # Per-chain summary: local shadow price vs global clearing price, net flows, and trades
    for r in rollups:
        if r.name not in res.per_chain_trades:
            continue
        trades = res.per_chain_trades[r.name]
        flows = res.per_chain_flows_usd[r.name]
        mu = res.local_shadow_prices[r.name]
        nu = res.global_clearing_prices
        if not trades:
            continue
        flow_parts = [f"{tokens[i]} ${flows[i]:+,.2f}" for i in range(len(tokens)) if abs(flows[i]) > 0.05]
        # Show shadow price premium/discount in bps vs global clearing price nu for active tokens
        prem_parts = [
            f"{tokens[i]} {(mu[i]/nu[i] - 1.0)*10000:+.1f}bps"
            for i in range(len(tokens)) if abs(flows[i]) > 0.05
        ]
        chain_gas = r.base_gas_usd + len(trades) * r.per_hop_gas_usd
        print(
            f"\n  [{r.name.upper()} @ Block #{r.block_number}] legs={len(trades)} | "
            f"est_gas=${chain_gas:.4f} | buffer={r.slippage_buffer_bps}bps"
        )
        print(f"    Net Flow:      {', '.join(flow_parts)}")
        print(f"    Shadow mu-nu:  {', '.join(prem_parts)}")
        for tr in sorted(trades, key=lambda x: -x["usd_in"])[:8]:
            print(
                f"      [{tr['pool_type']:2s}] {tr['dex']:18s} ({tr['address'][:10]}.., fee={tr['fee_bps']:4.1f}bps) | "
                f"{tr['amount_in']:11.5g} {tr['token_in']:6s} (${tr['usd_in']:8.2f}) -> "
                f"{tr['amount_out']:11.5g} {tr['token_out']:6s} (${tr['usd_out']:8.2f})"
            )
        if len(trades) > 8:
            print(f"      ... and {len(trades) - 8} smaller split legs")


def main():
    chains = ["arbitrum", "optimism", "base", "ethereum"]
    print(f"Fetching simultaneous live snapshots across {chains} via Multicall3...")
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ch: ex.submit(fetch_chain_snapshot, ch, 2000.0, 4) for ch in chains}
        snapshots = {ch: futs[ch].result() for ch in chains}
    fetch_dt = time.perf_counter() - t0
    print(f"All 4 chains fetched simultaneously in {fetch_dt:.2f}s!")
    for ch in chains:
        s = snapshots[ch]
        print(
            f"  {ch:10s}: block #{s['block_number']:10d} | gas={s['gas_price_gwei']:.4f} gwei | "
            f"pools={len(s['pools'])} (V2={s['stats']['active_v2']}, V3={s['stats']['active_v3']})"
        )

    # Determine canonical assets present on at least 2 chains
    token_chain_count = {}
    for ch, s in snapshots.items():
        for tok in s["tokens"]:
            if tok in CANONICAL_ASSETS:
                token_chain_count[tok] = token_chain_count.get(tok, 0) + 1
    shared_tokens = [t for t in CANONICAL_ASSETS if token_chain_count.get(t, 0) >= 2]

    # Global reference USD price = median across chains where present
    global_prices = np.array([
        float(np.median([snapshots[c]["ref_prices_usd"][t] for c in chains if t in snapshots[c]["ref_prices_usd"]]))
        for t in shared_tokens
    ], dtype=float)

    print_cross_chain_price_matrix(snapshots, shared_tokens)

    # Build aligned pools per chain
    pools_by_chain = {ch: build_aligned_pools(snapshots[ch], shared_tokens) for ch in chains}
    n = len(shared_tokens)

    def make_rollup_state(
        ch: str,
        inv_usd: np.ndarray,
        tgt_usd: np.ndarray,
        rho_val: float,
        slip_override: float = None,
    ) -> RollupState:
        s = snapshots[ch]
        base_g, hop_g = compute_chain_gas_params(ch, s["gas_price_gwei"], s["native_usd"])
        return RollupState(
            name=ch,
            block_number=s["block_number"],
            pools=pools_by_chain[ch],
            inventory_usd=inv_usd.copy(),
            target_inventory_usd=tgt_usd.copy(),
            skew_penalty_rho=np.full(n, rho_val, dtype=float),
            slippage_buffer_bps=DEFAULT_SLIPPAGE_BUFFER_BPS[ch] if slip_override is None else slip_override,
            gas_price_gwei=s["gas_price_gwei"],
            native_usd=s["native_usd"],
            base_gas_usd=base_g,
            per_hop_gas_usd=hop_g,
        )

    # ------------------------------------------------------------------
    # Scenario 1: L2-Only Balanced Inventory (Arbitrum + Optimism + Base)
    # ------------------------------------------------------------------
    bal_inv = np.full(n, 50_000.0)
    l2_balanced = [make_rollup_state(ch, bal_inv, bal_inv, rho_val=1e-7) for ch in ["arbitrum", "optimism", "base"]]
    res_s1 = solve_cross_rollup_gas_aware(l2_balanced, shared_tokens, global_prices)
    print_result(
        "1. L2-Only Balanced Inventory (Arbitrum + Optimism + Base) — Pure Cross-Rollup Arb",
        res_s1,
        shared_tokens,
        l2_balanced,
    )

    # ------------------------------------------------------------------
    # Scenario 2: Full 4-Chain (L1 Ethereum + 3 L2s), Balanced Inventory
    #             Comparing Raw Dual vs Gas-Aware Chain Pruning
    # ------------------------------------------------------------------
    all4_balanced = [make_rollup_state(ch, bal_inv, bal_inv, rho_val=1e-7) for ch in chains]
    res_s2_raw = solve_cross_rollup_dual(all4_balanced, shared_tokens, global_prices)
    res_s2_pruned = solve_cross_rollup_gas_aware(all4_balanced, shared_tokens, global_prices)
    print_result(
        "2a. Full 4-Chain (Arb+OP+Base+ETH) Raw Dual Solution (Before Gas Pruning)",
        res_s2_raw,
        shared_tokens,
        all4_balanced,
    )
    print_result(
        "2b. Full 4-Chain After Automatic Gas-Aware Chain & Leg Pruning",
        res_s2_pruned,
        shared_tokens,
        all4_balanced,
    )

    # ------------------------------------------------------------------
    # Scenario 3: Skewed L2 Inventory -> Organic Delta-Neutral Rebalancing
    # ------------------------------------------------------------------
    # Suppose prior arbitrage left Arbitrum heavy in WETH ($80k) & light in USDC ($20k),
    # while Base is light in WETH ($20k) & heavy in USDC ($80k), target = $50k each.
    idx_weth = shared_tokens.index("WETH")
    idx_usdc = shared_tokens.index("USDC")
    inv_arb = bal_inv.copy(); inv_arb[idx_weth] = 80_000.0; inv_arb[idx_usdc] = 20_000.0
    inv_base = bal_inv.copy(); inv_base[idx_weth] = 20_000.0; inv_base[idx_usdc] = 80_000.0
    inv_op = bal_inv.copy()
    # rho = 5e-7 / $ => $30,000 skew creates marginal rebalancing shadow incentive of 150 bps (1.5%),
    # comparable to fast-bridge + slippage cost for instant rebalancing!
    l2_skewed = [
        make_rollup_state("arbitrum", inv_arb,  bal_inv, rho_val=5e-7),
        make_rollup_state("optimism", inv_op,   bal_inv, rho_val=5e-7),
        make_rollup_state("base",     inv_base, bal_inv, rho_val=5e-7),
    ]
    res_s3 = solve_cross_rollup_gas_aware(l2_skewed, shared_tokens, global_prices)
    print_result(
        "3. Skewed L2 Inventory (Arb +$30k WETH / Base -$30k WETH) — Auto Delta-Neutral Rebalancing",
        res_s3,
        shared_tokens,
        l2_skewed,
    )

    # Save snapshot summary for reproducibility
    os.makedirs("arb_scanner/snapshots", exist_ok=True)
    out_summary = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "blocks": {ch: snapshots[ch]["block_number"] for ch in chains},
        "shared_tokens": shared_tokens,
        "global_prices_usd": {t: float(p) for t, p in zip(shared_tokens, global_prices)},
        "scenario_1_l2_arb": {
            "solve_ms": round(res_s1.solve_time_ms, 2),
            "gross_usd": round(res_s1.gross_arb_profit_usd, 4),
            "gas_usd": round(res_s1.total_gas_usd, 4),
            "net_usd": round(res_s1.net_arb_profit_usd, 4),
            "active_chains": res_s1.active_chains,
        },
        "scenario_2_all4_raw": {
            "solve_ms": round(res_s2_raw.solve_time_ms, 2),
            "gross_usd": round(res_s2_raw.gross_arb_profit_usd, 4),
            "gas_usd": round(res_s2_raw.total_gas_usd, 4),
            "net_usd": round(res_s2_raw.net_arb_profit_usd, 4),
        },
        "scenario_2_all4_pruned": {
            "solve_ms": round(res_s2_pruned.solve_time_ms, 2),
            "gross_usd": round(res_s2_pruned.gross_arb_profit_usd, 4),
            "gas_usd": round(res_s2_pruned.total_gas_usd, 4),
            "net_usd": round(res_s2_pruned.net_arb_profit_usd, 4),
            "active_chains": res_s2_pruned.active_chains,
        },
        "scenario_3_skewed_rebal": {
            "solve_ms": round(res_s3.solve_time_ms, 2),
            "gross_cash_usd": round(res_s3.gross_arb_profit_usd, 4),
            "rebal_benefit_usd": round(res_s3.rebalancing_benefit_usd, 4),
            "gas_usd": round(res_s3.total_gas_usd, 4),
            "net_risk_adj_usd": round(res_s3.net_risk_adjusted_usd, 4),
            "per_chain_flows_usd": {k: {t: round(float(v), 2) for t, v in zip(shared_tokens, arr) if abs(v) > 0.1} for k, arr in res_s3.per_chain_flows_usd.items()},
        },
    }
    with open("arb_scanner/snapshots/cross_rollup_latest.json", "w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2)
    print("\nSaved cross-rollup summary to arb_scanner/snapshots/cross_rollup_latest.json")


if __name__ == "__main__":
    main()
