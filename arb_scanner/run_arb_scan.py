"""
Live On-Chain Multi-DEX CFMM Arbitrage Scanner & Paper 1 vs Paper 2 Benchmark.

Runs BOTH:
  - Paper 1: Direct Convex Optimization via CVXPY (angeris/cfmm-routing-code)
  - Paper 2: Dual Decomposition + L-BFGS-B (bcc-research/CFMMRouter.jl)
on exact single-block live on-chain snapshots across Ethereum, Base, and BSC,
and extracts individual executable 2-hop & 3-hop atomic flash-swap routes
with exact forward-execution verification and gas cost accounting.
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np

from cfmm_router import (
    CFMM,
    ProductTwoCoin,
    RouteResult,
    UniV3Pool,
    optimize_cycle_exact,
    solve_cvxpy_arbitrage,
    solve_dual_arbitrage,
)
from fetch_onchain import fetch_chain_snapshot


def build_cfmms_from_snapshot(snapshot: dict) -> Tuple[List[CFMM], List[str], np.ndarray]:
    tokens = snapshot["tokens"]
    tok_to_idx = {t: i for i, t in enumerate(tokens)}
    prices = np.array([snapshot["ref_prices_usd"][t] for t in tokens], dtype=float)

    cfmms: List[CFMM] = []
    for p in snapshot["pools"]:
        i0 = tok_to_idx[p["token0"]]
        i1 = tok_to_idx[p["token1"]]
        pair_label = f"{p['dex']}:{p['token0']}/{p['token1']}"
        if p["pool_type"] == "V2":
            cfmms.append(
                ProductTwoCoin(
                    tokens=(i0, i1),
                    gamma=float(p["gamma"]),
                    R=np.array([p["reserve0"], p["reserve1"]], dtype=float),
                    name=pair_label,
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
                    name=pair_label,
                    address=p["address"],
                    dex=p["dex"],
                )
            )
    return cfmms, tokens, prices


def estimate_gas_cost_usd(chain: str, num_hops: int, gas_price_gwei: float, native_usd: float) -> float:
    if num_hops <= 0:
        return 0.0
    # Atomic arb contract: ~65k base + ~95k per V2/V3 swap hop
    gas_units = 65_000 + 95_000 * num_hops
    exec_usd = gas_units * (gas_price_gwei * 1e-9) * native_usd
    if chain == "base":
        # Add approximate OP-Stack L1 blob data fee (~$0.004)
        exec_usd += 0.004
    return exec_usd


def pool_marginal_rate(p: CFMM, local_in: int) -> float:
    """Marginal output tokens per 1 input token (including fee gamma)."""
    if isinstance(p, ProductTwoCoin):
        r_in = float(p.R[local_in])
        r_out = float(p.R[1 - local_in])
        return p.gamma * (r_out / r_in) if r_in > 0 else 0.0
    elif isinstance(p, UniV3Pool):
        # current_price = token1 / token0
        if local_in == 0:
            return p.gamma * p.current_price
        else:
            return p.gamma / p.current_price if p.current_price > 0 else 0.0
    return 0.0


def find_executable_cycles(
    cfmms: List[CFMM],
    tokens: List[str],
    prices: np.ndarray,
    chain: str,
    gas_price_gwei: float,
    native_usd: float,
    active_pool_indices: set,
    top_k: int = 8,
) -> List[dict]:
    """
    Finds individual executable 2-hop and 3-hop atomic arbitrage cycles
    (starting & ending in the exact same token, zero deficit in any other token),
    computes exact optimal input size via Brent optimization, and nets out exact gas.
    """
    # Build directed edges: adj[u] = list of (v, pool_idx, local_in, marginal_rate)
    adj: Dict[int, List[Tuple[int, int, int, float]]] = {}
    for idx, p in enumerate(cfmms):
        u, v = p.tokens
        r_uv = pool_marginal_rate(p, 0)
        r_vu = pool_marginal_rate(p, 1)
        if r_uv > 0:
            adj.setdefault(u, []).append((v, idx, 0, r_uv))
        if r_vu > 0:
            adj.setdefault(v, []).append((u, idx, 1, r_vu))

    found_cycles = []
    seen_sig = set()

    # 1. All 2-hop cycles (u -> v -> u across two distinct pools)
    for u, edges_uv in adj.items():
        for v, p1_idx, l1_in, r1 in edges_uv:
            if u >= v:
                continue  # avoid duplicate orientation of same pair
            for w, p2_idx, l2_in, r2 in adj.get(v, []):
                if w != u or p2_idx == p1_idx:
                    continue
                gain_factor = r1 * r2
                if gain_factor <= 1.00001:
                    continue
                sig = tuple(sorted([p1_idx, p2_idx]))
                if sig in seen_sig:
                    continue
                seen_sig.add(sig)
                hops = [(cfmms[p1_idx], l1_in), (cfmms[p2_idx], l2_in)]
                opt_in, prof_tok, prof_usd, amts = optimize_cycle_exact(hops, prices[u])
                if prof_usd > 1e-4:
                    gas_usd = estimate_gas_cost_usd(chain, 2, gas_price_gwei, native_usd)
                    found_cycles.append({
                        "hops": 2,
                        "start_token": tokens[u],
                        "path": f"{tokens[u]} -> {tokens[v]} -> {tokens[u]}",
                        "edge_bps": round((gain_factor - 1.0) * 10000, 2),
                        "opt_in_tokens": opt_in,
                        "opt_in_usd": round(opt_in * prices[u], 4),
                        "gross_profit_usd": round(prof_usd, 6),
                        "gas_usd": round(gas_usd, 6),
                        "net_profit_usd": round(prof_usd - gas_usd, 6),
                        "legs": [
                            {
                                "dex": cfmms[p1_idx].dex,
                                "type": cfmms[p1_idx].pool_type,
                                "address": cfmms[p1_idx].address,
                                "in": f"{amts[0]:.6g} {tokens[u]}",
                                "out": f"{amts[1]:.6g} {tokens[v]}",
                                "fee_bps": round((1.0 - cfmms[p1_idx].gamma) * 10000, 2),
                            },
                            {
                                "dex": cfmms[p2_idx].dex,
                                "type": cfmms[p2_idx].pool_type,
                                "address": cfmms[p2_idx].address,
                                "in": f"{amts[1]:.6g} {tokens[v]}",
                                "out": f"{amts[2]:.6g} {tokens[u]}",
                                "fee_bps": round((1.0 - cfmms[p2_idx].gamma) * 10000, 2),
                            },
                        ],
                    })

    # 2. 3-hop triangular cycles (u -> v -> w -> u) using best pool per directed pair + active pools
    # Keep top 2 marginal-rate pools per directed (a -> b) edge to keep search instant & thorough
    best_edges: Dict[Tuple[int, int], List[Tuple[int, int, float]]] = {}
    for u, elist in adj.items():
        by_v: Dict[int, List[Tuple[int, int, float]]] = {}
        for v, pidx, lin, rate in elist:
            by_v.setdefault(v, []).append((pidx, lin, rate))
        for v, cand in by_v.items():
            cand.sort(key=lambda x: -x[2])
            # Always keep top 2 rates + any pool flagged active by Paper 2
            kept = cand[:2]
            kept_ids = {x[0] for x in kept}
            for x in cand[2:]:
                if x[0] in active_pool_indices and x[0] not in kept_ids:
                    kept.append(x)
                    kept_ids.add(x[0])
            best_edges[(u, v)] = kept

    n = len(tokens)
    for u in range(n):
        for v in range(u + 1, n):
            if (u, v) not in best_edges:
                continue
            for w in range(u + 1, n):
                if w == v:
                    continue
                if (v, w) not in best_edges or (w, u) not in best_edges:
                    continue
                for p1_idx, l1_in, r1 in best_edges[(u, v)]:
                    for p2_idx, l2_in, r2 in best_edges[(v, w)]:
                        if p2_idx == p1_idx:
                            continue
                        for p3_idx, l3_in, r3 in best_edges[(w, u)]:
                            if p3_idx in (p1_idx, p2_idx):
                                continue
                            gain_factor = r1 * r2 * r3
                            if gain_factor <= 1.00005:
                                continue
                            sig = (p1_idx, p2_idx, p3_idx)
                            if sig in seen_sig:
                                continue
                            seen_sig.add(sig)
                            hops = [
                                (cfmms[p1_idx], l1_in),
                                (cfmms[p2_idx], l2_in),
                                (cfmms[p3_idx], l3_in),
                            ]
                            opt_in, prof_tok, prof_usd, amts = optimize_cycle_exact(hops, prices[u])
                            if prof_usd > 1e-4:
                                gas_usd = estimate_gas_cost_usd(chain, 3, gas_price_gwei, native_usd)
                                found_cycles.append({
                                    "hops": 3,
                                    "start_token": tokens[u],
                                    "path": f"{tokens[u]} -> {tokens[v]} -> {tokens[w]} -> {tokens[u]}",
                                    "edge_bps": round((gain_factor - 1.0) * 10000, 2),
                                    "opt_in_tokens": opt_in,
                                    "opt_in_usd": round(opt_in * prices[u], 4),
                                    "gross_profit_usd": round(prof_usd, 6),
                                    "gas_usd": round(gas_usd, 6),
                                    "net_profit_usd": round(prof_usd - gas_usd, 6),
                                    "legs": [
                                        {
                                            "dex": cfmms[p1_idx].dex,
                                            "type": cfmms[p1_idx].pool_type,
                                            "address": cfmms[p1_idx].address,
                                            "in": f"{amts[0]:.6g} {tokens[u]}",
                                            "out": f"{amts[1]:.6g} {tokens[v]}",
                                            "fee_bps": round((1.0 - cfmms[p1_idx].gamma) * 10000, 2),
                                        },
                                        {
                                            "dex": cfmms[p2_idx].dex,
                                            "type": cfmms[p2_idx].pool_type,
                                            "address": cfmms[p2_idx].address,
                                            "in": f"{amts[1]:.6g} {tokens[v]}",
                                            "out": f"{amts[2]:.6g} {tokens[w]}",
                                            "fee_bps": round((1.0 - cfmms[p2_idx].gamma) * 10000, 2),
                                        },
                                        {
                                            "dex": cfmms[p3_idx].dex,
                                            "type": cfmms[p3_idx].pool_type,
                                            "address": cfmms[p3_idx].address,
                                            "in": f"{amts[2]:.6g} {tokens[w]}",
                                            "out": f"{amts[3]:.6g} {tokens[u]}",
                                            "fee_bps": round((1.0 - cfmms[p3_idx].gamma) * 10000, 2),
                                        },
                                    ],
                                })

    found_cycles.sort(key=lambda x: -x["gross_profit_usd"])
    return found_cycles[:top_k]


def analyze_top_spreads(snapshot: dict, top_k: int = 5) -> List[dict]:
    """Find largest direct 2-pool price spreads across DEXes for the same token pair."""
    by_pair: Dict[Tuple[str, str], List[dict]] = {}
    for p in snapshot["pools"]:
        t0, t1 = p["token0"], p["token1"]
        key = (t0, t1) if t0 < t1 else (t1, t0)
        spot = p["spot_price_0_in_1"] if t0 == key[0] else (1.0 / p["spot_price_0_in_1"])
        by_pair.setdefault(key, []).append({
            "dex": p["dex"],
            "pool_type": p["pool_type"],
            "address": p["address"],
            "fee_bps": round((1.0 - p["gamma"]) * 10000, 2),
            "gamma": p["gamma"],
            "spot": spot,
            "tvl_usd": p["tvl_usd"],
        })

    spreads = []
    for (a, b), plist in by_pair.items():
        if len(plist) < 2:
            continue
        low_p = min(plist, key=lambda x: x["spot"])
        high_p = max(plist, key=lambda x: x["spot"])
        gross_bps = (high_p["spot"] / low_p["spot"] - 1.0) * 10000.0
        combined_fee_bps = low_p["fee_bps"] + high_p["fee_bps"]
        net_edge_bps = (high_p["spot"] / low_p["spot"] * low_p["gamma"] * high_p["gamma"] - 1.0) * 10000.0
        spreads.append({
            "pair": f"{a}/{b}",
            "buy_dex": f"{low_p['dex']} ({low_p['fee_bps']}bps)",
            "sell_dex": f"{high_p['dex']} ({high_p['fee_bps']}bps)",
            "buy_addr": low_p["address"],
            "sell_addr": high_p["address"],
            "gross_spread_bps": round(gross_bps, 2),
            "total_fee_bps": round(combined_fee_bps, 2),
            "net_edge_bps": round(net_edge_bps, 2),
            "min_tvl_usd": round(min(low_p["tvl_usd"], high_p["tvl_usd"]), 2),
        })
    spreads.sort(key=lambda x: -x["net_edge_bps"])
    return spreads[:top_k]


def scan_chain(chain: str, save_dir: str = "arb_scanner/snapshots") -> dict:
    print(f"\n{'=' * 78}")
    print(f"SCANNING CHAIN: {chain.upper()}")
    print(f"{'=' * 78}")

    t_fetch = time.perf_counter()
    snap = fetch_chain_snapshot(chain, min_liquidity_usd=2000.0, v3_tick_window=4)
    fetch_s = time.perf_counter() - t_fetch

    os.makedirs(save_dir, exist_ok=True)
    snap_path = os.path.join(save_dir, f"{chain}_block_{snap['block_number']}.json")
    with open(snap_path, "w", encoding="utf-8") as f:
        json.dump(snap, f, indent=2)

    cfmms, tokens, prices = build_cfmms_from_snapshot(snap)
    v2_cfmms = [p for p in cfmms if isinstance(p, ProductTwoCoin)]

    print(
        f"Block #{snap['block_number']} | UTC {snap['timestamp_utc']} | "
        f"Gas {snap['gas_price_gwei']:.4f} gwei ({snap['native_symbol']}=${snap['native_usd']:.2f})"
    )
    print(
        f"Fetched {len(cfmms)} active pools (V2={snap['stats']['active_v2']}, V3={snap['stats']['active_v3']}) "
        f"across {len(tokens)} tokens in {fetch_s:.2f}s"
    )
    price_str = ", ".join(f"{t}=${snap['ref_prices_usd'][t]:.4g}" for t in tokens)
    print(f"Ref USD Prices: {price_str}")

    # 1. Paper 2 (Dual Decomposition + L-BFGS-B) on FULL V2 + Multi-Tick V3 graph
    res_full_p2 = solve_dual_arbitrage(cfmms, prices)
    # 2. Apples-to-apples Paper 1 (CVXPY Clarabel) vs Paper 2 (Dual L-BFGS-B) on V2 subgraph
    res_v2_p2 = solve_dual_arbitrage(v2_cfmms, prices) if v2_cfmms else res_full_p2
    res_v2_p1 = solve_cvxpy_arbitrage(v2_cfmms, prices, solver="CLARABEL") if v2_cfmms else res_full_p2

    v2_speedup = res_v2_p1.solve_time_ms / max(res_v2_p2.solve_time_ms, 1e-6)
    min_psi_usd = float(np.min(res_full_p2.net_flows * prices))

    print("\n--- Global Convex Routing & Solver Comparison ---")
    print(
        f"  [Full V2+V3 ({len(cfmms)} pools)] Paper 2 (Dual L-BFGS-B): "
        f"gross=${res_full_p2.verified_profit_usd:,.4f} | dual=${res_full_p2.dual_value:,.4f} | "
        f"min_flow=${min_psi_usd:+.6f} | active_pools={len(res_full_p2.active_trades)} | "
        f"time={res_full_p2.solve_time_ms:.2f} ms"
    )
    print(
        f"  [V2-Only    ({len(v2_cfmms)} pools)] Paper 2 (Dual L-BFGS-B): "
        f"gross=${res_v2_p2.verified_profit_usd:,.4f} | dual=${res_v2_p2.dual_value:,.4f} | "
        f"time={res_v2_p2.solve_time_ms:.2f} ms"
    )
    print(
        f"  [V2-Only    ({len(v2_cfmms)} pools)] Paper 1 (CVXPY/Clarabel): "
        f"gross=${res_v2_p1.verified_profit_usd:,.4f} | opt=${res_v2_p1.dual_value:,.4f} | "
        f"time={res_v2_p1.solve_time_ms:.2f} ms ({v2_speedup:.1f}x slower)"
    )

    if res_full_p2.active_trades:
        exact_psi = np.zeros(len(tokens), dtype=float)
        for tr in res_full_p2.active_trades:
            exact_psi[tr["token_in"]] -= tr["amount_in"]
            exact_psi[tr["token_out"]] += tr["amount_out"]
        print("\n  Global Optimal Net Token Flows (Psi >= 0 verifies zero-capital feasibility):")
        for i, sym in enumerate(tokens):
            usd_flow = exact_psi[i] * prices[i]
            if abs(usd_flow) > 1e-4:
                print(f"    {sym:8s}: {exact_psi[i]:+14.6g}  (${usd_flow:+10.4f})")

    # 3. Extract Individual Executable Atomic 2-Hop & 3-Hop Arbitrage Cycles
    active_ids = {tr["pool_idx"] for tr in res_full_p2.active_trades}
    cycles = find_executable_cycles(
        cfmms, tokens, prices, chain, snap["gas_price_gwei"], snap["native_usd"], active_ids, top_k=8
    )

    print(f"\n--- Top Individual Executable Atomic Cycles (Exact Flash-Swap Sizing) ---")
    if not cycles:
        print("  No profitable 2-hop or 3-hop cycles found at this block (all spreads inside fee bands).")
    else:
        for idx_c, cyc in enumerate(cycles, 1):
            status = "PROFITABLE AFTER GAS!" if cyc["net_profit_usd"] > 0 else "Unprofitable after gas"
            print(
                f"  #{idx_c} [{cyc['hops']}-hop] {cyc['path']:26s} | Edge={cyc['edge_bps']:+7.2f}bps | "
                f"OptSize=${cyc['opt_in_usd']:8.2f} | Gross=${cyc['gross_profit_usd']:8.4f} | "
                f"Gas=${cyc['gas_usd']:6.4f} | Net=${cyc['net_profit_usd']:+8.4f} ({status})"
            )
            for leg in cyc["legs"]:
                print(
                    f"      -> [{leg['type']}] {leg['dex']:18s} ({leg['address'][:10]}.., fee={leg['fee_bps']}bps): "
                    f"{leg['in']} -> {leg['out']}"
                )

    top_spreads = analyze_top_spreads(snap, top_k=5)
    print("\n--- Top Direct 2-Pool Cross-DEX Spreads ---")
    for sp in top_spreads:
        print(
            f"  {sp['pair']:12s} | Buy {sp['buy_dex']:26s} -> Sell {sp['sell_dex']:26s} | "
            f"Gross={sp['gross_spread_bps']:6.2f}bps Fees={sp['total_fee_bps']:5.2f}bps "
            f"Net={sp['net_edge_bps']:+6.2f}bps (minTVL=${sp['min_tvl_usd']:,.0f})"
        )

    return {
        "chain": chain,
        "block_number": snap["block_number"],
        "timestamp_utc": snap["timestamp_utc"],
        "snapshot_path": snap_path,
        "num_tokens": len(tokens),
        "num_pools": len(cfmms),
        "active_v2": snap["stats"]["active_v2"],
        "active_v3": snap["stats"]["active_v3"],
        "gas_price_gwei": snap["gas_price_gwei"],
        "native_usd": snap["native_usd"],
        "full_p2_time_ms": round(res_full_p2.solve_time_ms, 2),
        "full_p2_gross_usd": round(res_full_p2.verified_profit_usd, 6),
        "full_p2_dual_usd": round(res_full_p2.dual_value, 6),
        "full_p2_min_flow_usd": round(min_psi_usd, 6),
        "full_p2_active_pools": len(res_full_p2.active_trades),
        "v2_p2_time_ms": round(res_v2_p2.solve_time_ms, 2),
        "v2_p1_time_ms": round(res_v2_p1.solve_time_ms, 2),
        "v2_speedup": round(v2_speedup, 2),
        "v2_p2_gross_usd": round(res_v2_p2.verified_profit_usd, 6),
        "v2_p1_gross_usd": round(res_v2_p1.verified_profit_usd, 6),
        "top_cycles": cycles,
        "top_spreads": top_spreads,
    }


if __name__ == "__main__":
    summary = []
    for ch in ["ethereum", "base", "bsc"]:
        try:
            summary.append(scan_chain(ch))
        except Exception as e:
            import traceback
            print(f"ERROR scanning {ch}: {e}")
            traceback.print_exc()

    os.makedirs("arb_scanner/snapshots", exist_ok=True)
    with open("arb_scanner/snapshots/latest_scan_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved summary to arb_scanner/snapshots/latest_scan_summary.json")
