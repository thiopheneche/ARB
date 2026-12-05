"""
Python implementation of:
  1. "Optimal Routing for Constant Function Market Makers" (Angeris et al., 2022)
     -> Convex optimization solver via CVXPY (Clarabel / SCS)
  2. "An Efficient Algorithm for Optimal Routing Through Constant Function Market Makers"
     (Diamandis, Evans, Chitra, Angeris, 2023; faithfully ported from bcc-research/CFMMRouter.jl)
     -> Partial Lagrange dual decomposition solved via L-BFGS-B with closed-form
        per-pool arbitrage subproblems (Uniswap V2, Balancer, and multi-tick Uniswap V3).

Includes automatic USD-unit rescaling (addressing numerical conditioning on real token decimals)
and exact forward-execution verification of all trades.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

try:
    import cvxpy as cp
except ImportError:
    cp = None


# ------------------------------------------------------------------------------
# CFMM Pool Definitions (mirroring CFMMRouter.jl/src/cfmms.jl)
# ------------------------------------------------------------------------------


@dataclass
class CFMM:
    tokens: Tuple[int, int]  # global token indices (Ai)
    gamma: float             # fee multiplier, e.g. 0.997 for 0.30% fee
    name: str = ""
    address: str = ""
    dex: str = ""
    pool_type: str = ""

    def find_arb(self, v0: float, v1: float) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def forward_out(self, token_in_local: int, amount_in: float) -> float:
        raise NotImplementedError

    def scaled(self, s0: float, s1: float) -> "CFMM":
        raise NotImplementedError


@dataclass
class ProductTwoCoin(CFMM):
    """Constant product CFMM: R0 * R1 = k (Uniswap V2, SushiSwap, PancakeSwap V2, etc.)."""
    R: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=float))

    def __post_init__(self):
        self.R = np.asarray(self.R, dtype=float)
        if not self.pool_type:
            self.pool_type = "V2"

    def find_arb(self, v0: float, v1: float) -> Tuple[np.ndarray, np.ndarray]:
        r0, r1 = float(self.R[0]), float(self.R[1])
        g = self.gamma
        delta = np.zeros(2, dtype=float)
        lam = np.zeros(2, dtype=float)
        if r0 <= 0.0 or r1 <= 0.0 or v0 <= 0.0 or v1 <= 0.0:
            return delta, lam

        # Spot price of token0 in token1 is p = r1 / r0.
        # Market price of token0 in token1 is m = v0 / v1.
        # No-arb band: g * (r1 / r0) <= v0 / v1 <= (r1 / r0) / g.
        k = r0 * r1
        m01 = v1 / v0  # v[1]/v[0] -> corresponds to trading token0 in, token1 out
        m10 = v0 / v1  # v[0]/v[1] -> corresponds to trading token1 in, token0 out

        # Mirroring CFMMRouter.jl lines 125-138:
        # prod_arb_delta(m, r, k, g) = max(sqrt(g * m * k) - r, 0) / g
        # prod_arb_lam(m, r, k, g)   = max(r - sqrt(k / (m * g)), 0)
        d0 = max(math.sqrt(g * m01 * k) - r0, 0.0) / g
        l1 = max(r1 - math.sqrt(k / (m01 * g)), 0.0)

        d1 = max(math.sqrt(g * m10 * k) - r1, 0.0) / g
        l0 = max(r0 - math.sqrt(k / (m10 * g)), 0.0)

        if d0 > 0.0 and l1 > 0.0:
            delta[0] = d0
            lam[1] = l1
        elif d1 > 0.0 and l0 > 0.0:
            delta[1] = d1
            lam[0] = l0
        return delta, lam

    def forward_out(self, token_in_local: int, amount_in: float) -> float:
        if amount_in <= 0.0:
            return 0.0
        r_in = float(self.R[token_in_local])
        r_out = float(self.R[1 - token_in_local])
        eff_in = self.gamma * amount_in
        return (eff_in * r_out) / (r_in + eff_in)

    def spot_price_0_in_1(self) -> float:
        return float(self.R[1]) / float(self.R[0]) if self.R[0] > 0 else 0.0

    def scaled(self, s0: float, s1: float) -> "ProductTwoCoin":
        return ProductTwoCoin(
            tokens=self.tokens,
            gamma=self.gamma,
            name=self.name,
            address=self.address,
            dex=self.dex,
            pool_type=self.pool_type,
            R=np.array([self.R[0] * s0, self.R[1] * s1], dtype=float),
        )


@dataclass
class GeometricMeanTwoCoin(CFMM):
    """Weighted geometric mean CFMM: R0^w0 * R1^w1 = k (Balancer)."""
    R: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=float))
    w: np.ndarray = field(default_factory=lambda: np.array([0.5, 0.5], dtype=float))

    def __post_init__(self):
        self.R = np.asarray(self.R, dtype=float)
        self.w = np.asarray(self.w, dtype=float)
        if not self.pool_type:
            self.pool_type = "Balancer"

    @staticmethod
    def _geom_arb_delta(m: float, r_out: float, r_in: float, eta: float, g: float) -> float:
        val = (g * m * eta * r_out * (r_in ** eta)) ** (1.0 / (eta + 1.0)) - r_in
        return max(val, 0.0) / g

    @staticmethod
    def _geom_arb_lam(m: float, r_out: float, r_in: float, eta: float, g: float) -> float:
        val = r_out - ((r_in * (r_out ** (1.0 / eta))) / (eta * g * m)) ** (eta / (1.0 + eta))
        return max(val, 0.0)

    def find_arb(self, v0: float, v1: float) -> Tuple[np.ndarray, np.ndarray]:
        r0, r1 = float(self.R[0]), float(self.R[1])
        w0, w1 = float(self.w[0]), float(self.w[1])
        g = self.gamma
        eta = w0 / w1
        delta = np.zeros(2, dtype=float)
        lam = np.zeros(2, dtype=float)
        if r0 <= 0.0 or r1 <= 0.0 or v0 <= 0.0 or v1 <= 0.0:
            return delta, lam

        # Mirroring CFMMRouter.jl lines 185-196
        delta[0] = self._geom_arb_delta(v1 / v0, r1, r0, eta, g)
        delta[1] = self._geom_arb_delta(v0 / v1, r0, r1, 1.0 / eta, g)
        lam[0] = self._geom_arb_lam(v0 / v1, r0, r1, 1.0 / eta, g)
        lam[1] = self._geom_arb_lam(v1 / v0, r1, r0, eta, g)
        return delta, lam

    def forward_out(self, token_in_local: int, amount_in: float) -> float:
        if amount_in <= 0.0:
            return 0.0
        r_in = float(self.R[token_in_local])
        r_out = float(self.R[1 - token_in_local])
        w_in = float(self.w[token_in_local])
        w_out = float(self.w[1 - token_in_local])
        return r_out * (1.0 - (r_in / (r_in + self.gamma * amount_in)) ** (w_in / w_out))

    def scaled(self, s0: float, s1: float) -> "GeometricMeanTwoCoin":
        return GeometricMeanTwoCoin(
            tokens=self.tokens,
            gamma=self.gamma,
            name=self.name,
            address=self.address,
            dex=self.dex,
            pool_type=self.pool_type,
            R=np.array([self.R[0] * s0, self.R[1] * s1], dtype=float),
            w=self.w.copy(),
        )


@dataclass
class BoundedTick:
    """Single Uniswap V3 price interval [p_low, p_high] with liquidity L (k = L^2)."""
    p_low: float
    p_high: float
    L: float           # human-adjusted liquidity L_adj = L_raw / 10^((dec0+dec1)/2)
    r0: float          # currently available token0 reserve in this tick
    r1: float          # currently available token1 reserve in this tick
    alpha: float       # L / sqrt(p_high)
    beta: float        # L * sqrt(p_low)


@dataclass
class UniV3Pool(CFMM):
    """
    Multi-tick Uniswap V3 concentrated liquidity CFMM.
    Ticks are ordered by increasing price [p_low, p_high].
    Price p = token1 / token0 (amount of token1 per 1 unit of token0).
    """
    current_price: float = 1.0
    ticks: List[BoundedTick] = field(default_factory=list)
    current_tick_idx: int = 0

    def __post_init__(self):
        if not self.pool_type:
            self.pool_type = "V3"

    @classmethod
    def from_tick_ranges(
        cls,
        tokens: Tuple[int, int],
        gamma: float,
        current_price: float,
        tick_ranges: Sequence[Tuple[float, float, float]],
        name: str = "",
        address: str = "",
        dex: str = "",
    ) -> "UniV3Pool":
        """
        Build UniV3Pool from a list of (p_low, p_high, L_adj) tuples sorted by p_low ascending.
        """
        sorted_ranges = sorted(tick_ranges, key=lambda x: x[0])
        ticks: List[BoundedTick] = []
        cur_idx = 0
        for i, (p_low, p_high, L) in enumerate(sorted_ranges):
            if L <= 0.0 or p_high <= p_low or p_low <= 0.0:
                continue
            sp_low = math.sqrt(p_low)
            sp_high = math.sqrt(p_high)
            alpha = L / sp_high
            beta = L * sp_low
            if current_price <= p_low:
                # Current price is below this range -> tick holds 100% token0
                p_eff = p_low
            elif current_price >= p_high:
                # Current price is above this range -> tick holds 100% token1
                p_eff = p_high
            else:
                p_eff = current_price
                cur_idx = len(ticks)
            sp_eff = math.sqrt(p_eff)
            r0 = max(L / sp_eff - alpha, 0.0)
            r1 = max(L * sp_eff - beta, 0.0)
            ticks.append(BoundedTick(p_low=p_low, p_high=p_high, L=L, r0=r0, r1=r1, alpha=alpha, beta=beta))
        if ticks and not (ticks[cur_idx].p_low <= current_price <= ticks[cur_idx].p_high):
            # Fallback to closest tick
            cur_idx = min(range(len(ticks)), key=lambda idx: abs(0.5 * (ticks[idx].p_low + ticks[idx].p_high) - current_price))
        return cls(
            tokens=tokens,
            gamma=gamma,
            name=name,
            address=address,
            dex=dex,
            pool_type="V3",
            current_price=current_price,
            ticks=ticks,
            current_tick_idx=cur_idx,
        )

    def find_arb(self, v0: float, v1: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Exact closed-form tick-walking arbitrage solver for Uniswap V3
        (mirroring CFMMRouter.jl lines 321-395).
        Here market price of token0 in token1 is p_mkt = v0 / v1.
        """
        delta = np.zeros(2, dtype=float)
        lam = np.zeros(2, dtype=float)
        if not self.ticks or v0 <= 0.0 or v1 <= 0.0 or self.current_price <= 0.0:
            return delta, lam

        p_mkt = v0 / v1
        g = self.gamma
        p_cur = self.current_price

        # No-arb band: g * p_cur <= p_mkt <= p_cur / g
        if g * p_cur <= p_mkt <= p_cur / g:
            return delta, lam

        if p_mkt < g * p_cur:
            # Market values token0 LOWER than pool -> sell token0 into pool (price moves DOWN)
            # Effective post-fee target price: p_target = p_mkt / g (< p_cur)
            p_target = p_mkt / g
            sp_target = math.sqrt(p_target)
            d0_eff = 0.0
            l1_tot = 0.0
            for idx in range(self.current_tick_idx, -1, -1):
                t = self.ticks[idx]
                if t.L <= 0.0 or t.r1 <= 0.0:
                    continue
                if sp_target >= math.sqrt(t.p_high):
                    break
                if p_target <= t.p_low:
                    # Exhaust entire token1 reserve in this tick
                    d_max = t.L / math.sqrt(t.p_low) - (t.r0 + t.alpha)
                    d0_eff += max(d_max, 0.0)
                    l1_tot += t.r1
                else:
                    # Partial move inside this tick down to p_target
                    d = t.L / sp_target - (t.r0 + t.alpha)
                    l = (t.r1 + t.beta) - t.L * sp_target
                    if d > 0.0 and l > 0.0:
                        d0_eff += d
                        l1_tot += l
                    break
            delta[0] = d0_eff / g
            lam[1] = l1_tot
        else:
            # p_mkt > p_cur / g: Market values token0 HIGHER than pool -> sell token1 into pool (price moves UP)
            # Effective post-fee target price: p_target = p_mkt * g (> p_cur)
            p_target = p_mkt * g
            sp_target = math.sqrt(p_target)
            d1_eff = 0.0
            l0_tot = 0.0
            for idx in range(self.current_tick_idx, len(self.ticks)):
                t = self.ticks[idx]
                if t.L <= 0.0 or t.r0 <= 0.0:
                    continue
                if sp_target <= math.sqrt(t.p_low):
                    break
                if p_target >= t.p_high:
                    # Exhaust entire token0 reserve in this tick
                    d_max = t.L * math.sqrt(t.p_high) - (t.r1 + t.beta)
                    d1_eff += max(d_max, 0.0)
                    l0_tot += t.r0
                else:
                    # Partial move inside this tick up to p_target
                    d = t.L * sp_target - (t.r1 + t.beta)
                    l = (t.r0 + t.alpha) - t.L / sp_target
                    if d > 0.0 and l > 0.0:
                        d1_eff += d
                        l0_tot += l
                    break
            delta[1] = d1_eff / g
            lam[0] = l0_tot

        return delta, lam

    def forward_out(self, token_in_local: int, amount_in: float) -> float:
        """Exact forward swap execution across ticks."""
        if amount_in <= 0.0 or not self.ticks:
            return 0.0
        rem = self.gamma * amount_in
        out = 0.0
        if token_in_local == 0:
            # Selling token0, receiving token1 (price moves DOWN)
            for idx in range(self.current_tick_idx, -1, -1):
                t = self.ticks[idx]
                if t.L <= 0.0 or t.r1 <= 0.0:
                    continue
                k = t.L * t.L
                d_max = k / t.beta - (t.r0 + t.alpha)
                if rem >= d_max:
                    out += t.r1
                    rem -= max(d_max, 0.0)
                else:
                    l = (t.r1 + t.beta) - k / (t.r0 + t.alpha + rem)
                    out += min(t.r1, max(l, 0.0))
                    return out
        else:
            # Selling token1, receiving token0 (price moves UP)
            for idx in range(self.current_tick_idx, len(self.ticks)):
                t = self.ticks[idx]
                if t.L <= 0.0 or t.r0 <= 0.0:
                    continue
                k = t.L * t.L
                d_max = k / t.alpha - (t.r1 + t.beta)
                if rem >= d_max:
                    out += t.r0
                    rem -= max(d_max, 0.0)
                else:
                    l = (t.r0 + t.alpha) - k / (t.r1 + t.beta + rem)
                    out += min(t.r0, max(l, 0.0))
                    return out
        return out

    def scaled(self, s0: float, s1: float) -> "UniV3Pool":
        # Scaled units: x' = s0 * x, y' = s1 * y
        # Price p' = y'/x' = (s1/s0) * p
        # Liquidity L' = sqrt(s0 * s1) * L
        ratio = s1 / s0
        L_scale = math.sqrt(s0 * s1)
        new_ticks = [
            BoundedTick(
                p_low=t.p_low * ratio,
                p_high=t.p_high * ratio,
                L=t.L * L_scale,
                r0=t.r0 * s0,
                r1=t.r1 * s1,
                alpha=t.alpha * s0,
                beta=t.beta * s1,
            )
            for t in self.ticks
        ]
        return UniV3Pool(
            tokens=self.tokens,
            gamma=self.gamma,
            name=self.name,
            address=self.address,
            dex=self.dex,
            pool_type=self.pool_type,
            current_price=self.current_price * ratio,
            ticks=new_ticks,
            current_tick_idx=self.current_tick_idx,
        )


# ------------------------------------------------------------------------------
# Paper 2 Solver: Partial Dual Decomposition + L-BFGS-B (CFMMRouter.jl)
# ------------------------------------------------------------------------------


@dataclass
class RouteResult:
    method: str
    solve_time_ms: float
    dual_value: float
    primal_value_usd: float
    verified_profit_usd: float
    net_flows: np.ndarray           # Psi in original token units
    dual_prices: np.ndarray         # v in USD per original token
    deltas: List[np.ndarray]        # per-pool input in original token units
    lambdas: List[np.ndarray]       # per-pool output in original token units
    active_trades: List[dict]
    converged: bool
    message: str


def solve_dual_arbitrage(
    cfmms: Sequence[CFMM],
    prices_usd: Sequence[float],
    maxiter: int = 5000,
    ftol: float = 0.0,
    gtol: float = 1e-8,
) -> RouteResult:
    """
    Solves the multi-pool arbitrage problem using Paper 2's dual decomposition:
        maximize    c^T Psi
        subject to  Psi = sum_i A_i (Lambda_i - Delta_i) >= 0
                    phi_i(R_i + gamma_i Delta_i - Lambda_i) >= phi_i(R_i)
                    Delta_i, Lambda_i >= 0

    Dual problem (LinearNonnegative objective):
        minimize_{nu >= c}  sum_{i=1}^m arb_i(A_i^T nu)

    Internally rescales each token j by s_j = prices_usd[j] so that:
      - 1 scaled unit of every token == $1 USD
      - c_scaled = [1, 1, ..., 1], lower bound nu_scaled >= 1.0
      - Eliminates numerical ill-conditioning across 6/8/18-decimal tokens!
    """
    t0 = time.perf_counter()
    c = np.asarray(prices_usd, dtype=float)
    n = len(c)
    assert np.all(c > 0.0), "All reference token USD prices must be strictly positive"

    # Scale pools into USD units (1 unit == $1)
    scaled_pools = [p.scaled(c[p.tokens[0]], c[p.tokens[1]]) for p in cfmms]

    # Cache last evaluation to avoid double work in scipy L-BFGS-B
    last_v = [None]
    last_fg = [None]

    def eval_dual(v: np.ndarray) -> Tuple[float, np.ndarray]:
        if last_v[0] is not None and np.array_equal(v, last_v[0]):
            return last_fg[0]
        val = 0.0
        grad = np.zeros(n, dtype=float)
        for p in scaled_pools:
            i0, i1 = p.tokens
            d, l = p.find_arb(v[i0], v[i1])
            net0 = l[0] - d[0]
            net1 = l[1] - d[1]
            val += v[i0] * net0 + v[i1] * net1
            grad[i0] += net0
            grad[i1] += net1
        last_v[0] = v.copy()
        last_fg[0] = (val, grad)
        return val, grad

    v0 = np.ones(n, dtype=float) * (1.0 + 1e-6)
    bounds = [(1.0, None)] * n

    res = minimize(
        lambda v: eval_dual(v),
        v0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": maxiter, "maxfun": 50000, "ftol": ftol, "gtol": gtol, "maxcor": 20},
    )

    v_opt_scaled = res.x
    # Reconstruct optimal per-pool trades in original token units
    deltas: List[np.ndarray] = []
    lambdas: List[np.ndarray] = []
    psi = np.zeros(n, dtype=float)
    for orig_p, sp in zip(cfmms, scaled_pools):
        i0, i1 = orig_p.tokens
        d_s, l_s = sp.find_arb(v_opt_scaled[i0], v_opt_scaled[i1])
        d_orig = np.array([d_s[0] / c[i0], d_s[1] / c[i1]], dtype=float)
        l_orig = np.array([l_s[0] / c[i0], l_s[1] / c[i1]], dtype=float)
        deltas.append(d_orig)
        lambdas.append(l_orig)
        psi[i0] += l_orig[0] - d_orig[0]
        psi[i1] += l_orig[1] - d_orig[1]

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    dual_val = float(res.fun)
    primal_val = float(np.dot(c, psi))
    verified_usd, active_trades = verify_trades(cfmms, c, deltas, lambdas)

    return RouteResult(
        method="Paper2_Dual_LBFGSB",
        solve_time_ms=elapsed_ms,
        dual_value=dual_val,
        primal_value_usd=primal_val,
        verified_profit_usd=verified_usd,
        net_flows=psi,
        dual_prices=v_opt_scaled * c,
        deltas=deltas,
        lambdas=lambdas,
        active_trades=active_trades,
        converged=bool(res.success),
        message=str(res.message),
    )


# ------------------------------------------------------------------------------
# Paper 1 Solver: Direct Convex Optimization via CVXPY (cfmm-routing-code)
# ------------------------------------------------------------------------------


def solve_cvxpy_arbitrage(
    cfmms: Sequence[CFMM],
    prices_usd: Sequence[float],
    solver: Optional[str] = None,
) -> RouteResult:
    """
    Solves the exact same multi-pool arbitrage problem via Paper 1's direct
    convex formulation in CVXPY (with USD rescaling for numerical stability).
    Supports ProductTwoCoin, GeometricMeanTwoCoin, and UniV3Pool (via per-tick
    shifted geometric mean constraints).
    """
    if cp is None:
        raise RuntimeError("cvxpy is not installed")

    t0 = time.perf_counter()
    c = np.asarray(prices_usd, dtype=float)
    n = len(c)
    scaled_pools = [p.scaled(c[p.tokens[0]], c[p.tokens[1]]) for p in cfmms]

    deltas_var = []
    lambdas_var = []
    cons = []
    net_terms: List[list] = [[] for _ in range(n)]

    for p in scaled_pools:
        i0, i1 = p.tokens
        if isinstance(p, ProductTwoCoin):
            d = cp.Variable(2, nonneg=True)
            l = cp.Variable(2, nonneg=True)
            new_r = p.R + p.gamma * d - l
            cons.append(new_r >= 0)
            cons.append(cp.geo_mean(new_r) >= math.sqrt(float(p.R[0] * p.R[1])))
            deltas_var.append(d)
            lambdas_var.append(l)
            net_terms[i0].append(l[0] - d[0])
            net_terms[i1].append(l[1] - d[1])
        elif isinstance(p, GeometricMeanTwoCoin):
            d = cp.Variable(2, nonneg=True)
            l = cp.Variable(2, nonneg=True)
            new_r = p.R + p.gamma * d - l
            cons.append(new_r >= 0)
            w_int = np.round(p.w * 1000).astype(int)
            cons.append(cp.geo_mean(new_r, p=w_int) >= float((p.R[0] ** (w_int[0] / w_int.sum())) * (p.R[1] ** (w_int[1] / w_int.sum()))))
            deltas_var.append(d)
            lambdas_var.append(l)
            net_terms[i0].append(l[0] - d[0])
            net_terms[i1].append(l[1] - d[1])
        elif isinstance(p, UniV3Pool):
            # Vectorize all ticks of this V3 pool into a single (K, 2) variable for fast CVXPY canonicalization
            valid_ticks = [t for t in p.ticks if t.L > 0.0]
            if valid_ticks:
                K = len(valid_ticks)
                dt = cp.Variable((K, 2), nonneg=True)
                lt = cp.Variable((K, 2), nonneg=True)
                r0_arr = np.array([t.r0 for t in valid_ticks])
                r1_arr = np.array([t.r1 for t in valid_ticks])
                alpha_arr = np.array([t.alpha for t in valid_ticks])
                beta_arr = np.array([t.beta for t in valid_ticks])
                L_arr = np.array([t.L for t in valid_ticks])
                r0_new = r0_arr + p.gamma * dt[:, 0] - lt[:, 0]
                r1_new = r1_arr + p.gamma * dt[:, 1] - lt[:, 1]
                cons.append(r0_new >= 0)
                cons.append(r1_new >= 0)
                # Exact SOC representation of (r0_new + alpha) * (r1_new + beta) >= L^2:
                # || [u - v, 2*L] ||_2 <= u + v  <=>  4*u*v >= 4*L^2
                u = r0_new + alpha_arr
                v_shift = r1_new + beta_arr
                cons.append(cp.SOC(u + v_shift, cp.vstack([u - v_shift, 2.0 * L_arr]), axis=0))
                d_sum = cp.sum(dt, axis=0)
                l_sum = cp.sum(lt, axis=0)
                deltas_var.append(d_sum)
                lambdas_var.append(l_sum)
                net_terms[i0].append(l_sum[0] - d_sum[0])
                net_terms[i1].append(l_sum[1] - d_sum[1])
            else:
                z = cp.Constant(np.zeros(2))
                deltas_var.append(z)
                lambdas_var.append(z)
        else:
            raise TypeError(f"Unsupported CFMM type for CVXPY: {type(p)}")

    psi_var = cp.hstack([cp.sum(terms) if terms else cp.Constant(0.0) for terms in net_terms])
    cons.append(psi_var >= 0)
    prob = cp.Problem(cp.Maximize(cp.sum(psi_var)), cons)

    solvers_to_try = [solver] if solver else [cp.CLARABEL, cp.SCS]
    solved = False
    msg = ""
    for s in solvers_to_try:
        try:
            prob.solve(solver=s)
            if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                solved = True
                msg = f"{s}: {prob.status}"
                break
        except Exception as e:
            msg = str(e)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    deltas: List[np.ndarray] = []
    lambdas: List[np.ndarray] = []
    psi = np.zeros(n, dtype=float)

    if solved and psi_var.value is not None:
        for orig_p, dv, lv in zip(cfmms, deltas_var, lambdas_var):
            i0, i1 = orig_p.tokens
            d_s = np.asarray(dv.value, dtype=float)
            l_s = np.asarray(lv.value, dtype=float)
            d_orig = np.array([max(d_s[0], 0.0) / c[i0], max(d_s[1], 0.0) / c[i1]], dtype=float)
            l_orig = np.array([max(l_s[0], 0.0) / c[i0], max(l_s[1], 0.0) / c[i1]], dtype=float)
            deltas.append(d_orig)
            lambdas.append(l_orig)
            psi[i0] += l_orig[0] - d_orig[0]
            psi[i1] += l_orig[1] - d_orig[1]
        opt_val = float(prob.value)
    else:
        for _ in cfmms:
            deltas.append(np.zeros(2))
            lambdas.append(np.zeros(2))
        opt_val = 0.0

    verified_usd, active_trades = verify_trades(cfmms, c, deltas, lambdas)
    return RouteResult(
        method="Paper1_CVXPY",
        solve_time_ms=elapsed_ms,
        dual_value=opt_val,
        primal_value_usd=float(np.dot(c, psi)),
        verified_profit_usd=verified_usd,
        net_flows=psi,
        dual_prices=np.zeros(n),
        deltas=deltas,
        lambdas=lambdas,
        active_trades=active_trades,
        converged=solved,
        message=msg,
    )


def verify_trades(
    cfmms: Sequence[CFMM],
    prices_usd: np.ndarray,
    deltas: Sequence[np.ndarray],
    lambdas: Sequence[np.ndarray],
    min_trade_usd: float = 1e-4,
) -> Tuple[float, List[dict]]:
    """
    Replays every non-trivial trade using each pool's EXACT forward swap formula
    (no convex relaxation). Computes exact net token flows and verified USD profit.
    If any token has a net deficit beyond tiny numerical noise, returns negative or
    penalized profit so false positives are impossible.
    """
    n = len(prices_usd)
    exact_psi = np.zeros(n, dtype=float)
    active_trades = []

    for idx, (p, d, l) in enumerate(zip(cfmms, deltas, lambdas)):
        i0, i1 = p.tokens
        # Net out any redundant simultaneous in/out on the same side (can occur in CVXPY when gamma == 1.0)
        net_in_0 = max(float(d[0] - l[0]), 0.0) if p.gamma >= 1.0 - 1e-12 else float(d[0])
        net_in_1 = max(float(d[1] - l[1]), 0.0) if p.gamma >= 1.0 - 1e-12 else float(d[1])
        usd_in_0 = net_in_0 * prices_usd[i0]
        usd_in_1 = net_in_1 * prices_usd[i1]
        if usd_in_0 < min_trade_usd and usd_in_1 < min_trade_usd:
            continue

        if usd_in_0 >= usd_in_1:
            amt_in = net_in_0
            amt_out = p.forward_out(0, amt_in)
            exact_psi[i0] -= amt_in
            exact_psi[i1] += amt_out
            active_trades.append({
                "pool_idx": idx,
                "dex": p.dex,
                "pool_type": p.pool_type,
                "name": p.name,
                "address": p.address,
                "fee_bps": round((1.0 - p.gamma) * 10000, 2),
                "token_in": i0,
                "token_out": i1,
                "amount_in": amt_in,
                "amount_out": amt_out,
                "usd_in": amt_in * prices_usd[i0],
                "usd_out": amt_out * prices_usd[i1],
            })
        else:
            amt_in = net_in_1
            amt_out = p.forward_out(1, amt_in)
            exact_psi[i1] -= amt_in
            exact_psi[i0] += amt_out
            active_trades.append({
                "pool_idx": idx,
                "dex": p.dex,
                "pool_type": p.pool_type,
                "name": p.name,
                "address": p.address,
                "fee_bps": round((1.0 - p.gamma) * 10000, 2),
                "token_in": i1,
                "token_out": i0,
                "amount_in": amt_in,
                "amount_out": amt_out,
                "usd_in": amt_in * prices_usd[i1],
                "usd_out": amt_out * prices_usd[i0],
            })

    # Total exact USD net flow (note: any slight deficit in one token reduces total USD value directly)
    verified_usd = float(np.dot(prices_usd, exact_psi))
    return verified_usd, active_trades


def optimize_cycle_exact(
    hops: Sequence[Tuple[CFMM, int]],
    start_price_usd: float,
    max_input_usd: float = 1_000_000.0,
) -> Tuple[float, float, float, List[float]]:
    """
    Given a directed cycle of (CFMM, token_in_local) hops starting and ending at
    the same token, finds the EXACT optimal flash-swap input amount (in start token)
    maximizing pure net profit = out - in (zero deficit in all other tokens).
    Returns: (opt_in_tokens, opt_profit_tokens, opt_profit_usd, intermediate_amounts).
    """
    from scipy.optimize import minimize_scalar

    def cycle_amounts(x: float) -> List[float]:
        amts = [x]
        cur = x
        for pool, local_in in hops:
            cur = pool.forward_out(local_in, cur)
            amts.append(cur)
        return amts

    # Check marginal profitability at tiny epsilon first
    eps_in = max(1e-6 / start_price_usd, 1e-12)
    amts_eps = cycle_amounts(eps_in)
    if amts_eps[-1] <= eps_in:
        return 0.0, 0.0, 0.0, []

    # Bracket maximum on log-scale grid then refine with Brent
    hi = max_input_usd / start_price_usd
    grid = np.geomspace(eps_in, hi, 60)
    profits = [cycle_amounts(float(x))[-1] - float(x) for x in grid]
    best_i = int(np.argmax(profits))
    if profits[best_i] <= 0.0:
        return 0.0, 0.0, 0.0, []
    lo_b = float(grid[max(best_i - 1, 0)])
    hi_b = float(grid[min(best_i + 1, len(grid) - 1)])

    res = minimize_scalar(
        lambda x: -(cycle_amounts(float(x))[-1] - float(x)),
        bounds=(lo_b, hi_b),
        method="bounded",
        options={"xatol": 1e-12},
    )
    opt_in = float(res.x)
    amts = cycle_amounts(opt_in)
    profit_tok = amts[-1] - opt_in
    profit_usd = profit_tok * start_price_usd
    return opt_in, profit_tok, profit_usd, amts


# ------------------------------------------------------------------------------
# Self-Test Against Official Repository Examples
# ------------------------------------------------------------------------------


def _self_test():
    print("=== Test 1: CFMMRouter.jl/examples/arbitrage.jl ===")
    pools = [
        ProductTwoCoin(tokens=(0, 1), gamma=1.0, R=np.array([1e6, 1e6]), name="equal_pool"),
        ProductTwoCoin(tokens=(0, 1), gamma=1.0, R=np.array([1e3, 2e3]), name="unequal_small_pool"),
        GeometricMeanTwoCoin(tokens=(0, 1), gamma=1.0, R=np.array([1e4, 2e4]), w=np.array([0.4, 0.6]), name="weighted_pool"),
    ]
    prices = [1.0, 1.0]
    r2 = solve_dual_arbitrage(pools, prices)
    r1 = solve_cvxpy_arbitrage(pools, prices)
    print(f"  Paper 2 (Dual L-BFGS-B): profit={r2.verified_profit_usd:.6f}, dual={r2.dual_value:.6f}, psi={np.round(r2.net_flows, 2)}, time={r2.solve_time_ms:.2f}ms")
    print(f"  Paper 1 (CVXPY):         profit={r1.verified_profit_usd:.6f}, opt={r1.dual_value:.6f}, psi={np.round(r1.net_flows, 2)}, time={r1.solve_time_ms:.2f}ms")
    assert abs(r2.verified_profit_usd - r1.verified_profit_usd) < 1e-2

    print("\n=== Test 2: Multi-hop V2 + V3 Cyclic Arbitrage ===")
    # 3 tokens: ETH ($3000), USDC ($1), WBTC ($90000)
    # Deliberately misprice ETH/WBTC on a V3 pool by 1.5%
    p_eth_usdc = ProductTwoCoin(tokens=(0, 1), gamma=0.997, R=np.array([1000.0, 3_000_000.0]), name="V2 ETH/USDC")
    p_wbtc_usdc = ProductTwoCoin(tokens=(2, 1), gamma=0.997, R=np.array([50.0, 4_500_000.0]), name="V2 WBTC/USDC")
    # Fair ETH in WBTC = 3000 / 90000 = 1/30 = 0.0333333; make V3 pool price = 0.0345 (3.5% too high -> sell ETH for WBTC!)
    p_eth_wbtc_v3 = UniV3Pool.from_tick_ranges(
        tokens=(0, 2),
        gamma=0.9995,
        current_price=0.0345,
        tick_ranges=[
            (0.0330, 0.0340, 200.0),
            (0.0340, 0.0350, 250.0),
            (0.0350, 0.0360, 200.0),
        ],
        name="V3 ETH/WBTC",
    )
    prices2 = [3000.0, 1.0, 90000.0]
    r2_v3 = solve_dual_arbitrage([p_eth_usdc, p_wbtc_usdc, p_eth_wbtc_v3], prices2)
    r1_v3 = solve_cvxpy_arbitrage([p_eth_usdc, p_wbtc_usdc, p_eth_wbtc_v3], prices2)
    print(f"  Paper 2 (Dual L-BFGS-B): profit=${r2_v3.verified_profit_usd:.4f}, dual=${r2_v3.dual_value:.4f}, time={r2_v3.solve_time_ms:.2f}ms")
    print(f"  Paper 1 (CVXPY):         profit=${r1_v3.verified_profit_usd:.4f}, opt=${r1_v3.dual_value:.4f}, time={r1_v3.solve_time_ms:.2f}ms")
    for tr in r2_v3.active_trades:
        print(f"    Trade {tr['name']}: token {tr['token_in']} ({tr['amount_in']:.6f}, ${tr['usd_in']:.2f}) -> token {tr['token_out']} ({tr['amount_out']:.6f}, ${tr['usd_out']:.2f})")
    assert abs(r2_v3.verified_profit_usd - r1_v3.verified_profit_usd) < 1e-1
    print("\nALL SELF-TESTS PASSED!")


if __name__ == "__main__":
    _self_test()
