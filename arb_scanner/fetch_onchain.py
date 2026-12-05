"""
Live on-chain DEX pool state fetcher (Ethereum Mainnet, Base, BSC).

Key design choices for rigorous arbitrage analysis:
  1. Single-block consistency: queries eth_blockNumber once per chain, then pins
     EVERY eth_call (getReserves, slot0, liquidity, ticks) to that exact block tag
     so all pools reflect the exact same on-chain state (no stale-quote illusions).
  2. Multi-DEX & Multi-Protocol coverage:
     - Constant Product V2 pools (Uniswap V2, SushiSwap V2, PancakeSwap V2, ShibaSwap,
       BaseSwap, Biswap) via exact factory getPair(tokenA, tokenB).
     - Multi-tick Concentrated Liquidity V3 pools (Uniswap V3, PancakeSwap V3,
       SushiSwap V3) via factory getPool(tokenA, tokenB, fee), fetching exact
       slot0, liquidity, tickSpacing, and +/-5 adjacent tick boundaries via ticks(int24).
  3. Zero-tax verified tokens only (to avoid honeypot / transfer-tax false positives).
  4. Real-time gas price (eth_gasPrice) and USD pricing derived from on-chain stablecoin
     pools so gas costs can be evaluated accurately.
"""

from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import requests

# Standard EVM 4-byte selectors
SEL_GET_PAIR = "0xe6a43905"        # getPair(address,address)
SEL_GET_POOL_V3 = "0x1698ee82"     # getPool(address,address,uint24)
SEL_GET_RESERVES = "0x0902f1ac"    # getReserves()
SEL_TOKEN0 = "0x0dfe1681"          # token0()
SEL_TOKEN1 = "0xd21220a7"          # token1()
SEL_FEE = "0xddca3f43"             # fee()
SEL_SLOT0 = "0x3850c7bd"           # slot0()
SEL_LIQUIDITY = "0x1a686502"       # liquidity()
SEL_TICK_SPACING = "0xd0c93a7c"    # tickSpacing()
SEL_TICKS = "0xf30dba93"           # ticks(int24)
SEL_SWAP_FEE = "0x54cf2aeb"        # Biswap swapFee()
SEL_TRY_AGGREGATE = "0xbce38bd7"   # Multicall3 tryAggregate(bool,(address,bytes)[])
MULTICALL3_ADDR = "0xcA11bde05977b3631167028862bE2a173976CA11"

ZERO_ADDR = "0x0000000000000000000000000000000000000000"


# Curated zero-tax, actively traded hub & mid-cap tokens per chain
CHAIN_CONFIGS = {
    "ethereum": {
        "rpc_url": "https://ethereum-rpc.publicnode.com",
        "native_symbol": "WETH",
        "stable_symbols": ["USDC", "USDT", "DAI"],
        "tokens": {
            "WETH":  ("0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2", 18),
            "USDC":  ("0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48", 6),
            "USDT":  ("0xdAC17F958D2ee523a2206206994597C13D831ec7", 6),
            "DAI":   ("0x6B175474E89094C44Da98b954EedeAC495271d0F", 18),
            "WBTC":  ("0x2260FAC5E5542a773Aa44fBCfeDf7C193bc2C599", 8),
            "LINK":  ("0x514910771AF9Ca656af840dff83E8264EcF986CA", 18),
            "UNI":   ("0x1f9840a85d5aF5bf1D1762F925BDADdC4201F984", 18),
            "AAVE":  ("0x7Fc66500c84A76Ad7e9c93437bFc5Ac33E2DDaE9", 18),
            "PEPE":  ("0x6982508145454Ce325dDbE47a25d4ec3d2311933", 18),
            "SHIB":  ("0x95aD61b0a150d79219dCF64E1E6Cc01f0B64C4cE", 18),
            "LDO":   ("0x5A98FcBEA516Cf06857215779Fd812CA3beF1B32", 18),
            "CRV":   ("0xD533a949740bb3306d119CC777fa900bA034cd52", 18),
            "COMP":  ("0xc00e94Cb662C3520282E6f5717214004A7f26888", 18),
            "SUSHI": ("0x6B3595068778DD592e39A122f4f5a5cF09C90fE2", 18),
            "wstETH":("0x7f39C581F595B53c5cb19bD0b3f8dA6c935E2Ca0", 18),
            "cbBTC": ("0xcbB7C0000aB88B473b1f5aFd9ef808440eed33Bf", 8),
        },
        "v2_factories": [
            ("UniswapV2",   "0x5C69bEe701ef814a2B6a3EDD4B1652CB9cc5aA6f", 0.9970),
            ("SushiSwapV2", "0xC0AEe478e3658e2610c5F7A4A2E1777cE9e4f2Ac", 0.9970),
            ("ShibaSwap",   "0x115934131916C8b277DD010Ee02de363c09d037c", 0.9970),
            ("PancakeV2",   "0x1097053Fd2ea711dad45caCcc45EfF7548fCB362", 0.9975),
        ],
        "v3_factories": [
            ("UniswapV3",   "0x1F98431c8aD98523631AE4a59f267346ea31F984", [100, 500, 3000, 10000]),
            ("SushiSwapV3", "0xbACEB8eC6b9355Dfc0269C18bac9d6E2Bdc29C4F", [100, 500, 3000, 10000]),
            ("PancakeV3",   "0x0BFbCF9fa4f9C56B0F40a671Ad40E0805A091865", [100, 500, 2500, 10000]),
        ],
    },
    "base": {
        "rpc_url": "https://base-rpc.publicnode.com",
        "native_symbol": "WETH",
        "stable_symbols": ["USDC", "USDbC", "DAI"],
        "tokens": {
            "WETH":    ("0x4200000000000000000000000000000000000006", 18),
            "USDC":    ("0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913", 6),
            "USDbC":   ("0xd9aAEc86B65D86f6A7B5B1b0c42FFA531710b6CA", 6),
            "DAI":     ("0x50c5725949A6F0c72E6C4a641F24049A917DB0Cb", 18),
            "cbBTC":   ("0xcbB7C0000aB88B473b1f5aFd9ef808440eed33Bf", 8),
            "cbETH":   ("0x2Ae3F1Ec7F1F5012CFEab0185bfc7aa3cf0DEc22", 18),
            "wstETH":  ("0xc1CBa3fCea344f92D9239c08C0568f6F2F0ee452", 18),
            "AERO":    ("0x940181a94A35A4569E4529A3CDfB74e38FD98631", 18),
            "VIRTUAL": ("0x0b3e328455c4059EEb9e3f84b5543F74E24e7E1b", 18),
            "BRETT":   ("0x532f27101965dd16442E59d40670FaF5eBB142E4", 18),
            "DEGEN":   ("0x4ed4E862860beD51a9570b96d89aF5E1B0Efefed", 18),
            "TOSHI":   ("0xAC1Bd2486aAf3B5C0fc3Fd868558b082a531B2B4", 18),
            "WELL":    ("0xA88594D404727625A9437C3f886C7643872296AE", 18),
        },
        "v2_factories": [
            ("UniswapV2",   "0x8909Dc15e40173Ff4699343b6eB8132c65e18eC6", 0.9970),
            ("SushiSwapV2", "0x71524B4f93c58fcbF659783284E38825f0622859", 0.9970),
            ("PancakeV2",   "0x02a84c1b3BBD7401a5f7fa98a384EBC70bB5749E", 0.9975),
            ("BaseSwapV2",  "0xFDa619b6d20975be80A10332cD39b9a4b0FAa8BB", 0.9975),
        ],
        "v3_factories": [
            ("UniswapV3",   "0x33128a8fC17869897dcE68Ed026d694621f6FDfD", [100, 500, 3000, 10000]),
            ("PancakeV3",   "0x0BFbCF9fa4f9C56B0F40a671Ad40E0805A091865", [100, 500, 2500, 10000]),
            ("SushiSwapV3", "0xc35DADB65012eC5796536bD9864eD8773aBc74C4", [100, 500, 3000, 10000]),
        ],
    },
    "bsc": {
        "rpc_url": "https://bsc-rpc.publicnode.com",
        "native_symbol": "WBNB",
        "stable_symbols": ["USDT", "USDC", "FDUSD"],
        "tokens": {
            "WBNB":  ("0xbb4CdB9CBd36B01bD1cBaEBF2De08d9173bc095c", 18),
            "USDT":  ("0x55d398326f99059fF775485246999027B3197955", 18),
            "USDC":  ("0x8AC76a51cc950d9822D68b83fE1Ad97B32Cd580d", 18),
            "FDUSD": ("0xc5f0f7b66764F6ec8C8Dff7BA683102295E16409", 18),
            "ETH":   ("0x2170Ed0880ac9A755fd29B2688956BD959F933F8", 18),
            "BTCB":  ("0x7130d2A12B9BCbFAe4f2634d864A1Ee1Ce3Ead9c", 18),
            "CAKE":  ("0x0E09FaBB73Bd3Ade0a17ECC321fD13a19e81cE82", 18),
            "XRP":   ("0x1D2F0da169ceB9fC7B3144628dB156f3F6c60dBE", 18),
            "DOGE":  ("0xbA2aE424d960c26247Dd6c32edC70B295c744C43", 8),
            "SOL":   ("0x570A5D26f7765Ecb712C0924E4De545B89fD43dF", 18),
            "ADA":   ("0x3EE2200Efb3400fAbB9AacF31297cBdD1d435D47", 18),
            "LINK":  ("0xF8A0BF9cF54Bb92F17374d9e9A321E6a111a51bD", 18),
            "UNI":   ("0xBf5140A22578168FD562DCcF235E5D43A02ce9B1", 18),
        },
        "v2_factories": [
            ("PancakeV2",   "0xcA143Ce32Fe78f1f7019d7d551a6402fC5350c73", 0.9975),
            ("UniswapV2",   "0x8909Dc15e40173Ff4699343b6eB8132c65e18eC6", 0.9970),
            ("BiswapV2",    "0x858E3312ed3A876947EA49d572A7C42DE08af7EE", 0.9980),
            ("SushiSwapV2", "0xc35DADB65012eC5796536bD9864eD8773aBc74C4", 0.9970),
            ("ApeSwapV2",   "0x0841BD0B734E4F5853f0dD8d7Ea041c241fb0Da6", 0.9980),
        ],
        "v3_factories": [
            ("PancakeV3",   "0x0BFbCF9fa4f9C56B0F40a671Ad40E0805A091865", [100, 500, 2500, 10000]),
            ("UniswapV3",   "0xdB1d10011AD0Ff90774D0C6Bb92e5C5c8b4461F7", [100, 500, 3000, 10000]),
        ],
    },
    "arbitrum": {
        "rpc_url": "https://arbitrum-one-rpc.publicnode.com",
        "native_symbol": "WETH",
        "stable_symbols": ["USDC", "USDT", "DAI"],
        "tokens": {
            "WETH":   ("0x82aF49447D8a07e3bd95BD0d56f35241523fBab1", 18),
            "USDC":   ("0xaf88d065e77c8cC2239327C5EDb3A432268e5831", 6),
            "USDT":   ("0xFd086bC7CD5C481DCC9C85ebE478A1C0b69FCbb9", 6),
            "DAI":    ("0xDA10009cBd5D07dd0CeCc66161FC93D7c9000da1", 18),
            "WBTC":   ("0x2f2a2543B76A4166549F7aaB2e75Bef0aefC5B0f", 8),
            "wstETH": ("0x5979D7b546E38E414F7E9822514be443A4800529", 18),
            "LINK":   ("0xf97f4df75117a78c1A5a0DBb814Af92458539FB4", 18),
            "UNI":    ("0xFa7F8980b0f1E64A2062791cc3b0871572f1F7f0", 18),
        },
        "v2_factories": [
            ("UniswapV2",   "0xf1D7CC64Fb4452F05c498126312eBE29f30Fbcf9", 0.9970),
            ("SushiSwapV2", "0xc35DADB65012eC5796536bD9864eD8773aBc74C4", 0.9970),
        ],
        "v3_factories": [
            ("UniswapV3",   "0x1F98431c8aD98523631AE4a59f267346ea31F984", [100, 500, 3000, 10000]),
            ("SushiSwapV3", "0x1af415a1EbA07a4986a52B6f2e7dE7003D82231e", [100, 500, 3000, 10000]),
            ("PancakeV3",   "0x0BFbCF9fa4f9C56B0F40a671Ad40E0805A091865", [100, 500, 2500, 10000]),
        ],
    },
    "optimism": {
        "rpc_url": "https://optimism-rpc.publicnode.com",
        "native_symbol": "WETH",
        "stable_symbols": ["USDC", "USDT", "DAI"],
        "tokens": {
            "WETH":   ("0x4200000000000000000000000000000000000006", 18),
            "USDC":   ("0x0b2C639c533813f4Aa9D7837CAf62653d097Ff85", 6),
            "USDT":   ("0x94b008aA00579c1307B0EF2c499aD98a8ce58e58", 6),
            "DAI":    ("0xDA10009cBd5D07dd0CeCc66161FC93D7c9000da1", 18),
            "WBTC":   ("0x68f180fcCe6836688e9084f035309E29Bf0A2095", 8),
            "wstETH": ("0x1F32b1c2345538c0c6f582fCB022739c4A194Ebb", 18),
            "LINK":   ("0x350a791Bfc2C21F9Ed5d10980Dad2e2638ffa7f6", 18),
            "UNI":    ("0x6fd9d7AD17242c41f7131d257212c54A0e816691", 18),
        },
        "v2_factories": [
            ("UniswapV2",   "0x0c3c1c532F1e39EdF36BE9Fe0bE1410313E074Bf", 0.9970),
        ],
        "v3_factories": [
            ("UniswapV3",   "0x1F98431c8aD98523631AE4a59f267346ea31F984", [100, 500, 3000, 10000]),
            ("SushiSwapV3", "0xFbc12984689e5f15626Bad03Ad60160Fe98B303C", [100, 500, 3000, 10000]),
        ],
    },
}


# ------------------------------------------------------------------------------
# Low-level ABI Encoding / Decoding & Batch JSON-RPC
# ------------------------------------------------------------------------------


def pad_addr(addr: str) -> str:
    return addr.lower().replace("0x", "").rjust(64, "0")


def pad_uint(val: int) -> str:
    return hex(val)[2:].rjust(64, "0")


def pad_int24(val: int) -> str:
    if val < 0:
        val = (1 << 256) + val
    return hex(val)[2:].rjust(64, "0")


def decode_addr(hex_str: str) -> Optional[str]:
    if not hex_str or hex_str == "0x" or len(hex_str) < 66:
        return None
    addr = "0x" + hex_str[-40:].lower()
    if addr == ZERO_ADDR:
        return None
    return addr


def decode_uint(word_hex: str) -> int:
    return int(word_hex, 16)


def decode_int(word_hex: str, bits: int = 256) -> int:
    v = int(word_hex, 16)
    if v >= (1 << (bits - 1)):
        v -= (1 << bits)
    return v


def split_words(hex_str: str) -> List[str]:
    if not hex_str or not hex_str.startswith("0x"):
        return []
    body = hex_str[2:]
    return [body[i:i + 64] for i in range(0, len(body), 64)]


def encode_try_aggregate(calls: List[Tuple[str, str]]) -> str:
    """ABI-encode Multicall3.tryAggregate(false, (address target, bytes callData)[])"""
    n = len(calls)
    # Header: requireSuccess=0, offset to array=0x40
    parts = [SEL_TRY_AGGREGATE, pad_uint(0), pad_uint(0x40), pad_uint(n)]
    # Encode each tuple first to compute exact relative byte offsets
    encoded_tuples = []
    for target, data_hex in calls:
        raw_hex = data_hex[2:] if data_hex.startswith("0x") else data_hex
        byte_len = len(raw_hex) // 2
        padded_len = ((byte_len + 31) // 32) * 32
        padded_data = raw_hex.ljust(padded_len * 2, "0")
        tup = pad_addr(target) + pad_uint(0x40) + pad_uint(byte_len) + padded_data
        encoded_tuples.append(tup)

    # Offset table (n words = 32*n bytes), relative to start of offset table
    cur_offset = 32 * n
    offsets = []
    for tup in encoded_tuples:
        offsets.append(pad_uint(cur_offset))
        cur_offset += len(tup) // 2
    parts.extend(offsets)
    parts.extend(encoded_tuples)
    return "".join(parts)


def decode_try_aggregate(hex_str: str) -> List[Optional[str]]:
    """ABI-decode Multicall3.tryAggregate returnData: (bool success, bytes returnData)[]"""
    if not hex_str or not hex_str.startswith("0x") or len(hex_str) < 130:
        return []
    body = hex_str[2:]
    arr_offset = int(body[0:64], 16) * 2
    n = int(body[arr_offset:arr_offset + 64], 16)
    base = arr_offset + 64
    out: List[Optional[str]] = []
    for i in range(n):
        rel_off = int(body[base + i * 64:base + (i + 1) * 64], 16) * 2
        tup_pos = base + rel_off
        success = int(body[tup_pos:tup_pos + 64], 16)
        data_rel = int(body[tup_pos + 64:tup_pos + 128], 16) * 2
        data_pos = tup_pos + data_rel
        data_len = int(body[data_pos:data_pos + 64], 16)
        if success and data_len > 0:
            raw = body[data_pos + 64:data_pos + 64 + data_len * 2]
            out.append("0x" + raw)
        else:
            out.append(None)
    return out


def rpc_single(rpc_url: str, method: str, params: list, timeout: int = 15) -> Optional[str]:
    for attempt in range(3):
        try:
            r = requests.post(
                rpc_url,
                json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
                timeout=timeout,
            )
            if r.status_code == 200:
                d = r.json()
                if "result" in d:
                    return d["result"]
        except Exception:
            pass
        time.sleep(0.25 * (attempt + 1))
    return None


def multicall3_batch(
    rpc_url: str,
    calls: List[Tuple[str, str]],
    block_tag: str,
    chunk_size: int = 250,
    timeout: int = 20,
) -> List[Optional[str]]:
    """Execute hundreds of eth_calls in minimal Multicall3 tryAggregate RPC calls."""
    if not calls:
        return []

    chunks = [(i, calls[i:i + chunk_size]) for i in range(0, len(calls), chunk_size)]
    results: List[Optional[str]] = [None] * len(calls)

    def run_chunk(item):
        start, sub_calls = item
        calldata = encode_try_aggregate(sub_calls)
        raw = rpc_single(
            rpc_url,
            "eth_call",
            [{"to": MULTICALL3_ADDR, "data": calldata}, block_tag],
            timeout=timeout,
        )
        if raw:
            decoded = decode_try_aggregate(raw)
            if len(decoded) == len(sub_calls):
                results[start:start + len(sub_calls)] = decoded

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(run_chunk, chunks))

    return results


# ------------------------------------------------------------------------------
# Main Chain Snapshot Fetcher
# ------------------------------------------------------------------------------


def fetch_chain_snapshot(
    chain: str,
    min_liquidity_usd: float = 2000.0,
    v3_tick_window: int = 4,
) -> dict:
    """
    Fetches an exact single-block snapshot of all active V2 & V3 pools among
    the configured tokens on `chain` using Multicall3 atomic batching.
    """
    cfg = CHAIN_CONFIGS[chain]
    rpc_url = cfg["rpc_url"]
    tokens_dict: Dict[str, Tuple[str, int]] = cfg["tokens"]
    sym_list = list(tokens_dict.keys())
    addr_to_sym = {addr.lower(): sym for sym, (addr, _) in tokens_dict.items()}
    sym_to_dec = {sym: dec for sym, (_, dec) in tokens_dict.items()}

    # Phase A: Discover all deployed V2 and V3 pool addresses (immutable, so "latest" is exact)
    pair_list = []
    for i in range(len(sym_list)):
        for j in range(i + 1, len(sym_list)):
            pair_list.append((sym_list[i], sym_list[j]))

    disc_calls: List[Tuple[str, str]] = []
    disc_meta = []

    for dex_name, factory, default_gamma in cfg["v2_factories"]:
        for sa, sb in pair_list:
            aa = tokens_dict[sa][0]
            ab = tokens_dict[sb][0]
            data = SEL_GET_PAIR + pad_addr(aa) + pad_addr(ab)
            disc_calls.append((factory, data))
            disc_meta.append(("V2", dex_name, default_gamma, sa, sb, 0))

    for dex_name, factory, fee_tiers in cfg["v3_factories"]:
        for fee_ppm in fee_tiers:
            for sa, sb in pair_list:
                aa = tokens_dict[sa][0]
                ab = tokens_dict[sb][0]
                data = SEL_GET_POOL_V3 + pad_addr(aa) + pad_addr(ab) + pad_uint(fee_ppm)
                disc_calls.append((factory, data))
                disc_meta.append(("V3", dex_name, 1.0 - fee_ppm / 1_000_000.0, sa, sb, fee_ppm))

    disc_res = multicall3_batch(rpc_url, disc_calls, "latest", chunk_size=300)

    found_v2 = []
    found_v3 = []
    seen_addrs = set()
    for meta, raw in zip(disc_meta, disc_res):
        pool_addr = decode_addr(raw)
        if not pool_addr or pool_addr in seen_addrs:
            continue
        seen_addrs.add(pool_addr)
        kind, dex_name, gamma, sa, sb, fee_ppm = meta
        if kind == "V2":
            found_v2.append((pool_addr, dex_name, gamma, sa, sb))
        else:
            found_v3.append((pool_addr, dex_name, gamma, sa, sb, fee_ppm))

    # Phase B: Pin a fresh block number right before fetching all mutable pool states!
    block_hex = rpc_single(rpc_url, "eth_blockNumber", [])
    gas_hex = rpc_single(rpc_url, "eth_gasPrice", [])
    if not block_hex:
        raise RuntimeError(f"Failed to fetch block number for {chain}")
    block_num = int(block_hex, 16)
    gas_price_wei = int(gas_hex, 16) if gas_hex else 0
    block_tag = hex(block_num)

    # Step 3: Fetch exact state (token0, token1, reserves / slot0+liquidity+tickSpacing) at pinned block
    state_calls: List[Tuple[str, str]] = []
    v2_slices = []
    for pool_addr, dex_name, gamma, sa, sb in found_v2:
        start = len(state_calls)
        state_calls.append((pool_addr, SEL_TOKEN0))
        state_calls.append((pool_addr, SEL_TOKEN1))
        state_calls.append((pool_addr, SEL_GET_RESERVES))
        has_swap_fee = (dex_name == "BiswapV2")
        if has_swap_fee:
            state_calls.append((pool_addr, SEL_SWAP_FEE))
        v2_slices.append((start, has_swap_fee))

    v3_slices = []
    for pool_addr, dex_name, gamma, sa, sb, fee_ppm in found_v3:
        start = len(state_calls)
        state_calls.append((pool_addr, SEL_TOKEN0))
        state_calls.append((pool_addr, SEL_TOKEN1))
        state_calls.append((pool_addr, SEL_SLOT0))
        state_calls.append((pool_addr, SEL_LIQUIDITY))
        state_calls.append((pool_addr, SEL_TICK_SPACING))
        v3_slices.append(start)

    state_res = multicall3_batch(rpc_url, state_calls, block_tag, chunk_size=250)

    raw_v2_pools = []
    for (pool_addr, dex_name, gamma, sa, sb), (start, has_swap_fee) in zip(found_v2, v2_slices):
        t0 = decode_addr(state_res[start])
        t1 = decode_addr(state_res[start + 1])
        res_words = split_words(state_res[start + 2])
        if not t0 or not t1 or len(res_words) < 2:
            continue
        if t0 not in addr_to_sym or t1 not in addr_to_sym:
            continue
        s0, s1 = addr_to_sym[t0], addr_to_sym[t1]
        r0_raw = decode_uint(res_words[0])
        r1_raw = decode_uint(res_words[1])
        if r0_raw == 0 or r1_raw == 0:
            continue
        r0 = r0_raw / (10 ** sym_to_dec[s0])
        r1 = r1_raw / (10 ** sym_to_dec[s1])
        eff_gamma = gamma
        if has_swap_fee and state_res[start + 3]:
            fw = split_words(state_res[start + 3])
            if fw:
                sf = decode_uint(fw[0])
                # Biswap swapFee is in parts per 1000 (e.g., 1 = 0.1%, 2 = 0.2%)
                if 0 < sf <= 50:
                    eff_gamma = 1.0 - sf / 1000.0
        raw_v2_pools.append({
            "pool_type": "V2",
            "dex": dex_name,
            "address": pool_addr,
            "token0": s0,
            "token1": s1,
            "gamma": eff_gamma,
            "reserve0": r0,
            "reserve1": r1,
            "spot_price_0_in_1": r1 / r0,
        })

    # Parse V3 pools with nonzero liquidity
    active_v3_candidates = []
    for (pool_addr, dex_name, gamma, sa, sb, fee_ppm), start in zip(found_v3, v3_slices):
        t0 = decode_addr(state_res[start])
        t1 = decode_addr(state_res[start + 1])
        slot0_w = split_words(state_res[start + 2])
        liq_w = split_words(state_res[start + 3])
        ts_w = split_words(state_res[start + 4])
        if not t0 or not t1 or len(slot0_w) < 2 or not liq_w or not ts_w:
            continue
        if t0 not in addr_to_sym or t1 not in addr_to_sym:
            continue
        sqrt_p_x96 = decode_uint(slot0_w[0])
        cur_tick = decode_int(slot0_w[1], 256)
        liq_raw = decode_uint(liq_w[0])
        tick_spacing = decode_int(ts_w[0], 256)
        if sqrt_p_x96 == 0 or liq_raw == 0 or tick_spacing <= 0 or abs(cur_tick) > 400000:
            continue
        s0, s1 = addr_to_sym[t0], addr_to_sym[t1]
        active_v3_candidates.append({
            "pool_type": "V3",
            "dex": f"{dex_name}_{fee_ppm//100}bps",
            "address": pool_addr,
            "token0": s0,
            "token1": s1,
            "gamma": gamma,
            "fee_ppm": fee_ppm,
            "sqrt_p_x96": sqrt_p_x96,
            "cur_tick": cur_tick,
            "liq_raw": liq_raw,
            "tick_spacing": tick_spacing,
        })

    # Step 4: Fetch adjacent tick boundaries (ticks(int24)) for all active V3 pools in one batch
    tick_calls: List[Tuple[str, str]] = []
    tick_slices = []
    for p in active_v3_candidates:
        ts = p["tick_spacing"]
        base_tick = (p["cur_tick"] // ts) * ts
        boundaries = [base_tick + k * ts for k in range(-v3_tick_window, v3_tick_window + 2)]
        start = len(tick_calls)
        for tb in boundaries:
            tick_calls.append((p["address"], SEL_TICKS + pad_int24(tb)))
        tick_slices.append((start, base_tick, boundaries))

    tick_res = multicall3_batch(rpc_url, tick_calls, block_tag, chunk_size=250)

    raw_v3_pools = []
    for p, (start, base_tick, boundaries) in zip(active_v3_candidates, tick_slices):
        d0 = sym_to_dec[p["token0"]]
        d1 = sym_to_dec[p["token1"]]
        dec_scale = 10.0 ** (d0 - d1)
        L_scale = 10.0 ** ((d0 + d1) / 2.0)

        p_raw = (p["sqrt_p_x96"] / (2.0 ** 96)) ** 2
        cur_price = p_raw * dec_scale
        if cur_price <= 0 or not math.isfinite(cur_price):
            continue

        # Parse liquidityNet at each tick boundary
        liq_nets = {}
        for idx_b, tb in enumerate(boundaries):
            tw = split_words(tick_res[start + idx_b])
            if len(tw) >= 2:
                liq_nets[tb] = decode_int(tw[1], 256)
            else:
                liq_nets[tb] = 0

        # Reconstruct liquidity across intervals [boundaries[k], boundaries[k+1]]
        # Index of active interval [base_tick, base_tick + ts] is `v3_tick_window`
        n_intervals = len(boundaries) - 1
        interval_L = [0] * n_intervals
        interval_L[v3_tick_window] = p["liq_raw"]

        # Walk upward (price increasing)
        cur_L = p["liq_raw"]
        for k in range(v3_tick_window + 1, n_intervals):
            cur_L += liq_nets.get(boundaries[k], 0)
            interval_L[k] = max(cur_L, 0)

        # Walk downward (price decreasing)
        cur_L = p["liq_raw"]
        for k in range(v3_tick_window - 1, -1, -1):
            cur_L -= liq_nets.get(boundaries[k + 1], 0)
            interval_L[k] = max(cur_L, 0)

        tick_ranges = []
        active_r0 = 0.0
        active_r1 = 0.0
        for k in range(n_intervals):
            L_k = interval_L[k]
            if L_k <= 0:
                continue
            p_low = (1.0001 ** boundaries[k]) * dec_scale
            p_high = (1.0001 ** boundaries[k + 1]) * dec_scale
            if p_low <= 0 or p_high <= p_low or not math.isfinite(p_high):
                continue
            L_adj = L_k / L_scale
            tick_ranges.append([p_low, p_high, L_adj])
            # Approximate TVL in window
            sp_low = math.sqrt(p_low)
            sp_high = math.sqrt(p_high)
            p_eff = min(max(cur_price, p_low), p_high)
            sp_eff = math.sqrt(p_eff)
            active_r0 += max(L_adj / sp_eff - L_adj / sp_high, 0.0)
            active_r1 += max(L_adj * sp_eff - L_adj * sp_low, 0.0)

        if not tick_ranges:
            continue

        raw_v3_pools.append({
            "pool_type": "V3",
            "dex": p["dex"],
            "address": p["address"],
            "token0": p["token0"],
            "token1": p["token1"],
            "gamma": p["gamma"],
            "current_price": cur_price,
            "tick_ranges": tick_ranges,
            "window_reserve0": active_r0,
            "window_reserve1": active_r1,
            "spot_price_0_in_1": cur_price,
            "tick_spacing": p["tick_spacing"],
            "cur_tick": p["cur_tick"],
        })

    # Step 5: Derive robust reference USD prices for all tokens from deepest pools
    ref_prices = estimate_reference_usd_prices(
        sym_list, cfg["stable_symbols"], raw_v2_pools, raw_v3_pools
    )

    # Step 6: Filter out dust / broken pools (< min_liquidity_usd) and tokens without prices
    filtered_pools = []
    for p in raw_v2_pools:
        s0, s1 = p["token0"], p["token1"]
        if s0 not in ref_prices or s1 not in ref_prices:
            continue
        tvl = p["reserve0"] * ref_prices[s0] + p["reserve1"] * ref_prices[s1]
        if tvl < min_liquidity_usd:
            continue
        # Sanity check: ignore severely dead pools with >50% off-market price?
        # No! Wait: real dead/stale pools might have $5k TVL and 2% price diff — that's what we WANT to detect!
        # Only filter absurd >1000x broken pools (usually empty/corrupt).
        ratio = (p["spot_price_0_in_1"] * ref_prices[s1]) / ref_prices[s0]
        if ratio < 0.05 or ratio > 20.0:
            continue
        p["tvl_usd"] = tvl
        filtered_pools.append(p)

    for p in raw_v3_pools:
        s0, s1 = p["token0"], p["token1"]
        if s0 not in ref_prices or s1 not in ref_prices:
            continue
        tvl = p["window_reserve0"] * ref_prices[s0] + p["window_reserve1"] * ref_prices[s1]
        # For V3, a tight tick window (e.g. 1bps or 5bps pool) holds massive virtual depth even in +/-4 ticks
        if tvl < min_liquidity_usd * 0.25:
            continue
        ratio = (p["spot_price_0_in_1"] * ref_prices[s1]) / ref_prices[s0]
        if ratio < 0.05 or ratio > 20.0:
            continue
        p["tvl_usd"] = tvl
        filtered_pools.append(p)

    # Keep only tokens participating in at least 2 pools (otherwise cannot form any cycle)
    token_deg: Dict[str, int] = {}
    for p in filtered_pools:
        token_deg[p["token0"]] = token_deg.get(p["token0"], 0) + 1
        token_deg[p["token1"]] = token_deg.get(p["token1"], 0) + 1
    active_tokens = sorted([t for t, deg in token_deg.items() if deg >= 2])
    active_set = set(active_tokens)
    filtered_pools = [p for p in filtered_pools if p["token0"] in active_set and p["token1"] in active_set]

    native_sym = cfg["native_symbol"]
    native_usd = ref_prices.get(native_sym, 0.0)
    gas_price_gwei = gas_price_wei / 1e9
    # Typical 2-hop atomic swap uses ~180k gas; 3-hop ~260k gas; base cost ~80k + ~85k/hop
    snapshot = {
        "chain": chain,
        "block_number": block_num,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gas_price_gwei": gas_price_gwei,
        "native_symbol": native_sym,
        "native_usd": native_usd,
        "tokens": active_tokens,
        "ref_prices_usd": {t: ref_prices[t] for t in active_tokens},
        "pools": filtered_pools,
        "stats": {
            "discovered_v2": len(found_v2),
            "discovered_v3": len(found_v3),
            "active_v2": sum(1 for p in filtered_pools if p["pool_type"] == "V2"),
            "active_v3": sum(1 for p in filtered_pools if p["pool_type"] == "V3"),
        },
    }
    return snapshot


def estimate_reference_usd_prices(
    symbols: List[str],
    stables: List[str],
    v2_pools: List[dict],
    v3_pools: List[dict],
) -> Dict[str, float]:
    """
    Bootstrap USD reference prices from stablecoins ($1.0) outward via balanced,
    high-liquidity pools (requiring both sides > 0 and sane USD price range).
    """
    prices: Dict[str, float] = {s: 1.0 for s in stables if s in symbols}
    all_pools = v2_pools + v3_pools

    for _ in range(4):
        candidates: Dict[str, List[Tuple[float, float]]] = {}
        for p in all_pools:
            s0, s1 = p["token0"], p["token1"]
            spot = p["spot_price_0_in_1"]
            if spot <= 0 or not math.isfinite(spot):
                continue
            r0 = p.get("reserve0", p.get("window_reserve0", 0.0))
            r1 = p.get("reserve1", p.get("window_reserve1", 0.0))
            if r0 <= 0 or r1 <= 0:
                continue
            if s1 in prices and s0 not in prices:
                est_p0 = spot * prices[s1]
                if not (1e-10 <= est_p0 <= 1e6):
                    continue
                weight = min(r0 * est_p0, r1 * prices[s1])
                if weight > 500:
                    candidates.setdefault(s0, []).append((weight, est_p0))
            elif s0 in prices and s1 not in prices:
                est_p1 = prices[s0] / spot
                if not (1e-10 <= est_p1 <= 1e6):
                    continue
                weight = min(r0 * prices[s0], r1 * est_p1)
                if weight > 500:
                    candidates.setdefault(s1, []).append((weight, est_p1))
        if not candidates:
            break
        for sym, cands in candidates.items():
            # Liquidity-weighted median (robust to any single outlier pool)
            cands.sort(key=lambda x: x[1])
            tot_w = sum(w for w, _ in cands)
            cum = 0.0
            chosen = cands[len(cands) // 2][1]
            for w, pr in cands:
                cum += w
                if cum >= 0.5 * tot_w:
                    chosen = pr
                    break
            prices[sym] = chosen

    return prices


if __name__ == "__main__":
    for ch in ["ethereum", "base", "bsc"]:
        t0 = time.perf_counter()
        snap = fetch_chain_snapshot(ch)
        dt = time.perf_counter() - t0
        print(
            f"[{ch}] block={snap['block_number']} gas={snap['gas_price_gwei']:.3f} gwei "
            f"({snap['native_symbol']}=${snap['native_usd']:.2f}) | "
            f"tokens={len(snap['tokens'])} pools={len(snap['pools'])} "
            f"(V2={snap['stats']['active_v2']}, V3={snap['stats']['active_v3']}) in {dt:.2f}s"
        )
