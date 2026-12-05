# ARB — CFMM Optimal Routing & Cross-Rollup Non-Atomic Arbitrage Engine

基于三篇 DeFi 凸优化与 MEV 研究论文构建的**链上多 DEX 路由与跨 Rollup 非原子套利引擎**，结合 **Multicall3 同块实时链上抓取**、**单链对偶分解路由** 与 **跨 Rollup 双层对偶分解（全局 Delta 中性 + 自动库存再平衡）**，支持在 **Ethereum、Arbitrum One、Optimism、Base、BSC** 上进行毫秒级实盘扫描与回测验证。

---

## 参考文献（Theoretical Foundations）

1. **Optimal Routing for Constant Function Market Makers** — G. Angeris, A. Evans, T. Chitra, S. Boyd (2022)  
   将跨池最优拆单与零本金循环套利建模为凸优化问题。对应参考仓库：[`cfmm-routing-code`](https://github.com/angeris/cfmm-routing-code)
2. **An Efficient Algorithm for Optimal Routing Through Constant Function Market Makers** — T. Diamandis, M. Resnick, T. Chitra, G. Angeris (2023)  
   通过**部分拉格朗日对偶分解**将全网问题解耦为可并行的单池解析闭式子问题（支持 V2、Balancer、多 tick V3），外层用 L-BFGS-B 求解，维度仅取决于代币数而非池子数。对应参考仓库：[`CFMMRouter.jl`](https://github.com/bcc-research/CFMMRouter.jl)
3. **Cross-Rollup MEV: Non-Atomic Arbitrage Across L2 Blockchains** — K. Gogol, J. Messias, D. Miori, C. Tessone, B. Livshits ([arXiv:2406.02172](https://arxiv.org/abs/2406.02172))  
   系统研究 L2 之间（Arbitrum、Optimism、Base 等）的非原子跨 Rollup 套利特征：与单链原子套利不同，跨 Rollup 价差常持续 10~20+ 个区块，但需要平衡预置库存、非原子滑点与执行成本。

---

## 核心特性

- **精确同块状态抓取（Multicall3）**：单次锁定区块高度，原子批量获取 Uniswap V2/V3、SushiSwap V2/V3、PancakeSwap V2/V3、ShibaSwap、BaseSwap、Biswap、ApeSwap 等多协议实时池状态，支持 Uniswap V3 当前 tick 上下多档 `ticks(int24)` 真实流动分布还原。
- **双求解器对照验证（Paper 1 vs Paper 2）**：同时提供 **CVXPY 原始凸优化求解器** 与 **对偶分解 L-BFGS-B 求解器**，引入 USD 单位自动缩放消除跨精度代币（6/8/18 decimals）数值病态，并对所有解做精确前向撮合校验。
- **跨 Rollup 双层对偶分解框架**：
  - 维护**全网统一出清价** $\nu \ge \mathbf{1}$ 与**各链本地影子价** $\mu^{(k)} > 0$；
  - 各 Rollup 节点**并行求解**本链多池（V2 + 多 tick V3）最优拆单；
  - 原生融入**单链硬库存上限**（$\Psi^{(k)} \ge -I^{(k)}$）、**二次库存偏斜惩罚与自动再平衡激励**（$\Delta \Phi_k$）、**按出块延迟设定的非原子滑点缓冲**（$\beta_k$）与**全局 Delta 中性约束**（$\sum_k \Psi^{(k)} \ge 0$）；
  - 外层结合实时 L2/L1 Gas 执行**贪心链/腿剪枝**，自动剔除收益无法覆盖 Gas 的高费链（如高 Gas 时的 Ethereum L1）或微尘拆单。

---

## 跨 Rollup 双层对偶分解模型

在 USD 归一化单位下，跨 $K$ 条 Rollup、$n$ 种规范共享资产的优化问题表述为：

$$\begin{aligned}
\max_{\Psi^{(k)}, \Delta_i, \Lambda_i} \quad & \mathbf{1}^T \left(\sum_{k=1}^K \Psi^{(k)}\right) - \sum_{k=1}^K \sum_{j=1}^n \left[\frac{1}{2}\rho_{k,j}(\Psi^{(k)}_j)^2 + \rho_{k,j}(I^{(k)}_j - \bar{I}^{(k)}_j)\Psi^{(k)}_j\right] \\
\text{s.t.} \quad & \sum_{k=1}^K \Psi^{(k)} \ge 0 \qquad (\text{全局 Delta 中性，对偶变量 } \nu \ge \mathbf{1}) \\
& \Psi^{(k)} = \sum_{i \in \mathcal{M}_k} A_i(\Lambda_i - \Delta_i) \ge -I^{(k)} \qquad (\text{单链库存上限，对偶变量 } \mu^{(k)} > 0) \\
& \varphi_i\!\left(R_i + \gamma_i (1 - \beta_k)\Delta_i - \Lambda_i\right) \ge \varphi_i(R_i), \quad \forall i \in \mathcal{M}_k
\end{aligned}$$

对偶分解后得到严格光滑凸问题（维度仅 $(K+1)n$，各链完全并行）：

$$\min_{\nu \ge \mathbf{1},\; \mu^{(k)} > 0} \; \sum_{k=1}^K \left[ \sum_{j=1}^n \phi^*_{k,j}(\nu_j - \mu^{(k)}_j) + \sum_{i \in \mathcal{M}_k} \operatorname{arb}_i(A_i^T \mu^{(k)}) \right]$$

单链单币闭式库存共轭解：

$$x^*_{k,j} = \max\!\left(-I^{(k)}_j,\; (\bar{I}^{(k)}_j - I^{(k)}_j) + \frac{\nu_j - \mu^{(k)}_j}{\rho_{k,j}}\right)$$

---

## 项目结构

```text
.
├── README.md
├── requirements.txt
├── arb_scanner/
│   ├── cfmm_router.py            # 单链 CFMM 路由引擎（Paper 2 对偶分解 + Paper 1 CVXPY 校验 + 精确环路优化）
│   ├── cross_rollup_router.py    # 跨 Rollup 双层对偶分解引擎（库存上限、偏斜惩罚、滑点缓冲、Gas 剪枝与强对偶自测）
│   ├── fetch_onchain.py          # Multicall3 同块原子状态抓取（Ethereum / Arbitrum / Optimism / Base / BSC）
│   ├── run_arb_scan.py           # 单链多 DEX 实盘套利扫描 & Paper 1 vs Paper 2 性能基准
│   ├── run_cross_rollup_scan.py  # 四链同步跨 Rollup MEV 扫描 & 偏斜库存无桥再平衡实验
│   └── snapshots/                # 实盘锁定区块快照与扫描汇总 JSON（可复现）
├── cfmm-routing-code/            # [Submodule] angeris/cfmm-routing-code (Paper 1 官方仓库)
└── CFMMRouter.jl/                # [Submodule] bcc-research/CFMMRouter.jl (Paper 2 官方 Julia 仓库)
```

---

## 快速开始

### 1. 克隆仓库与安装依赖

```bash
git clone --recurse-submodules https://github.com/thiopheneche/ARB.git
cd ARB
pip install -r requirements.txt
```

### 2. 运行强对偶单元测试（本地离线验证）

```bash
# 单链 V2 + Balancer + 多 tick V3：验证 Paper 2 对偶分解与 Paper 1 CVXPY 6 位有效数字一致
python arb_scanner/cfmm_router.py

# 跨 Rollup 双层对偶分解（含库存上限、偏斜惩罚、滑点缓冲）：验证与 CVXPY 强对偶误差 < 0.001%
python arb_scanner/cross_rollup_router.py
```

### 3. 运行单链多 DEX 实盘套利扫描（Ethereum / Base / BSC）

```bash
python -u arb_scanner/run_arb_scan.py
```

### 4. 运行四链同步跨 Rollup MEV 与自动库存再平衡扫描（Arbitrum / Optimism / Base / Ethereum）

```bash
python -u arb_scanner/run_cross_rollup_scan.py
```

### 5. 运行原论文示例

```bash
python cfmm-routing-code/arbitrage.py
python cfmm-routing-code/liquidation.py
```

---

## 实盘测试结果摘要

### A. 单链原子套利扫描（同块快照）

| 链 | 区块高度 | Gas | 活跃池数 (V2/V3) | Paper 2 耗时 | 最优单条可执行路径 | 精确毛利 | 估算 Gas | 净利润 |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| **Ethereum** | `#26561012` | 6.81 gwei | 121 (51 / 70) | 450 ms | `DAI → USDC → LINK → DAI` (`+397.9 bps`) | `+$0.5594` | `$3.3030` | `-$2.7436` |
| **Base** | `#66238529` | 0.006 gwei | 43 (10 / 33) | 44 ms | 价差均被压入手续费带内 | `$0.0001` | `$0.005+` | `$0` |
| **BSC** | `#137491883` | 0.050 gwei | 117 (50 / 67) | 161 ms | `BTCB → XRP → WBNB → BTCB` (`+4.7 bps`) | `+$0.0003` | `$0.0075` | `-$0.0072` |

- **算法性能**：在 Base / BSC V2 子图上 Paper 2 比 Paper 1 CVXPY 快 **31x ~ 56x**；在 121 池含多 tick V3 的 Ethereum 全图上，CVXPY 内点法耗时 33s+ 且出现数值病态，而 Paper 2 对偶分解在 **~160–450 ms** 内稳定求解。

### B. 四链同步跨 Rollup 非原子套利与无桥再平衡（Arbitrum `#530311959` + Optimism `#160420705` + Base `#66249062` + Ethereum `#26561187`）

| 实验场景 | 求解耗时 | 激活链（腿数） | 链上精确毛利 | 含缓冲毛利 | 库存再平衡收益 | 多链 Gas | 现金净利润 | 综合净效用 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. 三 L2 均衡库存纯套利** | 109 ms | Arb + OP + Base (7 腿) | `+$2.3094` | `+$1.6613` | `-$0.5932` | `$0.0336` | **`+$2.2758`** | **`+$1.0346`** |
| **2a. 四链全开（未剪枝）** | 135 ms | Arb + OP + Base + ETH | `+$5.1875` | `+$3.1999` | `-$0.7350` | `$11.7451` | `-$6.5576` | `-$9.2801` |
| **2b. 四链 + Gas 贪心剪枝** | 109 ms | 自动剔除 ETH，保留三 L2 | `+$2.3094` | `+$1.6613` | `-$0.5932` | `$0.0336` | **`+$2.2758`** | **`+$1.0346`** |
| **3. 偏斜库存自动再平衡** | 189 ms | Arb + OP + Base (20 腿) | `+$1.5152` | `-$0.0006` | **`+$299.3233`** | `$0.0928` | **`+$1.4224`** | **`+$299.2299`** |

- 场景 1/2b 捕捉到了真实持续存在的跨 L2 价差（`WETH` Base↔Arb `17.36 bps`、`WBTC` OP↔Arb `16.78 bps`、`DAI/USDC` Base↔Arb/OP 稳定币偏离），在扣除非原子滑点缓冲与实时 Gas 后仍实现严格 Delta 中性的正净利润。
- 场景 3 模拟 Arbitrum 囤积过量 WETH（`+$30k`）与 Base 缺乏 WETH（`-$30k`）的偏斜库存，系统通过自动偏移本地影子价（Arb WETH `-4.1 bps` / Base WETH `+4.1 bps`），**无需跨链桥**即在 189 ms 内完成 `$3,434 WETH` 与 `$8,465 USDC` 的 Delta 中性跨链再平衡，同时反向净赚 `+$1.42` 现金利润。

---

## 后续扩展方向

- [ ] 接入 WebSocket 监听多条 L2 新区块与大额 Swap 事件，量化非原子跨块成交率与 Adjusted LVR
- [ ] 扩展异构 AMM 曲线（Curve StableSwap、Aerodrome / Velodrome、Balancer、Uniswap V4）及 CEX 订单簿虚拟流动性池
- [ ] 在库存共轭项中加入分段线性跨链桥费率，统一求解“DEX 自然再平衡 vs 跨链桥调拨”阈值
- [ ] 使用 Julia（`CFMMRouter.jl`）或 Rust 重写核心 L-BFGS-B 求解循环以压低至亚毫秒级延迟

---

## 免责声明

本项目仅用于 DeFi 凸优化路由、MEV 市场微观结构与跨 Rollup 量化策略的学术研究和工程实验，不包含链上自动发单私钥管理，不构成任何投资或实盘交易建议。非原子跨链交易存在单腿成交、价格滑移、节点延迟及重组风险，请谨慎评估。
