<p align="center">
  <img src="docs/assets/hero-banner.png" alt="rea-quant v0.7.0 — 开源量化策略逆向与因果验证工具" width="100%"/>
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

<p align="center">
  <img alt="Version" src="https://img.shields.io/badge/version-v0.7.0-0F766E?style=flat-square"/>
  <img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-18181B?style=flat-square"/>
  <img alt="Python" src="https://img.shields.io/badge/python-%E2%89%A53.10-1D4ED8?style=flat-square"/>
  <img alt="Tests" src="https://img.shields.io/badge/pytest-117%20passing-0F766E?style=flat-square"/>
  <img alt="Dashboards" src="https://img.shields.io/badge/dashboards-%E9%9B%B6CDN%E7%A6%BB%E7%BA%BF%E4%BA%A4%E4%BA%92HTML-D97706?style=flat-square"/>
</p>

---

# `rea-quant` — 开源量化策略逆向与因果验证 Skill

> *每个好工具都有 `SKILL.md`；每套能落地的量化策略，都该有一份 AI 可读的 **`STRATEGY.md`** 和人类一眼看懂的离线交互看板 **`report.html` / `leaderboard.html`**。*

**`rea-quant`** 是一个开源命令行工具与 **AI Agent Skill**，专门用来**逆向拆解并因果验证量化交易策略**——同时支持两种入口：

1. **交割单 / 钱包模式（Ledger Mode）**：从 **Binance 带单**、**OKX 带单**、**Hyperliquid 链上地址**、**Polymarket** 或交易所/券商成交 CSV 逆向提炼策略指纹、开平仓规则与风控结构。
2. **规则文本 / 视频 / 论文模式（Spec / Text Mode）**：针对表达清晰的策略文章、视频教程或论文，直接结构化为规范规格书并接入真实 OHLCV + 资金费率（+ 可选现货基差）做扣费因果复现与**原文宣称 vs 实测对照**。

### 为什么做这个工具？

让 AI 分析量化策略时，最容易踩三个坑：
- **看截图编规则**：只靠收益截图或主观画线就让大模型硬编公式；
- **悄悄偷看未来 & 漏算成本**：用收盘价成交、不扣手续费/滑点/8 小时资金费、不隔离均线预热期；
- **批量筛查自欺欺人**：一口气跑几十上百个策略再挑最好看的，却不做参数锁死盲测与多重检验（DSR）。

`rea-quant` 强迫 AI 和人类遵守同一套**防自欺欺人纪律**：先确定性度量、严格区分「原文明确规则」与「`~` 推断补齐参数」、遇到普通 K 线无法复现的策略**诚实停手**，并把每次实证锁进 **SHA-256 留出盲盒** 与 **批次防过拟合检验**。

---

## 视觉预览（100% 纯合成演示数据）

> 以下全部截图均由 `rea-quant v0.7.0` 在纯合成演示数据上直接生成，不含任何真实私有策略数据；纯单文件离线 HTML、零外部 CDN，双击即开，支持浅色/深色切换与点击 `?` 弹出大白话指标科普卡。

### 1. 单策略深度交互报告（`report.html`）
顶部等比**可视化时间轴**（预热期 → 历史回测期 ┃ `🔒 锁死参数` ┃ 留出盲测期）、3×2 超额收益 KPI（点击 `?` 随时看大白话说明）、**原文宣称 vs 实测对照表**、双色分区资金曲线与水下回撤图（支持叠加 BTC 基准）、季度热力图，以及 4,000+ 笔零截断分页检索成交流水。

<p align="center">
  <img src="docs/assets/demo-report-light.png" alt="rea-quant 单策略交互报告" width="98%"/>
</p>

### 2. 批量策略筛金总览看板（`leaderboard.html`）
一次审计几十甚至上百篇策略时，一页看清全局：顶部时间轴与转化漏斗、相关性去重后的**防「蒙对」统计提醒（Batch HAC-DSR）**、历史 vs 留出盲测四象限对照图、可筛选排序总表，以及点击任意行滑出的右侧双色分区资金曲线速览抽屉。

<p align="center">
  <img src="docs/assets/demo-leaderboard.png" alt="rea-quant 批量策略筛金总览看板" width="98%"/>
</p>

### 3. 四色灯诚实停手门禁（深色终端模式）
遇到依赖期权波动率曲面、L2 盘口排队返佣、跨所低延迟或纯主观画线的策略，工具直接亮 `红灯 / 黑灯` 并生成诚实停手卡片，**绝不强行画假净值曲线**。

<p align="center">
  <img src="docs/assets/demo-stop-gate-dark.png" alt="rea-quant 深色模式诚实停手门禁" width="98%"/>
</p>

---

## 核心工作流

```mermaid
flowchart LR
    A["实盘交割单 / 链上钱包<br/>(Binance · OKX · Hyperliquid · Polymarket · CSV)"] -->|dissect| C["四色可行性门禁<br/>绿灯 · 黄灯 · 红灯 · 黑灯"]
    B["视频 / 论文 / 文本规则<br/>(source_mode: text_spec)"] -->|render-spec| C
    C -->|红灯 / 黑灯| S["诚实停手门禁<br/>STRATEGY.md + report.html<br/>（绝不画假曲线）"]
    C -->|绿灯 / 黄灯| D["历史回测 (DEV)<br/>严格次根开盘 · 止损优先<br/>预热隔离 · 扣 4% 无风险基准"]
    D -->|lockbox freeze| L["SHA-256 参数锁盒<br/>锁定规则 + 模式 + 周期<br/>自适应盘中回撤红线"]
    L -->|VIRGIN_LOCKBOX| E["三态留出盲测裁决<br/>通过 · 样本不足待证 · 淘汰<br/>+ 批次防过拟合 DSR"]
    E -->|report| O["双受众交付<br/>STRATEGY.md（给 AI）<br/>report.html + leaderboard.html（给人）"]
```

---

## 一键安装为 AI Agent Skill

- **Claude Code**：
  ```bash
  claude plugin marketplace add rzr002/rea-quant
  claude plugin install rea-quant@rea-quant
  ```
- **Codex**：
  ```bash
  codex plugin marketplace add rzr002/rea-quant
  codex plugin add rea-quant@rea-quant
  ```
- **Antigravity / OpenClaw / `skills.sh`**：
  ```bash
  npx skills add rzr002/rea-quant
  ```
- **本地脚本安装**：
  ```bash
  git clone https://github.com/rzr002/rea-quant.git
  cd rea-quant
  bash scripts/install_skill.sh
  ```

---

## 30 秒离线体验（无需任何 API Key）

```bash
git clone https://github.com/rzr002/rea-quant.git
cd rea-quant
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 运行 4 类内置纯合成策略原型 -> 自动生成 STRATEGY.md 与 report.html
rea-quant demo --archetype all -o out/demo

# 运行全部 117 个单元测试
pytest -q
```

### 用法 A：逆向交割单 / 链上钱包

```bash
rea-quant fetch --venue hyperliquid --target 0x... -o data/hl_wallet
rea-quant dissect data/hl_wallet -o out/hl_wallet --name hl-wallet
rea-quant replicate out/hl_wallet --market-dir data/mkt --mode auto --rf-annual-pct 4.0 -o out/hl_wallet/rep_dev --eval-tag DEV
rea-quant lockbox freeze out/hl_wallet --virgin-start-utc 2025-12-01T00:00:00Z
rea-quant replicate out/hl_wallet --market-dir data/mkt --since 2025-12-01T00:00:00Z --eval-tag VIRGIN_LOCKBOX -o out/hl_wallet/rep_virgin
rea-quant lockbox eval out/hl_wallet --from-report out/hl_wallet/rep_virgin/replication_report.json
rea-quant report out/hl_wallet
```

### 用法 B：复现视频 / 论文 / 文本里的量化策略

```bash
# 1. 生成规范 STRATEGY.md 与初始 report.html
rea-quant render-spec out/strat_a/strategy_spec.json -o out/strat_a
rea-quant check out/strat_a

# 2. 独立拉取公开 K 线 + 资金费率（可选 --include-spot 用于真实期现基差回撤）
rea-quant fetch-market --symbols BTCUSDT,ETHUSDT --since 2022-01-01T00:00:00Z --until 2026-06-01T00:00:00Z --pre-window-days 210 --tf 1d --include-funding --skip-existing -o data/mkt

# 3. 历史回测 -> SHA-256 锁盒 -> 留出盲测 -> 三态裁决
rea-quant replicate out/strat_a --market-dir data/mkt --exec-tf 1d --mode auto --eval-tag DEV -o out/strat_a/rep_dev
rea-quant lockbox freeze out/strat_a --virgin-start-utc 2025-06-01T00:00:00Z
rea-quant replicate out/strat_a --market-dir data/mkt --since 2025-06-01T00:00:00Z --eval-tag VIRGIN_LOCKBOX -o out/strat_a/rep_virgin
rea-quant lockbox eval out/strat_a --from-report out/strat_a/rep_virgin/replication_report.json

# 4. 批量策略筛查：计算整批防过拟合 DSR 并生成 leaderboard.html
rea-quant batch-dsr out/my_batch --split dev --rf-annual-pct 4.0
rea-quant report out/my_batch --leaderboard --rf-pct 4.0
```

---

## 免责声明与开源协议

> **声明**：本项目仅用于量化研究、历史数据取证与工程教学验证，**不构成任何投资建议**，**不是**实盘自动跟单机器人，亦**无任何官方代币**。

开源协议：**Apache-2.0**，详见 [LICENSE](LICENSE)。
