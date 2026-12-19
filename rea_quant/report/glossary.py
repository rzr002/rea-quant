"""Shared plain-Chinese labels, interactive `?` term popovers, and glossary modal (`v0.7.0`)."""

from __future__ import annotations

import html
import json
from typing import Any

KERNEL_LABELS_ZH: dict[str, tuple[str, str]] = {
    "asymmetric_cta": ("趋势 / 择时", "单币种突破、均线或动量择时策略（含动态止盈止损）"),
    "cross_sectional_rotational": ("多币轮动", "跨币种强弱排序，定期买入最强/做空最弱的多币篮子"),
    "pairs_spread": ("配对价差", "同时做多一个币、做空另一个币，赚两者价差回归的钱"),
    "funding_carry": ("费率套利", "持有现货或对冲仓位，赚取永续合约资金费率（Delta 中性）"),
    "passive_wick_ladder": ("网格 / 挂单接针", "提前在低位阶梯挂限价单吃插针，或等距网格/马丁加仓"),
    "GATED": ("不可复现", "因缺少关键数据或规则过于主观，按纪律诚实停手"),
}

LIGHT_LABELS_ZH: dict[str, tuple[str, str]] = {
    "GREEN": ("绿灯 · 可跑", "规则清晰且普通 K 线 + 资金费率即可忠实复现"),
    "YELLOW": ("黄灯 · 有局限", "核心逻辑可跑，但存在周期/近似/部分条件限制，需留意提示"),
    "RED": ("红灯 · 缺数据", "依赖期权曲面、高频盘口、跨所价差等外部数据，已诚实停手"),
    "BLACK": ("黑灯 · 太主观", "仅靠主观画线或缺乏明确买卖规则，无法写成量化程序"),
}

MODE_LABELS_ZH: dict[str, str] = {
    "long_only": "纯做多",
    "short_only": "纯做空",
    "long_short": "多空双向",
    "long_short_neutral": "多空对冲",
    "auto": "自动识别方向",
}

FREQ_TIER_LABELS_ZH: dict[str, str] = {
    "intraday_fast": "日内高频档",
    "swing_hourly": "小时波段档",
    "daily_weekly": "日线 / 周频档",
    "monthly_macro": "月频 / 宏观档",
}

EXIT_REASON_LABELS_ZH: dict[str, str] = {
    "stop_loss": "止损平仓",
    "init_sl": "初始止损",
    "stop_loss_gap": "跳空止损",
    "stop_loss_entrybar": "开仓同根止损",
    "take_profit": "止盈平仓",
    "take_profit_entrybar": "开仓同根止盈",
    "trailing_stop": "移动止损平仓",
    "trailing_sl": "移动止损",
    "trail_stop": "移动止损",
    "signal_exit": "信号退出",
    "signal_flip": "反向信号翻仓",
    "signal_reverse": "反向信号平仓",
    "rebalance": "定期调仓",
    "rebalance_trim": "调仓减仓",
    "rebalance_exit": "调仓清仓",
    "time_stop": "超时平仓",
    "max_hold": "到期平仓",
    "end_of_window": "回测结束强平",
    "cash_regime": "大盘避险清仓",
    "funding_exit": "费率转弱平仓",
    "zscore_exit": "价差回归平仓",
    "max_hold_exit": "超最大持仓期平仓",
    "liquidation": "触发强平",
    "observed_fill": "实盘成交",
}

CLAIMED_KEY_LABELS_ZH: dict[str, str] = {
    "window": "统计区间",
    "roi_pct": "区间总收益",
    "cagr_pct": "年化收益率",
    "sharpe": "夏普比率",
    "sortino": "索提诺比率",
    "mdd_pct": "最大回撤",
    "win_rate": "胜率",
    "profit_factor": "盈亏比",
    "trades_count": "成交笔数",
    "fee_assumption": "手续费假设",
    "notes": "原文备注",
}

SPEC_KEY_LABELS_ZH: dict[str, str] = {
    "enabled_directions": "允许交易方向",
    "price_stop_pct": "硬止损比例",
    "init_sl_atr": "初始止损 (ATR 倍数)",
    "per_leg_stop_pct": "单币止损比例",
    "dd_throttle_pct": "回撤减仓触发线",
    "target_ann_vol_pct": "目标年化波动率",
    "max_gross_leverage": "最大总杠杆",
    "max_single_weight": "单币最大仓位",
    "max_hold_days": "最长持仓天数",
    "max_hold_bars": "最长持仓 K 线数",
    "rebalance_interval_hours": "调仓间隔 (小时)",
    "entry_primitive": "入场机制",
    "exit_primitive": "出场机制",
    "sizing_mode": "仓位管理方式",
    "position_sizing": "仓位管理方式",
    "risk_per_trade_pct": "单笔风险比例",
    "disable_minor_sleeves": "屏蔽低样本子方向",
    "stop_loss_mode": "止损模式",
    "cash_regime": "大盘避险开关",
}


def format_spec_val_zh(val: Any) -> str:
    """Format blueprint spec values cleanly for human Chinese reading."""
    if val is None or val == "" or val == []:
        return "—"
    if isinstance(val, bool):
        return "开启" if val else "关闭"
    if isinstance(val, (list, tuple)):
        dir_map = {"LONG": "做多", "SHORT": "做空", "long": "做多", "short": "做空"}
        items = [dir_map.get(str(x), str(x)) for x in val]
        return " + ".join(items) if items else "—"
    return str(val)


def render_timeline_strip_html(
    dev_start: str | None,
    dev_end: str | None,
    dev_days: int,
    vir_start: str | None,
    vir_end: str | None,
    vir_days: int,
    warmup_days: int = 0,
    caption: str | None = None,
) -> str:
    """Render a proportional visual timeline bar showing exact backtest & blind-test date windows."""
    if not dev_start and not vir_start:
        return ""
    d_days = max(0, int(dev_days or 0))
    v_days = max(0, int(vir_days or 0))
    w_days = max(0, min(d_days, int(warmup_days or 0)))
    act_dev = max(0, d_days - w_days)
    tot = max(1, w_days + act_dev + v_days)

    segs: list[str] = []
    if w_days > 0:
        w_pct = max(8.0, round(w_days / tot * 100.0, 1))
        segs.append(
            f'<div class="tl-seg tl-warm" style="flex:{w_pct} 1 0;" title="指标预热期 {w_days} 天（不计入收益统计）">'
            f'<span class="tl-seg-t">预热 {w_days}天</span></div>'
        )
    if dev_start and dev_end:
        d_pct = max(28.0, round(max(1, act_dev) / tot * 100.0, 1))
        segs.append(
            f'<div class="tl-seg tl-dev" style="flex:{d_pct} 1 0;">'
            f'<span class="tl-seg-t">历史回测期</span>'
            f'<span class="tl-seg-d mono">{html.escape(dev_start)} ~ {html.escape(dev_end)}（{d_days}天）</span>'
            f'</div>'
        )
    if vir_start and vir_end and v_days > 0:
        v_pct = max(20.0, round(v_days / tot * 100.0, 1))
        segs.append('<div class="tl-lock" title="在此日期将全部策略参数 SHA-256 锁死，之后禁止修改"><span>🔒 锁死参数</span></div>')
        segs.append(
            f'<div class="tl-seg tl-vir" style="flex:{v_pct} 1 0;">'
            f'<span class="tl-seg-t">留出盲测期</span>'
            f'<span class="tl-seg-d mono">{html.escape(vir_start)} ~ {html.escape(vir_end)}（{v_days}天）</span>'
            f'</div>'
        )
    cap_txt = caption or (
        "左边用历史行情检验规则 → 金线处锁死参数 → 右边在从未碰过的留出期一次性闭卷考试"
        if (dev_start and vir_start and v_days > 0)
        else "本次仅展示了单一历史区间（尚未进入参数锁死后的留出盲测期）"
    )
    return (
        f'<section class="tl-strip">'
        f'<div class="tl-bar">{"".join(segs)}</div>'
        f'<div class="tl-cap">{html.escape(cap_txt)}</div>'
        f'</section>'
    )

WARNING_LABELS_ZH: dict[str, tuple[str, str]] = {
    "WARMUP_EATS_EVAL_WINDOW": (
        "指标预热占用了部分回测期",
        "起始日期前的历史 K 线不够算均线（如 200 日线），前期空仓天数已自动剔除，不拉低真实收益统计。",
    ),
    "ARITHMETIC_GEOMETRIC_SHARPE_DIVERGENCE": (
        "剧烈波动导致普通夏普失真",
        "账户实际上在亏钱，但单日暴涨暴跌拉高了算术均值，导致普通夏普看起来是正数；请以「超额年化」和「对数夏普」为准。",
    ),
    "SPOT_PERP_BASIS_PROXY_NO_SEPARATE_SPOT_FEED": (
        "缺独立现货数据，基差回撤偏低估",
        "未接入独立现货 K 线，暂按期货与现货价格同步估算，未反映极端插针时的期现价差波动，裁决上限锁定为「待证」。",
    ),
    "FUNDING_CONCENTRATION_RISK": (
        "超半数收益来自资金费率而非涨跌",
        "策略总利润里超过 50% 来自吃资金费率，市场情绪反转或费率转负时收益会明显缩水。",
    ),
    "EXEC_TF_FINER_THAN_SOURCE_BARS": (
        "策略要求周期比本地 K 线更细",
        "本地数据颗粒度略粗于原策略设定，回测结果仅供参考。",
    ),
    "PAIRS_ASYMMETRIC_TIMESTAMP_COVERAGE": (
        "配对双币历史时长不一致",
        "两个币种上市或有效行情时间没完全对齐，对齐过程中丢弃了超过 10% 的 K 线。",
    ),
    "EXPOST_UNIVERSE_SURVIVORSHIP_BIAS": (
        "可能存在选币幸存者偏差",
        "回测币池仅包含实盘曾交易过的币种，未包含同期暴跌退市的其他币种。",
    ),
    "SHORT_GAMMA_STOP_PARADOX": (
        "窄止损破坏接针/网格胜率",
        "对逆势接针或网格类策略强行加紧止损，反而会反复被扫损、降低夏普。",
    ),
    "ZERO_COST_DEBUG_MODE": (
        "零手续费调试模式（非实盘）",
        "本次运行关闭了手续费与滑点扣除，仅用于调试逻辑，不能代表实盘结果。",
    ),
}

GLOSSARY_TERMS: dict[str, dict[str, str]] = {
    "dev_phase": {
        "category": "核心测试流程",
        "title": "历史回测（开发验证期）",
        "tech": "DEV · In-Sample Development Window",
        "simple": "用较早一段历史行情跑出策略表现，用来检验思路能不能赚钱、并敲定参数。",
        "judge": "这一阶段赚钱只是「初试过关」，因为策略可能在历史行情里刚好撞大运，必须再过「未来盲测」。",
    },
    "virgin_phase": {
        "category": "核心测试流程",
        "title": "未来盲测（SHA-256 锁盒考卷）",
        "tech": "Virgin Lockbox · Out-of-Sample Forward Holdout",
        "simple": "在把参数用加密指纹（SHA-256）彻底锁死之后，拿最新一段从未碰过的行情做「一次性闭卷考试」。",
        "judge": "不能考完觉得不好再改参数重考。只有历史回测和未来盲测双双达标，策略才算初步经受住考验。",
    },
    "traffic_light": {
        "category": "策略类型与四色灯",
        "title": "可行性四色灯",
        "tech": "4-Color Feasibility Gate (GREEN / YELLOW / RED / BLACK)",
        "simple": "先判断这策略普通人到底能不能用公开 K 线复现：绿灯可直接跑；黄灯能跑但有局限；红灯缺高频/期权等机构数据直接停手；黑灯属于主观玄学拒跑。",
        "judge": "红灯和黑灯策略我们故意不画假净值曲线，避免用拍脑袋模拟出来的假结果误导你。",
    },
    "kernel_type": {
        "category": "策略类型与四色灯",
        "title": "策略类型（回测引擎）",
        "tech": "Execution Kernel (CTA / XS / Pairs / Carry / Grid)",
        "simple": "按赚钱逻辑把策略分成 5 大类：趋势/择时、多币轮动、配对价差、费率套利、网格/挂单接针。",
        "judge": "不同类型适合的行情完全不同，比如趋势类靠大单边行情赚钱，网格类怕大单边暴跌。",
    },
    "excess_cagr": {
        "category": "收益与风险指标",
        "title": "超额年化收益率",
        "tech": "Excess CAGR (扣除 4% 年化无风险利率 Rf)",
        "simple": "策略折算成一年的复利收益率，再扣掉 4% 的无风险底息（相当于把钱存稳定币理财或买美债躺赚的收益）。",
        "judge": "大于 0% 才算真正跑赢躺平利息；如果是负数，哪怕总收益微正，也不如直接存无风险理财。",
    },
    "excess_sharpe": {
        "category": "收益与风险指标",
        "title": "超额夏普（风险收益比）",
        "tech": "Annualized Excess Sharpe Ratio (Rf = 4%)",
        "simple": "衡量「每承受 1 份净值波动，能换来多少超额收益」。同样赚 30%，稳稳涨上去的夏普远高于坐过山车的。",
        "judge": "< 0 表示不如存无风险利率；0.5~1.0 勉强及格；> 1.0 较优秀；短周期突然飙到 3~4 以上要小心样本太少。",
    },
    "intraday_mdd": {
        "category": "收益与风险指标",
        "title": "最惨盘中回撤",
        "tech": "Peak Intraday Max Drawdown (MDD)",
        "simple": "从历史最高点一路跌到最低点最痛的那一次跌幅——而且是按盘中最高/最低价算，不是按收盘价糊弄。",
        "judge": "比普通收盘回撤更真实，能直接揪出「盘中差点爆仓、收盘刚好拉回来」的隐藏风险。数值越接近 0% 越稳。",
    },
    "trades_count": {
        "category": "收益与风险指标",
        "title": "完整交易笔数",
        "tech": "Closed Roundtrips / Trades Count",
        "simple": "完整完成「开仓 → 平仓」的交易回合次数（不含回测结束被强制平仓的尾单）。",
        "judge": "笔数太少（比如只有 1~4 笔）说明全靠一两次行情碰运气，统计上不可靠，容易被判「样本不足待证」。",
    },
    "lockbox_verdict": {
        "category": "核心测试流程",
        "title": "未来盲测三态裁决",
        "tech": "3-State Lockbox Verdict (PASS / INCONCLUSIVE / FAIL)",
        "simple": "盲测不是简单非黑即白：盲测通过=收益/风险/笔数全达标；样本不足待证=例如熊市全程空仓避险、笔数太少或缺少现货基差数据，不冤杀也不放水；盲测淘汰=真亏了、没跑赢无风险收益或回撤爆表。",
        "judge": "「样本不足待证」不一定是坏策略（可能是空仓躲过了大跌），需要拉更长的牛熊周期再验。",
    },
    "batch_dsr": {
        "category": "防过拟合与数据红线",
        "title": "防过拟合可信度（批次 DSR）",
        "tech": "Batch Deflated Sharpe Ratio (Lo 2002 HAC-DSR)",
        "simple": "当你一口气测试 46 个策略再挑前几名时，就算全靠抛硬币也总有一两个看起来很牛。这个百分比告诉你：排除「批量筛查撞大运」后，这策略真有能力的概率是多少。",
        "judge": "越接近 100% 越可信；量化学术界通常要求 ≥ 95% 才算统计显著。如果整批都低于 95%，说明当前回测时长还不够证明不是运气。",
    },
    "sr_star": {
        "category": "防过拟合与数据红线",
        "title": "跑赢运气的夏普门槛（SR*）",
        "tech": "Null-Hypothesis Expected Maximum Sharpe Hurdle",
        "simple": "在一批测了 N 个策略的前提下，纯靠随机噪声能刷出的最高夏普期望值。N_eff 是把高度相似的策略去重后折算出的独立策略个数。",
        "judge": "只有策略自身的超额夏普高于这条门槛线，才算真正跑赢了「多试几次总能蒙对」的假象。",
    },
    "mintrl": {
        "category": "防过拟合与数据红线",
        "title": "最少需验证天数",
        "tech": "MinTRL · Minimum Track Record Length",
        "simple": "按这个策略当前的夏普和波动算，理论上至少需要连续实盘/回测多少天，才能有 95% 把握确认它真赚钱（不是运气）。",
        "judge": "如果显示 ∞ 或大于实际回测天数，说明目前数据长度还不足以盖棺定论，需要拉长多年牛熊周期复核。",
    },
    "calmar": {
        "category": "收益与风险指标",
        "title": "收益回撤比（Calmar）",
        "tech": "Excess Calmar Ratio = 超额年化 ÷ |最惨盘中回撤|",
        "simple": "用「一年能多赚多少」除以「最惨时可能亏多少」，衡量扛回撤的性价比。",
        "judge": "一般 > 0.5 算及格，> 1.5 说明回撤控制和赚钱能力都很扎实。",
    },
    "symlog_scatter": {
        "category": "核心测试流程",
        "title": "四象限对照图怎么看",
        "tech": "DEV vs Virgin Symlog Quadrant Scatter",
        "simple": "横轴是「历史回测」成绩，纵轴是「未来盲测」成绩；圆点越大代表盲测成交越多。坐标做了压缩缩放，防止个别极端值把其他点挤成一团。",
        "judge": "右上角（绿区）= 历史赚、未来也赚（最理想）；右下角（红区）= 历史吹得猛、未来一测就亏（典型过拟合）。",
    },
    "warmup_band": {
        "category": "防过拟合与数据红线",
        "title": "指标预热期 & 空仓避险带",
        "tech": "Warmup Pre-Roll & Cash Regime Bands",
        "simple": "图上浅黄色底纹是「指标预热期」（刚开盘还没凑齐 200 日均线等历史数据，不能算真实交易表现）；浅灰色底纹是策略主动「空仓拿现金」躲避大盘下跌的时期。",
        "judge": "看净值平走时，分清是「还没预热完」还是「策略主动空仓保命」。",
    },
    "dual_spec": {
        "category": "防过拟合与数据红线",
        "title": "原版复现 vs 生产加固",
        "tech": "Faithful Spec vs Hardened Spec",
        "simple": "原版复现（Faithful）尽量 1:1 还原博主/论文原本的写法；生产加固（Hardened）则加上实盘必需的止损、仓位上限或剔除统计样本不足的方向。",
        "judge": "对比两列可以一眼看出：原策略缺了哪些实盘保命风控。",
    },
    "mae": {
        "category": "收益与风险指标",
        "title": "单笔最惨浮亏（MAE）",
        "tech": "Maximum Adverse Excursion (%)",
        "simple": "这笔单子从开仓到平仓之间，中途最多亏过百分之几——哪怕最后赚着出来了，也能看到过程有多惊险。",
        "judge": "如果很多盈利单中途都扛过 -15% 以上浮亏，实盘开杠杆极容易提前爆仓。",
    },
    "rf": {
        "category": "收益与风险指标",
        "title": "4% 无风险利率基准",
        "tech": "Risk-Free Rate Benchmark (Rf = 4.0%/yr)",
        "simple": "把资金直接拿去买美债或低风险理财大约能拿到 4%/年。所有收益与夏普都先扣掉这 4%，防止把年化只有 2% 的低波策略吹成「高夏普神策」。",
        "judge": "任何跑不赢 4% 的策略，哪怕稳如直线，在资金效率上也是不及格的。",
    },
}


def kernel_label_zh(kernel: str | None) -> str:
    k = str(kernel or "GATED")
    return KERNEL_LABELS_ZH.get(k, (k, ""))[0]


def light_label_zh(light: str | None) -> str:
    l = str(light or "").upper()
    return LIGHT_LABELS_ZH.get(l, (l or "未知", ""))[0]


def mode_label_zh(mode: str | None) -> str:
    m = str(mode or "auto").lower()
    return MODE_LABELS_ZH.get(m, m)


def freq_tier_label_zh(tier: str | None) -> str:
    t = str(tier or "").lower()
    return FREQ_TIER_LABELS_ZH.get(t, str(tier or ""))


def term_help_btn(term_key: str, aria_label: str = "查看大白话解释") -> str:
    """Return a real accessible inline `<button class="qmark">` (never place inside another interactive element)."""
    return (
        f'<button type="button" class="qmark no-print" data-term="{html.escape(term_key, quote=True)}" '
        f'aria-label="{html.escape(aria_label, quote=True)}" '
        f'onclick="event.stopPropagation();openTermPop(this,this.dataset.term);">?</button>'
    )


def glossary_json_for_script() -> str:
    """Return XSS-safe JSON embedding of GLOSSARY_TERMS + plain-language label maps."""
    payload = {
        "terms": GLOSSARY_TERMS,
        "kernels": {k: {"zh": v[0], "desc": v[1]} for k, v in KERNEL_LABELS_ZH.items()},
        "lights": {k: {"zh": v[0], "desc": v[1]} for k, v in LIGHT_LABELS_ZH.items()},
        "exits": EXIT_REASON_LABELS_ZH,
        "warnings": {k: {"zh": v[0], "desc": v[1]} for k, v in WARNING_LABELS_ZH.items()},
    }
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


GLOSSARY_CSS = """
  .qmark { display:inline-flex; align-items:center; justify-content:center; width:15px; height:15px; border-radius:999px; border:1px solid var(--border-strong); background:var(--surface); color:var(--muted); font-size:10px; font-weight:800; line-height:1; cursor:pointer; margin-left:4px; vertical-align:1px; padding:0; font-family:-apple-system,sans-serif; transition:all 0.14s; flex-shrink:0; position:relative; z-index:2; }
  .qmark:hover, .qmark.active { border-color:var(--accent); color:var(--accent); background:var(--accent-bg); transform:scale(1.08); }
  /* Visual Proportional Timeline Strip */
  .tl-strip { background:var(--surface); border:1px solid var(--border); border-radius:12px; padding:12px 15px 10px; margin-bottom:16px; box-shadow:var(--shadow); }
  .tl-bar { display:flex; align-items:stretch; gap:4px; width:100%; }
  .tl-seg { border-radius:8px; padding:7px 12px; display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:4px 10px; font-size:12px; min-width:0; }
  .tl-warm { background:var(--warn-bg); border:1px dashed var(--warn); color:var(--warn); justify-content:center; padding:7px 8px; }
  .tl-dev { background:var(--accent-bg); border:1px solid var(--accent); color:var(--ink); }
  .tl-vir { background:var(--pos-bg); border:1px solid var(--pos); color:var(--ink); }
  .tl-seg-t { font-weight:800; white-space:nowrap; }
  .tl-seg-d { font-size:11.5px; color:var(--muted); white-space:nowrap; }
  .tl-lock { display:flex; align-items:center; justify-content:center; padding:0 8px; background:var(--gold-line); color:#fff; border-radius:8px; font-size:11px; font-weight:800; white-space:nowrap; flex-shrink:0; }
  .tl-cap { font-size:11.5px; color:var(--muted); margin-top:7px; }
  @media (max-width:760px) { .tl-bar { flex-direction:column; gap:6px; } .tl-lock { padding:4px 10px; justify-content:flex-start; } .tl-seg-d { white-space:normal; } }
  .term-pop { position:fixed; z-index:90; width:min(340px, 90vw); background:var(--surface); color:var(--ink); border:1px solid var(--border-strong); border-radius:12px; padding:14px 16px; box-shadow:0 16px 40px rgba(0,0,0,0.22); display:none; text-align:left; font-weight:400; text-transform:none; letter-spacing:0; line-height:1.55; }
  .term-pop.open { display:block; }
  .term-pop-head { display:flex; justify-content:space-between; align-items:flex-start; gap:8px; margin-bottom:6px; }
  .term-pop-title { font-size:14.5px; font-weight:800; color:var(--ink); }
  .term-pop-tech { font-size:11px; color:var(--muted); font-family:ui-monospace,monospace; margin-top:2px; }
  .term-pop-close { border:none; background:transparent; color:var(--muted); cursor:pointer; font-size:15px; padding:0 2px; line-height:1; }
  .term-pop-close:hover { color:var(--ink); }
  .term-pop-body { font-size:13px; color:var(--ink); margin-bottom:8px; }
  .term-pop-judge { font-size:12px; color:var(--pos); background:var(--pos-bg); border-radius:8px; padding:7px 10px; border-left:3px solid var(--pos); }
  .gloss-backdrop { position:fixed; inset:0; background:rgba(15,23,42,0.42); backdrop-filter:blur(2px); z-index:95; display:none; align-items:center; justify-content:center; padding:18px; }
  .gloss-backdrop.open { display:flex; }
  .gloss-modal { width:min(760px, 96vw); max-height:86vh; background:var(--surface); border:1px solid var(--border-strong); border-radius:16px; box-shadow:0 24px 60px rgba(0,0,0,0.28); display:flex; flex-direction:column; overflow:hidden; }
  .gloss-head { padding:16px 20px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; gap:10px; }
  .gloss-head h3 { margin:0; font-size:17px; }
  .gloss-sub { font-size:12px; color:var(--muted); margin-top:2px; }
  .gloss-search-bar { padding:12px 20px; border-bottom:1px solid var(--border); background:var(--surface-alt); }
  .gloss-search-bar input { width:100%; background:var(--surface); color:var(--ink); border:1px solid var(--border-strong); border-radius:8px; padding:8px 12px; font-size:13px; }
  .gloss-body { padding:16px 20px 22px; overflow-y:auto; }
  .gloss-cat { font-size:12px; font-weight:800; color:var(--accent); letter-spacing:0.4px; margin:14px 0 8px; }
  .gloss-cat:first-child { margin-top:0; }
  .gloss-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:10px; }
  .gloss-card { background:var(--surface-alt); border:1px solid var(--border); border-radius:10px; padding:11px 13px; }
  .gloss-card .gt { font-weight:800; font-size:13.5px; }
  .gloss-card .ge { font-size:11px; color:var(--muted); font-family:ui-monospace,monospace; margin:2px 0 6px; }
  .gloss-card .gs { font-size:12.5px; margin-bottom:6px; }
  .gloss-card .gj { font-size:11.5px; color:var(--pos); }
"""

GLOSSARY_HTML = """
<!-- Floating Click-to-Inspect Term Popover -->
<div class="term-pop no-print" id="termPop" role="dialog" aria-hidden="true">
  <div class="term-pop-head">
    <div>
      <div class="term-pop-title" id="tpTitle">—</div>
      <div class="term-pop-tech" id="tpTech"></div>
    </div>
    <button type="button" class="term-pop-close" onclick="closeTermPop()" aria-label="关闭">✕</button>
  </div>
  <div class="term-pop-body" id="tpBody"></div>
  <div class="term-pop-judge" id="tpJudge"></div>
</div>

<!-- Plain-Language Reading Guide & Glossary Modal -->
<div class="gloss-backdrop no-print" id="glossBackdrop" onclick="if(event.target===this)closeGlossary()">
  <div class="gloss-modal" role="dialog" aria-label="指标大白话速查词典">
    <div class="gloss-head">
      <div>
        <h3>怎么看懂这页？· 量化指标大白话速查</h3>
        <div class="gloss-sub">点击页面上任意「?」圆点也可随时弹出对应名词的详细说明</div>
      </div>
      <button type="button" class="btn" onclick="closeGlossary()">关闭 ✕</button>
    </div>
    <div class="gloss-search-bar" style="display:flex;align-items:center;gap:10px;">
      <input type="search" id="glossSearch" placeholder="输入关键词查找（如：盲测、夏普、回撤、过拟合、四色灯...）" oninput="renderGlossaryList(this.value)"/>
      <span id="glossCount" class="muted mono" style="font-size:11.5px;white-space:nowrap;"></span>
    </div>
    <div class="gloss-body" id="glossBody"></div>
  </div>
</div>
"""

GLOSSARY_JS = """
const GLOSS = JSON.parse(document.getElementById("rea-glossary").textContent);
let activePopBtn = null;
let popOpenedAt = 0;

function kLabel(k) {
  const m = GLOSS.kernels && GLOSS.kernels[k || "GATED"];
  return m ? m.zh : (k || "不可复现");
}
function kDesc(k) {
  const m = GLOSS.kernels && GLOSS.kernels[k || "GATED"];
  return m ? m.desc : "";
}
function lLabel(l) {
  const m = GLOSS.lights && GLOSS.lights[String(l || "").toUpperCase()];
  return m ? m.zh : (l || "未知");
}
function exitLabel(code) {
  const m = GLOSS.exits && GLOSS.exits[code];
  return m ? m : (code || "—");
}
function warnLabel(code) {
  const m = GLOSS.warnings && GLOSS.warnings[code];
  return m ? m.zh : code;
}

function openTermPop(anchorEl, key, customObj) {
  const pop = document.getElementById("termPop");
  if (!pop) return;
  if (activePopBtn === anchorEl && pop.classList.contains("open")) {
    closeTermPop();
    return;
  }
  const info = customObj || (GLOSS.terms && GLOSS.terms[key]);
  if (!info) return;
  if (activePopBtn) activePopBtn.classList.remove("active");
  activePopBtn = anchorEl;
  if (anchorEl && anchorEl.classList) anchorEl.classList.add("active");

  document.getElementById("tpTitle").textContent = info.title || key;
  document.getElementById("tpTech").textContent = info.tech || "";
  document.getElementById("tpBody").textContent = info.simple || "";
  const jEl = document.getElementById("tpJudge");
  if (info.judge) {
    jEl.textContent = info.judge;
    jEl.style.display = "block";
  } else {
    jEl.style.display = "none";
  }

  pop.classList.add("open");
  pop.setAttribute("aria-hidden", "false");
  popOpenedAt = Date.now();
  const r = anchorEl.getBoundingClientRect();
  const pw = pop.offsetWidth || 320;
  const ph = pop.offsetHeight || 160;
  let left = r.left + r.width / 2 - pw / 2;
  left = Math.max(12, Math.min(window.innerWidth - pw - 12, left));
  let top = r.bottom + 8;
  if (top + ph > window.innerHeight - 12) {
    top = Math.max(12, r.top - ph - 8);
  }
  pop.style.left = left + "px";
  pop.style.top = top + "px";
}

function closeTermPop() {
  const pop = document.getElementById("termPop");
  if (pop) {
    pop.classList.remove("open");
    pop.setAttribute("aria-hidden", "true");
  }
  if (activePopBtn) {
    activePopBtn.classList.remove("active");
    activePopBtn = null;
  }
}

function renderGlossaryList(q) {
  const body = document.getElementById("glossBody");
  const cntEl = document.getElementById("glossCount");
  if (!body) return;
  const kw = String(q || "").trim().toLowerCase();
  const byCat = {};
  const totalAll = Object.keys(GLOSS.terms || {}).length;
  let matched = 0;
  Object.entries(GLOSS.terms || {}).forEach(([k, v]) => {
    const hay = [k, v.title, v.tech, v.simple, v.judge, v.category].join(" ").toLowerCase();
    if (kw && !hay.includes(kw)) return;
    matched += 1;
    const cat = v.category || "其他";
    if (!byCat[cat]) byCat[cat] = [];
    byCat[cat].push(v);
  });
  if (cntEl) cntEl.textContent = kw ? `匹配 ${matched} / ${totalAll}` : `共 ${totalAll} 条`;
  const cats = Object.keys(byCat);
  if (!cats.length) {
    body.innerHTML = '<div class="muted" style="text-align:center;padding:24px;">没有找到相关术语，换个关键词试试。</div>';
    return;
  }
  body.innerHTML = cats.map(cat =>
    `<div class="gloss-cat">${esc(cat)}</div><div class="gloss-grid">` +
    byCat[cat].map(v =>
      `<div class="gloss-card"><div class="gt">${esc(v.title)}</div><div class="ge">${esc(v.tech)}</div><div class="gs">${esc(v.simple)}</div><div class="gj">${esc(v.judge)}</div></div>`
    ).join("") + `</div>`
  ).join("");
}

function openGlossary() {
  closeTermPop();
  renderGlossaryList("");
  const inp = document.getElementById("glossSearch");
  if (inp) inp.value = "";
  document.getElementById("glossBackdrop").classList.add("open");
}
function closeGlossary() {
  document.getElementById("glossBackdrop").classList.remove("open");
}

document.addEventListener("click", (e) => {
  const pop = document.getElementById("termPop");
  if (!pop || !pop.classList.contains("open")) return;
  if (pop.contains(e.target) || (activePopBtn && activePopBtn.contains(e.target))) return;
  closeTermPop();
});
window.addEventListener("scroll", () => { if (Date.now() - popOpenedAt > 200) closeTermPop(); }, { passive: true });
window.addEventListener("resize", closeTermPop);
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") { closeTermPop(); closeGlossary(); }
});
"""
