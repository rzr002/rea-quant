"""Zero-CDN offline batch screening overview dashboard (`leaderboard.html`, `v0.7.0`)."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

from rea_quant import __version__
from rea_quant.report.card import render_view_card_svg
from rea_quant.report.glossary import (
    GLOSSARY_CSS,
    GLOSSARY_HTML,
    GLOSSARY_JS,
    glossary_json_for_script,
    render_timeline_strip_html,
    term_help_btn,
)
from rea_quant.report.html import _safe_json_for_script, render_strategy_html
from rea_quant.report.loader import load_batch_audit_view


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def render_leaderboard_html(batch_view: dict[str, Any]) -> str:
    """Render self-contained offline interactive `leaderboard.html` from `load_batch_audit_view(...)`."""
    fn = batch_view["funnel"]
    bd = batch_view["batch_dsr"]
    ds = batch_view.get("date_summary") or {}
    rf_pct = float(batch_view.get("rf_annual_pct", 4.0))
    title = batch_view.get("title") or "批量策略审计总览"

    client_payload = {
        "rf_annual_pct": rf_pct,
        "funnel": fn,
        "batch_dsr": bd,
        "date_summary": ds,
        "rows": batch_view["rows"],
    }
    payload_json = _safe_json_for_script(client_payload)
    glossary_json = glossary_json_for_script()

    n_raw = int(bd.get("n_raw") or 0)
    n_eff = float(bd.get("n_eff_corr") or 0.0)
    sr_star_eff = float(bd.get("sr_star_ann_n_eff_corr") or 0.0)
    sr_star_raw = float(bd.get("sr_star_ann_n_raw") or 0.0)
    surv_eff = int(bd.get("survivors_dsr95_n_eff") or 0)
    surv_raw = int(bd.get("survivors_dsr95_n_raw") or 0)
    surv_cls = "pos" if surv_eff > 0 else "muted"
    surv_txt = f"{surv_eff} 篇" if surv_eff == surv_raw else f"{surv_eff} / {surv_raw} 篇"
    surv_sub = "去重 / 严格均 0" if (surv_eff == 0 and surv_raw == 0) else f"严格门槛下 {surv_raw} 篇"

    dev_short = str(ds.get("dev_short") or "")
    vir_short = str(ds.get("vir_short") or "")
    dev_date_sub = f'<div class="th-date mono">{_esc(dev_short)}</div>' if dev_short else ""
    vir_date_sub = f'<div class="th-date mono">{_esc(vir_short)}</div>' if vir_short else ""

    timeline_html = render_timeline_strip_html(
        dev_start=ds.get("dev_start"),
        dev_end=ds.get("dev_end"),
        dev_days=int(ds.get("dev_days") or 0),
        vir_start=ds.get("vir_start"),
        vir_end=ds.get("vir_end"),
        vir_days=int(ds.get("vir_days") or 0),
        caption="本批次统一采用同一套时间切分：左侧历史回测检验策略规则 → 金线处锁死参数 → 右侧留出盲测期一次性闭卷验证",
    )

    q_dev = term_help_btn("dev_phase")
    q_vir = term_help_btn("virgin_phase")
    q_light = term_help_btn("traffic_light")
    q_kernel = term_help_btn("kernel_type")
    q_cagr = term_help_btn("excess_cagr")
    q_mdd = term_help_btn("intraday_mdd")
    q_verdict = term_help_btn("lockbox_verdict")
    q_dsr = term_help_btn("batch_dsr")
    q_srstar = term_help_btn("sr_star")
    q_scatter = term_help_btn("symlog_scatter")
    q_rf = term_help_btn("rf")

    return f"""<!DOCTYPE html>
<html lang="zh-CN" data-theme="light">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>{_esc(title)} — rea-quant 量化策略筛金总览 v{_esc(__version__)}</title>
<style>
  :root, :root[data-theme="light"] {{
    --bg:#FAF8F4; --surface:#FFFFFF; --surface-alt:#F3EFE6; --border:#E5DFD3; --border-strong:#CFC6B4;
    --ink:#18181B; --muted:#64615B; --pos:#0F766E; --pos-bg:rgba(15,118,110,0.10);
    --neg:#BE123C; --neg-bg:rgba(190,18,60,0.09); --warn:#B45309; --warn-bg:rgba(180,83,9,0.10);
    --accent:#1D4ED8; --accent-bg:rgba(29,78,216,0.09); --gold:#B45309; --gold-line:#D97706;
    --code:#EFECE4; --shadow:0 1px 2px rgba(24,24,27,0.04), 0 6px 20px rgba(24,24,27,0.03);
    --tip-bg:#18181B; --tip-ink:#FAF8F4;
  }}
  :root[data-theme="dark"] {{
    --bg:#0A0D12; --surface:#111620; --surface-alt:#171E2B; --border:#232D3F; --border-strong:#334155;
    --ink:#F1F5F9; --muted:#94A3B8; --pos:#34D399; --pos-bg:rgba(52,211,153,0.13);
    --neg:#FB7185; --neg-bg:rgba(251,113,133,0.13); --warn:#FBBF24; --warn-bg:rgba(251,191,36,0.13);
    --accent:#38BDF8; --accent-bg:rgba(56,189,248,0.13); --gold:#FBBF24; --gold-line:#F59E0B;
    --code:#1B2433; --shadow:0 4px 20px rgba(0,0,0,0.38);
    --tip-bg:#0F172A; --tip-ink:#F8FAFC;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--ink); font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Hiragino Sans GB","Segoe UI",Roboto,sans-serif; line-height:1.5; }}
  code, .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace; font-variant-numeric:tabular-nums; }}
  code {{ background:var(--code); padding:1px 5px; border-radius:4px; font-size:0.85em; }}
  .wrap {{ max-width:1420px; margin:0 auto; padding:18px 20px 64px; }}
  .topbar {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; border-bottom:1px solid var(--border); padding-bottom:13px; margin-bottom:14px; }}
  .title-block h1 {{ margin:0; font-size:22px; letter-spacing:-0.01em; }}
  .title-block .sub {{ font-size:12.5px; color:var(--muted); margin-top:4px; }}
  .btn {{ background:var(--surface); color:var(--ink); border:1px solid var(--border-strong); padding:7px 13px; border-radius:8px; cursor:pointer; font-size:12.5px; font-weight:600; text-decoration:none; display:inline-flex; align-items:center; gap:6px; white-space:nowrap; }}
  .btn:hover {{ border-color:var(--accent); }}
  .btn-guide {{ background:var(--accent-bg); color:var(--accent); border-color:var(--accent); }}
  .btn-primary {{ background:var(--ink); color:var(--bg); border-color:var(--ink); }}
  .btn-primary:hover {{ opacity:0.9; }}

  /* Funnel cards — zero nested interactive elements */
  .funnel {{ display:grid; grid-template-columns:repeat(6, minmax(0, 1fr)); gap:10px; margin-bottom:14px; }}
  .fstep {{ position:relative; background:var(--surface); border:1px solid var(--border); border-radius:12px; padding:13px 14px; transition:border-color 0.15s, transform 0.12s, background 0.15s; box-shadow:var(--shadow); text-align:left; min-width:0; }}
  .fstep:hover {{ border-color:var(--accent); transform:translateY(-1px); }}
  .fstep.active {{ border-color:var(--accent); box-shadow:inset 0 0 0 1px var(--accent), var(--shadow); background:var(--accent-bg); }}
  .fstep-hit {{ position:absolute; inset:0; width:100%; height:100%; background:transparent; border:0; border-radius:12px; cursor:pointer; z-index:1; padding:0; }}
  .fstep-hit:focus-visible {{ outline:2px solid var(--accent); outline-offset:2px; }}
  .fstep .flbl {{ font-size:12px; color:var(--muted); font-weight:700; white-space:nowrap; }}
  .fstep .fval {{ font-size:27px; font-weight:800; font-family:ui-monospace,monospace; margin-top:4px; line-height:1.1; }}
  .fstep .fsub {{ font-size:11.5px; color:var(--muted); margin-top:4px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}

  /* Batch DSR Banner — balanced grid */
  .dsr-banner {{ background:var(--surface); border:1px solid var(--warn); border-left:5px solid var(--warn); border-radius:12px; padding:14px 18px; margin-bottom:14px; display:grid; grid-template-columns:minmax(0, 1.3fr) auto; align-items:center; gap:14px 22px; box-shadow:var(--shadow); }}
  .dsr-banner .dsr-title {{ font-weight:800; font-size:14.5px; color:var(--warn); margin-bottom:3px; display:block; }}
  .dsr-metrics {{ display:grid; grid-template-columns:repeat(4, auto); gap:16px; font-size:12px; align-items:start; }}
  .dsr-m {{ white-space:nowrap; }}
  .dsr-m strong {{ font-size:16px; font-family:ui-monospace,monospace; display:block; margin-top:2px; }}
  .dsr-m .dsr-sub {{ font-size:10.5px; color:var(--muted); margin-top:1px; }}

  .panel {{ background:var(--surface); border:1px solid var(--border); border-radius:14px; padding:16px 18px; margin-bottom:16px; box-shadow:var(--shadow); min-width:0; }}
  .panel-head {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:12px; }}
  .panel h2 {{ margin:0; font-size:15.5px; font-weight:750; }}
  .panel h2 .sub {{ font-weight:500; font-size:12px; color:var(--muted); margin-left:6px; }}
  .seg-group {{ display:inline-flex; background:var(--surface-alt); border:1px solid var(--border); border-radius:8px; padding:2px; }}
  .seg {{ background:transparent; border:none; color:var(--muted); padding:5px 11px; border-radius:6px; font-size:12px; font-weight:600; cursor:pointer; }}
  .seg.active {{ background:var(--surface); color:var(--ink); box-shadow:0 1px 2px rgba(0,0,0,0.08); }}
  .scatter-stage {{ position:relative; width:100%; }}
  #scatterCanvas {{ width:100%; height:335px; display:block; cursor:crosshair; }}
  .legend-bar {{ display:flex; flex-wrap:wrap; gap:14px; font-size:11.5px; color:var(--muted); margin-top:8px; padding-top:8px; border-top:1px solid var(--border); align-items:center; }}
  .ldot {{ display:inline-block; width:9px; height:9px; border-radius:999px; margin-right:5px; vertical-align:-1px; }}
  .tip {{ position:absolute; pointer-events:none; background:var(--tip-bg); color:var(--tip-ink); border:1px solid var(--border-strong); padding:10px 13px; border-radius:10px; font-size:12px; line-height:1.55; box-shadow:0 8px 24px rgba(0,0,0,0.26); z-index:20; max-width:310px; }}

  .filter-bar {{ display:flex; flex-wrap:wrap; gap:7px; align-items:center; margin-bottom:10px; }}
  .filter-lbl {{ font-size:12px; color:var(--muted); font-weight:700; margin-right:2px; }}
  .pill {{ background:var(--surface-alt); border:1px solid var(--border); color:var(--muted); padding:5px 10px; border-radius:999px; font-size:12px; font-weight:600; cursor:pointer; transition:all 0.12s; white-space:nowrap; }}
  .pill:hover {{ border-color:var(--border-strong); color:var(--ink); }}
  .pill.active {{ background:var(--ink); color:var(--bg); border-color:var(--ink); }}
  .search-inp {{ flex:1; min-width:210px; background:var(--bg); color:var(--ink); border:1px solid var(--border-strong); border-radius:8px; padding:7px 11px; font-size:12.5px; }}
  .sort-sel {{ background:var(--bg); color:var(--ink); border:1px solid var(--border-strong); border-radius:8px; padding:7px 10px; font-size:12px; font-weight:600; }}
  .mobile-scroll-hint {{ display:none; font-size:11.5px; color:var(--muted); background:var(--surface-alt); border:1px dashed var(--border-strong); border-radius:7px; padding:5px 10px; margin-bottom:8px; text-align:center; }}

  .table-wrap {{ overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; font-variant-numeric:tabular-nums; }}
  th, td {{ text-align:left; padding:8px 6px; border-bottom:1px solid var(--border); vertical-align:middle; }}
  thead th {{ position:sticky; top:0; z-index:5; color:var(--muted); font-size:11px; background:var(--surface-alt); font-weight:700; white-space:nowrap; user-select:none; }}
  th.sortable {{ cursor:pointer; }}
  th.sortable:hover {{ color:var(--ink); }}
  th.num, td.num {{ text-align:right; }}
  .th-date {{ font-size:10px; font-weight:500; color:var(--muted); opacity:0.85; margin-top:1px; }}
  tbody tr {{ cursor:pointer; transition:background 0.1s; }}
  tbody tr:hover {{ background:var(--surface-alt); }}
  tbody tr.selected {{ background:var(--accent-bg); }}
  .pos {{ color:var(--pos); }} .neg {{ color:var(--neg); }} .warn {{ color:var(--warn); }} .muted {{ color:var(--muted); }}
  .badge {{ display:inline-block; padding:2px 7px; border-radius:999px; font-size:11px; font-weight:700; white-space:nowrap; }}
  .b-green {{ color:var(--pos); background:var(--pos-bg); }}
  .b-yellow {{ color:var(--warn); background:var(--warn-bg); }}
  .b-red {{ color:var(--neg); background:var(--neg-bg); }}
  .b-black {{ color:var(--ink); background:var(--surface-alt); border:1px solid var(--ink); }}
  .b-pos {{ color:var(--pos); background:var(--pos-bg); }}
  .b-warn {{ color:var(--warn); background:var(--warn-bg); }}
  .b-neg {{ color:var(--neg); background:var(--neg-bg); }}
  .b-accent {{ color:var(--accent); background:var(--accent-bg); }}
  .b-muted {{ color:var(--muted); background:var(--surface-alt); }}
  .strat-name {{ font-weight:700; color:var(--ink); max-width:225px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
  .strat-slug {{ font-size:10.5px; color:var(--muted); font-family:ui-monospace,monospace; max-width:225px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
  .cell-main {{ font-weight:750; font-size:12.5px; white-space:nowrap; }}
  .cell-sub {{ font-size:10.5px; color:var(--muted); margin-top:1px; white-space:nowrap; }}
  .row-link {{ color:var(--accent); text-decoration:none; font-weight:700; font-size:11.5px; white-space:nowrap; }}
  .row-link:hover {{ text-decoration:underline; }}

  /* Right Slide-Out Preview Drawer */
  .drawer-backdrop {{ position:fixed; inset:0; background:rgba(0,0,0,0.28); z-index:40; display:none; }}
  .drawer-backdrop.open {{ display:block; }}
  .drawer {{ position:fixed; top:0; right:0; width:min(500px, 94vw); height:100vh; background:var(--surface); border-left:1px solid var(--border-strong); box-shadow:-12px 0 36px rgba(0,0,0,0.18); z-index:50; transform:translateX(100%); transition:transform 0.22s ease; display:flex; flex-direction:column; }}
  .drawer.open {{ transform:translateX(0); }}
  .drawer-head {{ padding:16px 20px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:flex-start; gap:12px; }}
  .drawer-head h3 {{ margin:0; font-size:16.5px; line-height:1.35; }}
  .drawer-body {{ flex:1; overflow-y:auto; padding:16px 20px; }}
  .drawer-foot {{ padding:13px 20px; border-top:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; gap:10px; background:var(--surface-alt); }}
  .mini-kpis {{ display:grid; grid-template-columns:1fr 1fr; gap:8px; margin:12px 0; }}
  .mkpi {{ background:var(--surface-alt); border:1px solid var(--border); border-radius:9px; padding:10px 12px; min-width:0; }}
  .mkpi .ml {{ font-size:11px; color:var(--muted); font-weight:700; }}
  .mkpi .mv {{ font-size:17px; font-weight:800; font-family:ui-monospace,monospace; margin-top:3px; line-height:1.25; }}
  .mkpi .ms {{ font-size:11px; color:var(--muted); margin-top:3px; font-family:ui-monospace,monospace; }}
  .footer {{ font-size:11.5px; color:var(--muted); border-top:1px solid var(--border); padding-top:14px; margin-top:24px; display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; }}
  {GLOSSARY_CSS}
  @media (max-width:1360px) {{
    .strat-name, .strat-slug {{ max-width:175px; }}
    th, td {{ padding:8px 5px; }}
  }}
  @media (max-width:1120px) {{
    .funnel {{ grid-template-columns:repeat(3, minmax(0, 1fr)); }}
    .dsr-banner {{ grid-template-columns:1fr; }}
    .dsr-metrics {{ grid-template-columns:repeat(4, minmax(0, 1fr)); border-top:1px solid var(--border); padding-top:10px; }}
  }}
  @media (max-width:760px) {{
    .wrap {{ padding:14px 12px 48px; }}
    .title-block h1 {{ font-size:19px; }}
    .funnel {{ grid-template-columns:repeat(2, minmax(0, 1fr)); }}
    .dsr-banner {{ padding:12px 14px; }}
    .dsr-metrics {{ grid-template-columns:repeat(2, minmax(0, 1fr)); gap:10px; }}
    .panel {{ padding:14px 12px; }}
    #scatterCanvas {{ height:290px; }}
    .strat-name, .strat-slug {{ max-width:160px; }}
    .mobile-scroll-hint {{ display:block; }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <header class="topbar">
    <div class="title-block">
      <h1>rea-quant 批量量化策略筛金总览</h1>
      <div class="sub">
        共 <strong>{fn['total']}</strong> 篇策略 · 已扣除 <strong>{rf_pct:.1f}%</strong> 无风险年息{q_rf} · 批次 <code>{_esc(title)}</code> · 更新于 {_esc(batch_view['generated_at_utc'])}
      </div>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;">
      <button type="button" class="btn btn-guide" onclick="openGlossary()">? 怎么看懂这页</button>
      <button type="button" class="btn" id="themeBtn" onclick="toggleTheme()">深色模式</button>
      <button type="button" class="btn" onclick="resetFilters()">重置筛选</button>
    </div>
  </header>

  <!-- 0. Visual Proportional Timeline Strip (Dates at a single glance) -->
  {timeline_html}

  <!-- 1. Conversion Funnel (Valid sibling buttons — zero nested interactive roles) -->
  <section class="funnel" id="funnelBar">
    <div class="fstep active" data-bucket="ALL">
      <button type="button" class="fstep-hit" data-bucket="ALL" aria-label="查看全部策略"></button>
      <div class="flbl">总扫描策略</div>
      <div class="fval">{fn['total']}</div>
      <div class="fsub">点击查看全部</div>
    </div>
    <div class="fstep" data-bucket="GATED_ALL">
      <button type="button" class="fstep-hit" data-bucket="GATED_ALL" aria-label="筛选无法复现拦截策略"></button>
      <div class="flbl">无法复现 · 拦截{q_light}</div>
      <div class="fval neg">{fn['gated_total']}</div>
      <div class="fsub">缺数据 {fn['gated_red']} · 主观 {fn['gated_black']}</div>
    </div>
    <div class="fstep" data-bucket="REPLICATED">
      <button type="button" class="fstep-hit" data-bucket="REPLICATED" aria-label="筛选完成历史回测策略"></button>
      <div class="flbl">跑完历史回测{q_dev}</div>
      <div class="fval" style="color:var(--accent);">{fn['replicated_dev']}</div>
      <div class="fsub">{fn['frozen']} 篇进入留出盲测</div>
    </div>
    <div class="fstep" data-bucket="PASS">
      <button type="button" class="fstep-hit" data-bucket="PASS" aria-label="筛选盲测通过策略"></button>
      <div class="flbl">留出盲测通过{q_vir}</div>
      <div class="fval pos">{fn['virgin_pass']}</div>
      <div class="fsub">总通过率 {(fn['virgin_pass']/max(1,fn['total'])*100):.1f}%</div>
    </div>
    <div class="fstep" data-bucket="INCONCLUSIVE">
      <button type="button" class="fstep-hit" data-bucket="INCONCLUSIVE" aria-label="筛选样本不足待证策略"></button>
      <div class="flbl">样本不足待证{q_verdict}</div>
      <div class="fval warn">{fn['virgin_inconclusive']}</div>
      <div class="fsub">空仓 / 少笔数 / 缺基差</div>
    </div>
    <div class="fstep" data-bucket="FAIL">
      <button type="button" class="fstep-hit" data-bucket="FAIL" aria-label="筛选盲测淘汰策略"></button>
      <div class="flbl">留出盲测淘汰</div>
      <div class="fval neg">{fn['virgin_fail']}</div>
      <div class="fsub">盲测亏损 / 回撤超限</div>
    </div>
  </section>

  <!-- 2. Batch Multiple-Testing Warning Banner -->
  <section class="dsr-banner">
    <div>
      <div class="dsr-title">防「蒙对」统计提醒：批量测试会抬高运气门槛{q_dsr}</div>
      <div class="muted" style="font-size:12.5px;">
        本批实测 <strong>{bd['n_strategies']}</strong> 个策略（相关性去重后折合 <strong>{n_eff:.1f}</strong> 个独立策略）。同时挑这么多策略时，单靠运气也能刷出高夏普；只有年化超额夏普高于右侧「运气门槛」，才算统计学上真正显著。
      </div>
    </div>
    <div class="dsr-metrics">
      <div class="dsr-m"><span class="muted">实测 / 独立等效{q_srstar}</span><strong>{n_raw} / {n_eff:.1f}</strong><div class="dsr-sub">去重后独立个数</div></div>
      <div class="dsr-m"><span class="muted">运气夏普门槛</span><strong class="warn">{sr_star_eff:.2f}</strong><div class="dsr-sub">去重后年化标准</div></div>
      <div class="dsr-m"><span class="muted">严格夏普门槛</span><strong class="neg">{sr_star_raw:.2f}</strong><div class="dsr-sub">按全部 {n_raw} 次计</div></div>
      <div class="dsr-m"><span class="muted">≥95% 可信幸存</span><strong class="{surv_cls}">{_esc(surv_txt)}</strong><div class="dsr-sub">{_esc(surv_sub)}</div></div>
    </div>
  </section>

  <!-- 3. Interactive Historical vs Holdout Symlog 4-Quadrant Scatter -->
  <section class="panel">
    <div class="panel-head">
      <div>
        <h2>历史回测 vs 留出盲测 · 四象限对照图{q_scatter} <span class="sub">越靠右上角越稳 · 点击圆点看带时间分区的资金曲线</span></h2>
      </div>
      <div class="seg-group" id="scatterMetricGroup">
        <button type="button" class="seg active" data-metric="sharpe">按超额夏普对比</button>
        <button type="button" class="seg" data-metric="cagr">按超额年化 % 对比</button>
      </div>
    </div>
    <div class="scatter-stage" id="scatterStage">
      <canvas id="scatterCanvas"></canvas>
      <div class="tip" id="scatterTip" style="display:none;"></div>
    </div>
    <div class="legend-bar">
      <span><i class="ldot" style="background:var(--pos);"></i>盲测通过</span>
      <span><i class="ldot" style="background:var(--warn);"></i>样本不足 / 空仓待证</span>
      <span><i class="ldot" style="background:var(--neg);"></i>盲测淘汰</span>
      <span class="muted">· 圆点越大 = 留出盲测成交笔数越多 · 斜虚线 = 历史与盲测表现一致</span>
    </div>
  </section>

  <!-- 4. Filter Pills + Sortable Master Table -->
  <section class="panel">
    <div class="panel-head">
      <h2>全量策略审计总表 <span class="sub" id="tableCountSub"></span></h2>
      <div class="muted" style="font-size:12px;">点击任意行在右侧看分区资金曲线 · 点击表头「?」看大白话说明 · 点击「看报告 →」进入详情</div>
    </div>
    <div class="filter-bar" id="statusFilterBar">
      <span class="filter-lbl">结论筛选：</span>
      <button type="button" class="pill active" data-status="ALL">全部</button>
      <button type="button" class="pill" data-status="PASS">盲测通过</button>
      <button type="button" class="pill" data-status="INCONCLUSIVE">样本不足待证</button>
      <button type="button" class="pill" data-status="FAIL">盲测淘汰</button>
      <button type="button" class="pill" data-status="DEV_ONLY">历史未过关</button>
      <button type="button" class="pill" data-status="GATED_RED">红灯 · 缺数据</button>
      <button type="button" class="pill" data-status="GATED_BLACK">黑灯 · 太主观</button>
    </div>
    <div class="filter-bar">
      <span class="filter-lbl">策略类型：</span>
      <div id="kernelFilterBar" style="display:flex;flex-wrap:wrap;gap:6px;">
        <button type="button" class="pill active" data-kernel="ALL">全部类型</button>
        <button type="button" class="pill" data-kernel="asymmetric_cta" title="单币种趋势突破、均线或动量择时 (asymmetric_cta)">趋势 / 择时</button>
        <button type="button" class="pill" data-kernel="cross_sectional_rotational" title="多币种强弱排序轮动 (cross_sectional_rotational)">多币轮动</button>
        <button type="button" class="pill" data-kernel="pairs_spread" title="双币种协整/价差回归套利 (pairs_spread)">配对价差</button>
        <button type="button" class="pill" data-kernel="funding_carry" title="永续合约资金费率套利 (funding_carry)">费率套利</button>
        <button type="button" class="pill" data-kernel="passive_wick_ladder" title="阶梯挂单接针、网格或马丁 (passive_wick_ladder)">网格 / 挂单</button>
        <button type="button" class="pill" data-kernel="GATED" title="缺少关键数据或规则主观，已诚实停手">不可复现</button>
      </div>
      <input class="search-inp" id="searchInp" type="search" placeholder="搜索策略名、类型、拦截原因或风险提示..."/>
      <select class="sort-sel" id="sortSelect" aria-label="排序方式">
        <option value="default">默认排序（按裁决优先）</option>
        <option value="vir_sharpe_ex">按盲测超额夏普 ↓</option>
        <option value="vir_excess_cagr">按盲测超额年化 ↓</option>
        <option value="dev_sharpe_ex">按历史超额夏普 ↓</option>
        <option value="dev_excess_cagr">按历史超额年化 ↓</option>
        <option value="batch_dsr_eff">按防过拟合度 ↓</option>
        <option value="vir_trades">按盲测成交笔数 ↓</option>
      </select>
    </div>
    <div class="mobile-scroll-hint">← 左右滑动表格查看完整指标与报告链接，或直接点击策略名看右侧速览 →</div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>#</th>
            <th class="sortable" data-sort="slug">策略名称</th>
            <th class="sortable" data-sort="light">可行性{q_light}</th>
            <th class="sortable" data-sort="kernel">类型 / 周期{q_kernel}</th>
            <th class="sortable num" data-sort="dev_excess_cagr">历史超额年化{q_cagr}{dev_date_sub}</th>
            <th class="sortable num" data-sort="dev_mdd">历史回撤{q_mdd}</th>
            <th class="sortable" data-sort="bucket">盲测裁决{q_verdict}</th>
            <th class="sortable num" data-sort="vir_excess_cagr">盲测超额年化{q_vir}{vir_date_sub}</th>
            <th class="sortable num" data-sort="vir_mdd">盲测回撤</th>
            <th class="sortable num" data-sort="batch_dsr_eff">防过拟合{q_dsr}</th>
            <th>详情</th>
          </tr>
        </thead>
        <tbody id="masterBody"></tbody>
      </table>
    </div>
  </section>

  <footer class="footer">
    <span><strong>rea-quant v{_esc(__version__)}</strong> · 量化策略逆向取证与盲盒审计 · 仅供研究不构成投资建议</span>
    <span class="mono">纯离线单文件 HTML · 无风险基准 {rf_pct:.1f}%</span>
  </footer>
</div>

<!-- Right-hand Slide-Out Preview Drawer -->
<div class="drawer-backdrop" id="drawerBackdrop" onclick="closeDrawer()"></div>
<aside class="drawer" id="previewDrawer" aria-hidden="true">
  <div class="drawer-head">
    <div>
      <h3 id="drawerTitle">—</h3>
      <div class="muted" id="drawerSlug" style="font-size:12px;margin-top:3px;"></div>
    </div>
    <button type="button" class="btn" onclick="closeDrawer()">✕</button>
  </div>
  <div class="drawer-body" id="drawerBody"></div>
  <div class="drawer-foot">
    <span class="muted" style="font-size:12px;" id="drawerFootMeta"></span>
    <a class="btn btn-primary" id="drawerOpenLink" href="#" target="_blank" rel="noopener">打开完整交互报告 →</a>
  </div>
</aside>

{GLOSSARY_HTML}

<script id="rea-glossary" type="application/json">{glossary_json}</script>
<script id="lb-data" type="application/json">{payload_json}</script>
<script>
const LB = JSON.parse(document.getElementById("lb-data").textContent);
let statusFilter = "ALL";
let kernelFilter = "ALL";
let searchQuery = "";
let sortCol = "default";
let sortDir = "desc";
let scatterMetric = "sharpe";
let selectedSlug = null;
let scatterDots = [];

function esc(s) {{
  return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;");
}}
{GLOSSARY_JS}

function css(name) {{
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}}
function applyTheme(t) {{
  document.documentElement.setAttribute("data-theme", t);
  const btn = document.getElementById("themeBtn");
  if (btn) btn.textContent = t === "dark" ? "浅色纸面" : "深色模式";
  const tip = document.getElementById("scatterTip");
  if (tip) tip.style.display = "none";
  try {{ localStorage.setItem("rea_quant_theme", t); }} catch (e) {{}}
  drawScatter();
  if (selectedSlug && document.getElementById("previewDrawer").classList.contains("open")) openDrawer(selectedSlug);
}}
function toggleTheme() {{
  const cur = document.documentElement.getAttribute("data-theme") || "light";
  applyTheme(cur === "dark" ? "light" : "dark");
}}
(function initTheme() {{
  try {{
    const saved = localStorage.getItem("rea_quant_theme");
    if (saved === "dark" || saved === "light") {{
      document.documentElement.setAttribute("data-theme", saved);
      const btn = document.getElementById("themeBtn");
      if (btn) btn.textContent = saved === "dark" ? "浅色纸面" : "深色模式";
    }}
  }} catch (e) {{}}
}})();

function fmtPct(v, signed=true) {{
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
  const n = Number(v);
  return (signed && n >= 0 ? "+" : "") + n.toFixed(1) + "%";
}}
function fmtNum(v, d=2) {{
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
  return Number(v).toFixed(d);
}}
function fmtDsrPct(v) {{
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
  return (Number(v) * 100).toFixed(1) + "%";
}}
function numCls(v) {{
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return "muted";
  return Number(v) > 0 ? "pos" : (Number(v) < 0 ? "neg" : "muted");
}}
function dsrCls(v) {{
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return "muted";
  const n = Number(v);
  return n >= 0.95 ? "pos" : (n >= 0.50 ? "warn" : "muted");
}}
function tfLabel(tf) {{
  const map = {{ "1m":"1分线", "5m":"5分线", "15m":"15分线", "1h":"1小时线", "4h":"4小时线", "1d":"日线", "multi":"多周期" }};
  return map[String(tf||"").toLowerCase()] || (tf && tf !== "auto" ? tf : "—");
}}

function matchBucket(row, bucket) {{
  if (bucket === "ALL") return true;
  if (bucket === "GATED_ALL") return row.bucket === "GATED_RED" || row.bucket === "GATED_BLACK";
  if (bucket === "REPLICATED") return row.has_dev;
  return row.bucket === bucket;
}}

function getFilteredRows() {{
  const q = searchQuery.trim().toLowerCase();
  let list = LB.rows.filter(r => {{
    if (!matchBucket(r, statusFilter)) return false;
    if (kernelFilter !== "ALL" && r.kernel !== kernelFilter) return false;
    if (q) {{
      const hay = [
        r.slug, r.title, r.name, r.kernel, kLabel(r.kernel), lLabel(r.light),
        r.label_zh, r.archetype, r.verdict,
        ...(r.barrier_codes||[]), ...(r.warnings||[]),
        ...(r.warnings||[]).map(warnLabel)
      ].join(" ").toLowerCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }});

  const bucketRank = {{ "PASS": 6, "INCONCLUSIVE": 5, "FAIL": 4, "DEV_ONLY": 3, "GATED_YELLOW": 2, "GATED_RED": 1, "GATED_BLACK": 0 }};
  list.sort((a, b) => {{
    if (sortCol === "default") {{
      const br = (bucketRank[b.bucket] ?? -1) - (bucketRank[a.bucket] ?? -1);
      if (br !== 0) return br;
      const vs = (b.vir_sharpe_ex ?? -999) - (a.vir_sharpe_ex ?? -999);
      if (Math.abs(vs) > 1e-9) return vs;
      return (b.dev_sharpe_ex ?? -999) - (a.dev_sharpe_ex ?? -999);
    }}
    const va = a[sortCol], vb = b[sortCol];
    const aNull = va === null || va === undefined || va === "";
    const bNull = vb === null || vb === undefined || vb === "";
    if (aNull && bNull) return 0;
    if (aNull) return 1;
    if (bNull) return -1;
    if (typeof va === "number" && typeof vb === "number") return sortDir === "asc" ? va - vb : vb - va;
    return sortDir === "asc" ? String(va).localeCompare(String(vb)) : String(vb).localeCompare(String(va));
  }});
  return list;
}}

function renderTable() {{
  const rows = getFilteredRows();
  document.getElementById("tableCountSub").textContent = `当前显示 ${{rows.length}} / ${{LB.rows.length}} 篇策略`;
  const tb = document.getElementById("masterBody");
  if (!rows.length) {{
    tb.innerHTML = '<tr><td colspan="11" class="muted" style="text-align:center;padding:24px;">无匹配策略，请调整筛选条件。</td></tr>';
    return;
  }}
  tb.innerHTML = rows.map((r, idx) => {{
    const lCls = "b-" + String(r.light || "muted").toLowerCase();
    const vCls = "b-" + String(r.tone || "muted").toLowerCase();
    const sel = r.slug === selectedSlug ? "selected" : "";
    const devCell = r.has_dev
      ? `<div class="cell-main mono ${{numCls(r.dev_excess_cagr)}}">${{fmtPct(r.dev_excess_cagr)}}</div>` +
        `<div class="cell-sub mono">夏普 ${{fmtNum(r.dev_sharpe_ex)}} · ${{r.dev_trades ?? 0}}笔</div>`
      : `<span class="muted">—</span>`;
    const virCell = r.has_virgin
      ? `<div class="cell-main mono ${{numCls(r.vir_excess_cagr)}}">${{fmtPct(r.vir_excess_cagr)}}</div>` +
        `<div class="cell-sub mono">夏普 ${{fmtNum(r.vir_sharpe_ex)}} · ${{r.vir_trades ?? 0}}笔</div>`
      : `<span class="muted">—</span>`;
    return `<tr class="${{sel}}" data-slug="${{esc(r.slug)}}" onclick="openDrawer(this.dataset.slug)">
      <td class="mono muted">${{idx + 1}}</td>
      <td>
        <div class="strat-name" title="${{esc(r.title)}}">${{esc(r.title)}}</div>
        <div class="strat-slug" title="${{esc(r.slug)}}">${{esc(r.slug)}}</div>
      </td>
      <td><span class="badge ${{lCls}}" title="${{esc(r.light)}} · ${{esc(r.tier || '')}}">${{esc(lLabel(r.light))}}</span></td>
      <td title="${{esc(r.kernel)}} · ${{esc(kDesc(r.kernel))}}">
        <div style="font-weight:650;white-space:nowrap;">${{esc(kLabel(r.kernel))}}</div>
        <div class="cell-sub">${{esc(tfLabel(r.timeframe))}}</div>
      </td>
      <td class="num">${{devCell}}</td>
      <td class="num mono neg">${{fmtPct(r.dev_mdd, false)}}</td>
      <td><span class="badge ${{vCls}}">${{esc(r.label_zh)}}</span></td>
      <td class="num">${{virCell}}</td>
      <td class="num mono neg">${{fmtPct(r.vir_mdd, false)}}</td>
      <td class="num mono ${{dsrCls(r.batch_dsr_eff)}}" title="Batch HAC-DSR (N_eff) = ${{fmtNum(r.batch_dsr_eff, 3)}}">${{fmtDsrPct(r.batch_dsr_eff)}}</td>
      <td onclick="event.stopPropagation();"><a class="row-link" href="${{esc(r.report_href)}}">看报告 →</a></td>
    </tr>`;
  }}).join("");
}}

// ---------- Symlog Four-Quadrant Historical vs Holdout Scatter Plot ----------
function symlog(v, c) {{
  return Math.sign(v) * Math.log1p(Math.abs(v) / c);
}}
function drawScatter() {{
  const cv = document.getElementById("scatterCanvas");
  if (!cv) return;
  const dpr = Math.max(1, window.devicePixelRatio || 1);
  const rect = cv.getBoundingClientRect();
  const W = Math.max(300, Math.floor(rect.width)), H = Math.max(250, Math.floor(rect.height));
  if (cv.width !== Math.floor(W * dpr) || cv.height !== Math.floor(H * dpr)) {{
    cv.width = Math.floor(W * dpr); cv.height = Math.floor(H * dpr);
  }}
  const g = cv.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);

  const pts = LB.rows.filter(r => r.has_dev && r.has_virgin);
  const narrow = W < 540;
  const padL = narrow ? 40 : 58, padR = 20, padT = 34, padB = 40;
  const pW = W - padL - padR, pH = H - padT - padB;
  const isSharpe = scatterMetric === "sharpe";
  const cScale = isSharpe ? 1.0 : 25.0;

  // Gently clamp extreme Sharpe outliers at ±6 so the main [0, 2] cluster breathes cleanly!
  const clampV = (v) => isSharpe ? Math.max(-6.0, Math.min(6.0, v)) : Math.max(-600, Math.min(600, v));
  const rawXs = pts.map(r => Number(isSharpe ? (r.dev_sharpe_ex ?? 0) : (r.dev_excess_cagr ?? 0)));
  const rawYs = pts.map(r => Number(isSharpe ? (r.vir_sharpe_ex ?? 0) : (r.vir_excess_cagr ?? 0)));
  const xs = rawXs.map(clampV);
  const ys = rawYs.map(clampV);
  const limRaw = isSharpe ? 6.0 : Math.max(50, ...xs.map(Math.abs), ...ys.map(Math.abs));
  const limT = symlog(limRaw, cScale) * 1.16;

  const xOf = (v) => padL + pW * ((symlog(v, cScale) + limT) / (2 * limT));
  const yOf = (v) => padT + pH * (1 - (symlog(v, cScale) + limT) / (2 * limT));
  const x0 = xOf(0), y0 = yOf(0);

  // Subtle quadrant fills
  g.fillStyle = "rgba(15,118,110,0.06)"; g.fillRect(x0, padT, W - padR - x0, y0 - padT);
  g.fillStyle = "rgba(190,18,60,0.05)"; g.fillRect(x0, y0, W - padR - x0, H - padB - y0);
  g.fillStyle = "rgba(180,83,9,0.05)"; g.fillRect(padL, padT, x0 - padL, y0 - padT);
  g.fillStyle = "rgba(100,116,139,0.04)"; g.fillRect(padL, y0, x0 - padL, H - padB - y0);

  // Zero axes & y=x parity diagonal
  g.strokeStyle = css("--border-strong"); g.lineWidth = 1.2;
  g.beginPath(); g.moveTo(padL, y0); g.lineTo(W - padR, y0); g.moveTo(x0, padT); g.lineTo(x0, H - padB); g.stroke();
  g.save();
  g.strokeStyle = css("--muted"); g.globalAlpha = 0.45; g.setLineDash([4, 4]);
  g.beginPath(); g.moveTo(padL, H - padB); g.lineTo(W - padR, padT); g.stroke();
  g.restore();

  // Ticks with collision-avoidance spacing
  const ticks = isSharpe ? [-5, -2, -1, 0, 1, 2, 5] : [-500, -200, -100, -50, -20, 0, 20, 50, 100, 200, 500];
  g.fillStyle = css("--muted"); g.font = "10.5px ui-monospace,monospace";
  let lastTx = -1e9, lastTy = 1e9;
  ticks.forEach(tv => {{
    if (Math.abs(tv) > limRaw * 1.05) return;
    const tx = xOf(tv), ty = yOf(tv);
    const lbl = isSharpe ? String(tv) : tv + "%";
    if (tx - lastTx >= (narrow ? 34 : 38)) {{
      g.fillText(lbl, Math.max(padL, Math.min(W - padR - 26, tx - 10)), H - padB + 15);
      lastTx = tx;
    }}
    if (lastTy - ty >= 16) {{
      g.fillText(lbl, 4, ty + 4);
      lastTy = ty;
    }}
  }});
  const ds = LB.date_summary || {{}};
  const xTag = ds.dev_short ? ` (${{ds.dev_short}})` : "";
  const yTag = ds.vir_short ? ` (${{ds.vir_short}})` : "";
  g.font = "11px -apple-system,sans-serif";
  const xAxisTxt = (isSharpe ? "历史回测超额夏普" : "历史回测超额年化%") + (narrow ? "" : xTag) + " →";
  const yAxisTxt = "↑ " + (isSharpe ? "留出盲测超额夏普" : "留出盲测超额年化%") + (narrow ? "" : yTag);
  g.fillText(xAxisTxt, Math.max(padL, W - padR - g.measureText(xAxisTxt).width), H - 7);
  g.fillText(yAxisTxt, padL + 4, 15);

  scatterDots = [];
  if (!pts.length) {{
    g.fillStyle = css("--muted");
    g.font = "13px -apple-system,sans-serif";
    g.fillText("暂无同时完成「历史回测 + 留出盲测」的策略散点", Math.max(padL + 10, x0 - 140), y0 - 12);
    return;
  }}
  pts.forEach((r, i) => {{
    const xv = xs[i], yv = ys[i];
    const px = xOf(xv), py = yOf(yv);
    const clamped = (Math.abs(rawXs[i]) > limRaw || Math.abs(rawYs[i]) > limRaw);
    const rad = Math.min(11, Math.max(5.5, 4.5 + Math.log10(Math.max(1, r.vir_trades || 1)) * 3.2));
    const col = r.bucket === "PASS" ? css("--pos") : (r.bucket === "INCONCLUSIVE" ? css("--warn") : css("--neg"));
    g.save();
    g.fillStyle = col; g.globalAlpha = 0.86;
    g.beginPath(); g.arc(px, py, rad, 0, Math.PI * 2); g.fill();
    g.globalAlpha = 1; g.strokeStyle = clamped ? css("--ink") : css("--surface"); g.lineWidth = clamped ? 2 : 1.6; g.stroke();
    g.restore();
    scatterDots.push({{ px, py, rad, row: r, xv: rawXs[i], yv: rawYs[i], clamped }});
  }});

  function drawQuadPill(txt, xPos, yPos, colorVar) {{
    g.save();
    g.font = narrow ? "bold 10px -apple-system,sans-serif" : "bold 11.5px -apple-system,sans-serif";
    const tw = g.measureText(txt).width + 12;
    const th = 18;
    const clampedX = Math.max(padL + 4, Math.min(W - padR - tw - 4, xPos));
    g.fillStyle = css("--surface"); g.globalAlpha = 0.88;
    g.fillRect(clampedX, yPos - 13, tw, th);
    g.globalAlpha = 1; g.fillStyle = css(colorVar);
    g.fillText(txt, clampedX + 6, yPos);
    g.restore();
  }}
  drawQuadPill(narrow ? "双双盈利 · 幸存" : "双双盈利 · 历史与盲测都赚", x0 + 8, padT + 14, "--pos");
  drawQuadPill(narrow ? "过拟合 · 盲测转亏" : "历史赚、盲测亏 · 典型过拟合", x0 + 8, H - padB - 6, "--neg");
  drawQuadPill(narrow ? "历史弱 · 盲测强" : "历史弱、盲测转强", padL + 8, padT + 14, "--warn");
  drawQuadPill(narrow ? "双双亏损" : "历史与盲测均亏损", padL + 8, H - padB - 6, "--muted");
}}

function bindScatterEvents() {{
  const cv = document.getElementById("scatterCanvas");
  const tip = document.getElementById("scatterTip");
  if (!cv || !tip) return;

  function findHit(ev) {{
    const rect = cv.getBoundingClientRect();
    const mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
    let best = null, bestD = 18;
    scatterDots.forEach(d => {{
      const dist = Math.hypot(mx - d.px, my - d.py);
      if (dist <= Math.max(d.rad + 5, 11) && dist < bestD) {{ best = d; bestD = dist; }}
    }});
    return {{ hit: best, mx, my, rect }};
  }}

  cv.addEventListener("mousemove", ev => {{
    const {{ hit, mx, my, rect }} = findHit(ev);
    if (!hit) {{ tip.style.display = "none"; cv.style.cursor = "crosshair"; return; }}
    cv.style.cursor = "pointer";
    const r = hit.row;
    const tl = r.timeline || {{}};
    const hasDiv = (r.warnings || []).includes("ARITHMETIC_GEOMETRIC_SHARPE_DIVERGENCE");
    const divLine = hasDiv
      ? `<div style="color:#fbbf24;">⚠ 剧烈波动导致普通夏普失真 · 真实对数夏普 ${{fmtNum(r.vir_sharpe_log_ex)}}</div>`
      : "";
    tip.innerHTML =
      `<div style="font-weight:700;margin-bottom:3px;">${{esc(r.title)}}</div>` +
      `<div>裁决：${{esc(r.label_zh)}} · 类型：${{esc(kLabel(r.kernel))}}</div>` +
      `<div>历史回测${{tl.dev_short ? " (" + esc(tl.dev_short) + ")" : ""}}：超额年化 ${{fmtPct(r.dev_excess_cagr)}} · 夏普 ${{fmtNum(r.dev_sharpe_ex)}}</div>` +
      `<div>留出盲测${{tl.vir_short ? " (" + esc(tl.vir_short) + ")" : ""}}：超额年化 ${{fmtPct(r.vir_excess_cagr)}} · 夏普 ${{fmtNum(r.vir_sharpe_ex)}}（${{r.vir_trades ?? 0}} 笔）</div>` +
      divLine +
      `<div style="opacity:0.75;margin-top:3px;">点击打开右侧分区曲线速览</div>`;
    tip.style.display = "block";
    const lx = (mx + 300 > rect.width) ? Math.max(8, mx - 290) : (mx + 14);
    const ly = Math.max(8, Math.min(rect.height - 120, my - 20));
    tip.style.left = lx + "px"; tip.style.top = ly + "px";
  }});
  cv.addEventListener("mouseleave", () => {{ tip.style.display = "none"; }});
  cv.addEventListener("click", ev => {{
    const {{ hit }} = findHit(ev);
    if (hit) openDrawer(hit.row.slug);
  }});
  window.addEventListener("resize", () => {{ tip.style.display = "none"; drawScatter(); }});
}}

// ---------- Two-Zone Visual Mini Equity Chart for Slide-Out Drawer ----------
function buildDrawerChartSvg(r) {{
  const sc = r.spark_chart || {{}};
  const vals = sc.vals || r.spark || [];
  if (!vals || vals.length < 2) return "";
  const W = 448, H = 152, padL = 10, padR = 10, padT = 26, padB = 22;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const mn = Math.min(...vals), mx = Math.max(...vals);
  const padY = Math.max((mx - mn) * 0.12, 1e-3);
  const yMin = mn - padY, yMax = mx + padY, sp = Math.max(yMax - yMin, 1e-6);
  const xOf = (i) => padL + plotW * (i / (vals.length - 1));
  const yOf = (v) => padT + plotH * (1 - (v - yMin) / sp);

  const splitIdx = (typeof sc.split_idx === "number" && sc.split_idx > 0 && sc.split_idx < vals.length - 1) ? sc.split_idx : -1;
  const devCol = css("--accent");
  const virUp = (sc.vir_roi === null || sc.vir_roi === undefined) ? (vals[vals.length - 1] >= vals[Math.max(0, splitIdx)]) : (Number(sc.vir_roi) >= 0);
  const virCol = virUp ? css("--pos") : css("--neg");
  const goldCol = css("--gold-line");
  const mutedCol = css("--muted");
  const borderCol = css("--border");

  const startY = yOf(vals[0]);
  let zones = "";
  let paths = "";
  let topLabels = "";
  let splitLine = "";

  if (splitIdx > 0) {{
    const sx = xOf(splitIdx);
    const devPts = vals.slice(0, splitIdx + 1).map((v, i) => `${{xOf(i).toFixed(1)}},${{yOf(v).toFixed(1)}}`).join(" ");
    const virPts = vals.slice(splitIdx).map((v, i) => `${{xOf(splitIdx + i).toFixed(1)}},${{yOf(v).toFixed(1)}}`).join(" ");
    zones =
      `<rect x="${{padL}}" y="${{padT}}" width="${{(sx - padL).toFixed(1)}}" height="${{plotH}}" fill="${{css('--accent-bg')}}" opacity="0.55"/>` +
      `<rect x="${{sx.toFixed(1)}}" y="${{padT}}" width="${{(W - padR - sx).toFixed(1)}}" height="${{plotH}}" fill="${{virUp ? css('--pos-bg') : css('--neg-bg')}}" opacity="0.75"/>`;
    splitLine =
      `<line x1="${{sx.toFixed(1)}}" y1="${{padT - 6}}" x2="${{sx.toFixed(1)}}" y2="${{padT + plotH}}" stroke="${{goldCol}}" stroke-width="1.8" stroke-dasharray="4,3"/>` +
      `<circle cx="${{sx.toFixed(1)}}" cy="${{yOf(vals[splitIdx]).toFixed(1)}}" r="3.5" fill="${{goldCol}}" stroke="${{css('--surface')}}" stroke-width="1.5"/>`;
    paths =
      `<polyline fill="none" stroke="${{devCol}}" stroke-width="2.1" stroke-linejoin="round" points="${{devPts}}"/>` +
      `<polyline fill="none" stroke="${{virCol}}" stroke-width="2.6" stroke-linejoin="round" points="${{virPts}}"/>`;
    const dTag = `历史回测 ${{sc.dev_days ? sc.dev_days + "天" : ""}} ${{sc.dev_roi !== null && sc.dev_roi !== undefined ? fmtPct(sc.dev_roi) : ""}}`;
    const vTag = `留出盲测 ${{sc.vir_days ? sc.vir_days + "天" : ""}} ${{sc.vir_roi !== null && sc.vir_roi !== undefined ? fmtPct(sc.vir_roi) : ""}}`;
    topLabels =
      `<text x="${{padL + 4}}" y="16" fill="${{devCol}}" font-size="10.5" font-weight="700">${{esc(dTag)}}</text>` +
      `<text x="${{W - padR - 4}}" y="16" text-anchor="end" fill="${{virCol}}" font-size="10.5" font-weight="700">${{esc(vTag)}}</text>`;
  }} else {{
    const allPts = vals.map((v, i) => `${{xOf(i).toFixed(1)}},${{yOf(v).toFixed(1)}}`).join(" ");
    const c = vals[vals.length - 1] >= vals[0] ? css("--pos") : css("--neg");
    zones = `<rect x="${{padL}}" y="${{padT}}" width="${{plotW}}" height="${{plotH}}" fill="${{css('--surface-alt')}}" opacity="0.65"/>`;
    paths = `<polyline fill="none" stroke="${{c}}" stroke-width="2.3" stroke-linejoin="round" points="${{allPts}}"/>`;
    const dTag = `历史回测 ${{sc.dev_days ? sc.dev_days + "天" : ""}} ${{sc.dev_roi !== null && sc.dev_roi !== undefined ? fmtPct(sc.dev_roi) : ""}}`;
    topLabels = `<text x="${{padL + 4}}" y="16" fill="${{c}}" font-size="10.5" font-weight="700">${{esc(dTag)}}</text>`;
  }}

  const baseLine = `<line x1="${{padL}}" y1="${{startY.toFixed(1)}}" x2="${{W - padR}}" y2="${{startY.toFixed(1)}}" stroke="${{mutedCol}}" stroke-opacity="0.35" stroke-width="1" stroke-dasharray="3,3"/>`;
  const dStart = sc.start_date ? String(sc.start_date).slice(0, 10) : "";
  const dSplit = sc.split_date ? ("锁死 " + String(sc.split_date).slice(2, 10)) : "";
  const dEnd = sc.end_date ? String(sc.end_date).slice(0, 10) : "";
  const sxPos = splitIdx > 0 ? Math.min(W - padR - 86, Math.max(padL + 66, xOf(splitIdx))) : 0;
  const xDates =
    `<text x="${{padL + 2}}" y="${{H - 6}}" fill="${{mutedCol}}" font-size="10" font-family="ui-monospace,monospace">${{esc(dStart)}}</text>` +
    (dSplit ? `<text x="${{sxPos.toFixed(1)}}" y="${{H - 6}}" text-anchor="middle" fill="${{goldCol}}" font-size="10" font-weight="700" font-family="ui-monospace,monospace">${{esc(dSplit)}}</text>` : "") +
    `<text x="${{W - padR - 2}}" y="${{H - 6}}" text-anchor="end" fill="${{mutedCol}}" font-size="10" font-family="ui-monospace,monospace">${{esc(dEnd)}}</text>`;

  return `<svg viewBox="0 0 ${{W}} ${{H}}" width="100%" style="background:var(--surface);border-radius:10px;border:1px solid ${{borderCol}};display:block;">
    ${{zones}}${{baseLine}}${{paths}}${{splitLine}}${{topLabels}}${{xDates}}
  </svg>`;
}}

function openDrawer(slug) {{
  const r = LB.rows.find(x => x.slug === slug);
  if (!r) return;
  selectedSlug = slug;
  renderTable();
  const tl = r.timeline || {{}};
  const spanDesc = tl.dev_start && tl.vir_end
    ? `${{tl.dev_start}} ~ ${{tl.vir_end}}`
    : (tl.dev_start && tl.dev_end ? `${{tl.dev_start}} ~ ${{tl.dev_end}}` : "");
  document.getElementById("drawerTitle").textContent = r.title;
  document.getElementById("drawerSlug").textContent = [kLabel(r.kernel), tfLabel(r.timeframe), spanDesc].filter(Boolean).join(" · ");
  document.getElementById("drawerOpenLink").href = r.report_href;
  document.getElementById("drawerFootMeta").textContent = `${{lLabel(r.light)}} · ${{kLabel(r.kernel)}}`;

  const body = document.getElementById("drawerBody");
  let htmlStr = `<div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px;">
    <span class="badge b-${{esc(String(r.light).toLowerCase())}}">${{esc(lLabel(r.light))}}</span>
    <span class="badge b-${{esc(String(r.tone).toLowerCase())}}">${{esc(r.label_zh)}}</span>
  </div>`;

  if (r.is_gated) {{
    const bBadges = (r.barrier_codes || []).map(c => `<code style="margin-right:5px;display:inline-block;margin-bottom:4px;">${{esc(c)}}</code>`).join("");
    htmlStr += `<div style="background:var(--neg-bg);border:1px solid var(--neg);border-radius:10px;padding:12px;margin:10px 0;">
      <div style="font-weight:700;color:var(--neg);margin-bottom:4px;">无法复现 · 诚实停手（未伪造净值曲线）</div>
      <div style="font-size:12.5px;margin-bottom:8px;">${{esc(r.rationale || "缺少必需数据或规则过于主观，按纪律停止模拟。")}}</div>
      <div>${{bBadges}}</div>
    </div>`;
  }} else {{
    htmlStr += buildDrawerChartSvg(r);
    const devLbl = tl.dev_short ? `历史回测（${{tl.dev_short}} · ${{tl.dev_days}}天）` : "历史回测 · 超额年化";
    const virLbl = tl.vir_short ? `留出盲测（${{tl.vir_short}} · ${{tl.vir_days}}天）` : "留出盲测 · 超额年化";
    htmlStr += `<div class="mini-kpis">
      <div class="mkpi">
        <div class="ml">${{esc(devLbl)}}</div>
        <div class="mv ${{numCls(r.dev_excess_cagr)}}">${{fmtPct(r.dev_excess_cagr)}}</div>
        <div class="ms">夏普 <strong class="${{numCls(r.dev_sharpe_ex)}}">${{fmtNum(r.dev_sharpe_ex)}}</strong> · 区间收益 ${{fmtPct(r.dev_roi)}}</div>
      </div>
      <div class="mkpi">
        <div class="ml">${{esc(virLbl)}}</div>
        <div class="mv ${{numCls(r.vir_excess_cagr)}}">${{fmtPct(r.vir_excess_cagr)}}</div>
        <div class="ms">夏普 <strong class="${{numCls(r.vir_sharpe_ex)}}">${{fmtNum(r.vir_sharpe_ex)}}</strong> · 区间收益 ${{fmtPct(r.vir_roi)}}</div>
      </div>
      <div class="mkpi">
        <div class="ml">历史 / 盲测最惨盘中回撤</div>
        <div class="mv neg">${{fmtPct(r.dev_mdd, false)}} <span class="muted" style="font-size:13px;">/</span> ${{fmtPct(r.vir_mdd, false)}}</div>
        <div class="ms">按盘中 K 线极值计算</div>
      </div>
      <div class="mkpi">
        <div class="ml">成交笔数 &amp; 防过拟合度</div>
        <div class="mv">历史 ${{r.dev_trades ?? 0}} · 盲测 ${{r.vir_trades ?? 0}} 笔</div>
        <div class="ms">防过拟合可信度 <strong class="${{dsrCls(r.batch_dsr_eff)}}">${{fmtDsrPct(r.batch_dsr_eff)}}</strong></div>
      </div>
    </div>`;
  }}

  if (r.audit_notes && r.audit_notes.length) {{
    htmlStr += r.audit_notes.map(n => `<div style="background:var(--warn-bg);border:1px solid var(--warn);border-radius:8px;padding:9px 11px;font-size:12px;margin:8px 0;">${{esc(n)}}</div>`).join("");
  }}
  if (r.warnings && r.warnings.length) {{
    htmlStr += `<div style="margin:10px 0;"><div class="muted" style="font-size:11.5px;font-weight:700;margin-bottom:5px;">风险与数据提醒</div>` +
      r.warnings.map(w => `<div style="font-size:12px;margin-bottom:4px;">• <strong>${{esc(warnLabel(w))}}</strong> <code style="font-size:10.5px;">${{esc(w)}}</code></div>`).join("") + `</div>`;
  }}
  if (r.explicit_rules && r.explicit_rules.length) {{
    htmlStr += `<div style="margin-top:12px;"><div class="muted" style="font-size:11.5px;font-weight:700;margin-bottom:5px;">原文核心买卖规则</div><ul style="margin:0;padding-left:18px;font-size:12.5px;">` +
      r.explicit_rules.map(x => `<li style="margin-bottom:4px;">${{esc(x)}}</li>`).join("") + `</ul></div>`;
  }}
  body.innerHTML = htmlStr;
  document.getElementById("drawerBackdrop").classList.add("open");
  document.getElementById("previewDrawer").classList.add("open");
  document.getElementById("previewDrawer").setAttribute("aria-hidden", "false");
}}
function closeDrawer() {{
  document.getElementById("drawerBackdrop").classList.remove("open");
  document.getElementById("previewDrawer").classList.remove("open");
  document.getElementById("previewDrawer").setAttribute("aria-hidden", "true");
}}
document.addEventListener("keydown", e => {{ if (e.key === "Escape") closeDrawer(); }});

function setStatusFilter(val) {{
  statusFilter = val;
  document.querySelectorAll("#statusFilterBar .pill").forEach(b => b.classList.toggle("active", b.dataset.status === val));
  document.querySelectorAll("#funnelBar .fstep").forEach(b => b.classList.toggle("active", b.dataset.bucket === val));
  renderTable();
}}
function resetFilters() {{
  statusFilter = "ALL"; kernelFilter = "ALL"; searchQuery = ""; sortCol = "default"; sortDir = "desc";
  document.getElementById("searchInp").value = "";
  const sel = document.getElementById("sortSelect");
  if (sel) sel.value = "default";
  document.querySelectorAll("#statusFilterBar .pill").forEach(b => b.classList.toggle("active", b.dataset.status === "ALL"));
  document.querySelectorAll("#kernelFilterBar .pill").forEach(b => b.classList.toggle("active", b.dataset.kernel === "ALL"));
  document.querySelectorAll("#funnelBar .fstep").forEach(b => b.classList.toggle("active", b.dataset.bucket === "ALL"));
  renderTable();
}}

// Bind controls
document.querySelectorAll("#funnelBar .fstep-hit").forEach(btn => {{
  btn.addEventListener("click", () => setStatusFilter(btn.dataset.bucket));
}});
document.querySelectorAll("#statusFilterBar .pill").forEach(btn => {{
  btn.addEventListener("click", () => setStatusFilter(btn.dataset.status));
}});
document.querySelectorAll("#kernelFilterBar .pill").forEach(btn => {{
  btn.addEventListener("click", () => {{
    kernelFilter = btn.dataset.kernel;
    document.querySelectorAll("#kernelFilterBar .pill").forEach(b => b.classList.toggle("active", b.dataset.kernel === kernelFilter));
    renderTable();
  }});
}});
document.getElementById("searchInp").addEventListener("input", ev => {{
  searchQuery = ev.target.value || "";
  renderTable();
}});
document.getElementById("sortSelect").addEventListener("change", ev => {{
  sortCol = ev.target.value || "default";
  sortDir = "desc";
  renderTable();
}});
document.querySelectorAll("#scatterMetricGroup .seg").forEach(btn => {{
  btn.addEventListener("click", () => {{
    scatterMetric = btn.dataset.metric;
    document.querySelectorAll("#scatterMetricGroup .seg").forEach(b => b.classList.toggle("active", b === btn));
    drawScatter();
  }});
}});
document.querySelectorAll("th.sortable").forEach(th => {{
  th.addEventListener("click", () => {{
    const col = th.dataset.sort;
    if (sortCol === col) sortDir = sortDir === "desc" ? "asc" : "desc";
    else {{ sortCol = col; sortDir = "desc"; }}
    const sel = document.getElementById("sortSelect");
    if (sel) sel.value = Array.from(sel.options).some(o => o.value === sortCol) ? sortCol : "default";
    renderTable();
  }});
}});

bindScatterEvents();
drawScatter();
renderTable();
</script>
</body>
</html>
"""


def render_leaderboard_report(
    audit_root: str | Path,
    out_path: str | Path | None = None,
    rf_annual_pct: float = 4.0,
    also_render_children: bool = True,
) -> dict[str, Any]:
    """Generate `leaderboard.html` for an audit root and (by default) all child `<slug>/report.html` files."""
    root = Path(audit_root)
    lb_path = Path(out_path) if out_path else (root / "leaderboard.html")
    batch_view = load_batch_audit_view(root, rf_annual_pct=rf_annual_pct)
    lb_path.parent.mkdir(parents=True, exist_ok=True)
    lb_path.write_text(render_leaderboard_html(batch_view), encoding="utf-8")

    child_reports: list[str] = []
    if also_render_children:
        for view in batch_view["_views"]:
            view["has_parent_leaderboard"] = True
            c_root = Path(view["pkg_dir"])
            share_svg = (
                (c_root / "share-card.svg").read_text(encoding="utf-8")
                if (c_root / "share-card.svg").exists()
                else render_view_card_svg(view)
            )
            c_out = c_root / "report.html"
            c_out.write_text(render_strategy_html(view, share_svg=share_svg), encoding="utf-8")
            child_reports.append(str(c_out))

    return {
        "leaderboard_path": str(lb_path),
        "children_rendered": len(child_reports),
        "child_reports": child_reports,
        "funnel": batch_view["funnel"],
        "batch_dsr": batch_view["batch_dsr"],
    }
