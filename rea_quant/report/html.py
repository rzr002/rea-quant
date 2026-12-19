"""Self-contained zero-CDN offline interactive editorial HTML report generator (`v0.7.0`)."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from rea_quant import __version__
from rea_quant.report.card import render_share_card_svg, render_view_card_svg
from rea_quant.report.glossary import (
    CLAIMED_KEY_LABELS_ZH,
    GLOSSARY_CSS,
    GLOSSARY_HTML,
    GLOSSARY_JS,
    SPEC_KEY_LABELS_ZH,
    WARNING_LABELS_ZH,
    format_spec_val_zh,
    freq_tier_label_zh,
    glossary_json_for_script,
    kernel_label_zh,
    light_label_zh,
    mode_label_zh,
    render_timeline_strip_html,
    term_help_btn,
)
from rea_quant.report.loader import load_strategy_view
from rea_quant.schema import LedgerBundle


def _safe_json_for_script(obj: Any) -> str:
    """Serialize JSON safely for embedding inside an HTML `<script>` tag (zero XSS breakout)."""
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=str)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _fmt_pct(val: Any, signed: bool = True, digits: int = 2) -> str:
    if val is None:
        return "—"
    try:
        v = float(val)
        if not (v == v):
            return "—"
        return f"{v:+.{digits}f}%" if signed else f"{v:.{digits}f}%"
    except Exception:
        return _esc(val)


def _fmt_num(val: Any, digits: int = 2, suffix: str = "") -> str:
    if val is None:
        return "—"
    try:
        v = float(val)
        if not (v == v):
            return "—"
        return f"{v:.{digits}f}{suffix}"
    except Exception:
        return _esc(val)


_WARNING_LABELS = WARNING_LABELS_ZH


def render_strategy_html(view: dict[str, Any], share_svg: str | None = None) -> str:
    """Render a single self-contained offline interactive HTML page from a normalized strategy view."""
    title = view["title"]
    slug = view["slug"]
    feas = view["feasibility"]
    status = view["status"]
    lockbox = view["lockbox"]
    dev = view.get("dev")
    virgin = view.get("virgin")
    rf_pct = float(view.get("rf_annual_pct", 4.0))
    is_gated = bool(status.get("is_gated")) and dev is None and virgin is None
    has_lb = bool(view.get("has_parent_leaderboard"))
    forensics = view.get("forensics")

    light = feas["traffic_light"]
    light_cls = {
        "GREEN": "light-green",
        "YELLOW": "light-yellow",
        "RED": "light-red",
        "BLACK": "light-black",
    }.get(light, "light-muted")

    seal_tone = status.get("tone", "muted")
    seal_sha = (lockbox.get("freeze_sha256") or "")[:10]
    seal_sub = f"SHA-256 · {seal_sha}" if seal_sha else (status.get("label_en") or "")

    # Build top meta chips (plain Chinese first, technical code on hover)
    chips: list[str] = [
        f"<span class='chip'>{_esc('实盘交割单审计' if view['source_mode'] == 'ledger' else '公开规则复现审计')}</span>",
    ]
    if view.get("kernel"):
        chips.append(
            f"<span class='chip' title='{_esc(view['kernel'])}'>{_esc(kernel_label_zh(view['kernel']))}</span>"
        )
    if view.get("timeframe") and view["timeframe"] != "auto":
        chips.append(f"<span class='chip chip-mono'>K线周期 {_esc(view['timeframe'])}</span>")
    if view.get("mode") and view["mode"] != "auto":
        chips.append(f"<span class='chip' title='{_esc(view['mode'])}'>{_esc(mode_label_zh(view['mode']))}</span>")
    if lockbox.get("frequency_tier"):
        chips.append(
            f"<span class='chip' title='{_esc(lockbox['frequency_tier'])}'>{_esc(freq_tier_label_zh(lockbox['frequency_tier']))}</span>"
        )
    chips.append(f"<span class='chip'>无风险基准 {_fmt_num(rf_pct, 1, '%')}{term_help_btn('rf')}</span>")
    author = (view.get("source_meta") or {}).get("author_or_channel")
    if author:
        chips.append(f"<span class='chip'>来源：{_esc(author)}</span>")

    # Audit notes & warning pills
    audit_banners: list[str] = []
    for note in status.get("audit_notes") or []:
        audit_banners.append(f"<div class='callout callout-warn'><strong>复审提示：</strong> {_esc(note)}</div>")
    for w in view.get("warnings") or []:
        zh, desc = _WARNING_LABELS.get(w, (w, ""))
        audit_banners.append(
            f"<div class='callout callout-alert'><strong>{_esc(zh)}</strong> "
            + (f"<span>— {_esc(desc)}</span> " if desc else "")
            + f"<code class='warn-code'>{_esc(w)}</code></div>"
        )
    banners_html = "".join(audit_banners)

    # Claimed vs Replicated table (works for both gated and replicated!)
    tl = view.get("timeline") or {}
    dev_short_lbl = f" ({tl['dev_short']})" if tl.get("dev_short") else ""
    vir_short_lbl = f" ({tl['vir_short']})" if tl.get("vir_short") else ""

    def _clean_claimed_val(val: Any) -> str:
        s = "" if val is None else str(val).strip()
        if not s or s.lower() in ("na", "n/a", "none", "null", "unknown"):
            return "未披露"
        return s

    def _fmt_fee_zh(raw_fee: Any) -> str:
        s = str(raw_fee or "").strip()
        if not s:
            return "挂单 0.02% · 吃单 0.05% · 滑点 0.05% + 资金费率"
        if "maker=2.0bps" in s and "taker=5.0bps" in s and "slip=5.0bps" in s:
            return "挂单 0.02% · 吃单 0.05% · 滑点 0.05% + 资金费率"
        return s

    def _fmt_trades_cell(hl_dict: dict[str, Any]) -> str:
        tot_n = int(hl_dict.get("trades_count") or 0)
        rt_n = int(hl_dict.get("closed_roundtrips") or 0)
        if tot_n == rt_n or rt_n == 0:
            return f"{tot_n} 笔"
        return f"{tot_n} 笔（含 {tot_n - rt_n} 笔期末强平）"

    claimed = view.get("claimed_performance") or {}
    claimed_html = ""
    if claimed:
        dhl = (dev or {}).get("headline") or {}
        vhl = (virgin or {}).get("headline") or {}
        dwin = (dev or {}).get("window") or {}
        vwin = (virgin or {}).get("window") or {}
        if is_gated:
            disclosed_rows: list[str] = []
            undisclosed_lbls: list[str] = []
            for k, v in claimed.items():
                lbl_zh = CLAIMED_KEY_LABELS_ZH.get(str(k), str(k))
                cleaned = _clean_claimed_val(v)
                if cleaned == "未披露":
                    undisclosed_lbls.append(lbl_zh)
                else:
                    disclosed_rows.append(f"<tr><td class='nowrap'><strong>{_esc(lbl_zh)}</strong></td><td>{_esc(cleaned)}</td></tr>")
            cl_rows = "".join(disclosed_rows) or "<tr><td colspan='2' class='muted'>原文未提供可核对的量化业绩数字。</td></tr>"
            undisc_note = (
                f"<p class='muted small' style='margin:10px 0 0;'>原文未披露项目：{_esc('、'.join(undisclosed_lbls))}</p>"
                if undisclosed_lbls
                else ""
            )
            claimed_html = f"""
            <section class="panel">
              <div class="panel-head">
                <h2>原文宣称表现 <span class="sub">仅记录原文自述，因数据受限未作回测验证</span></h2>
                <span class="badge badge-warn">未回测验证</span>
              </div>
              <div class="table-wrap">
                <table><thead><tr><th>宣称项目</th><th>原文自述内容</th></tr></thead><tbody>{cl_rows}</tbody></table>
              </div>
              {undisc_note}
            </section>"""
        else:
            dev_win_str = (
                f"{tl['dev_start']} ~ {tl['dev_end']}（{dwin.get('effective_eval_days', tl.get('dev_days', '—'))} 有效天）"
                if (dev and tl.get("dev_start") and tl.get("dev_end"))
                else (f"{dwin.get('effective_eval_days', dwin.get('calendar_days', '—'))} 个有效天" if dev else "—")
            )
            vir_win_str = (
                f"{tl['vir_start']} ~ {tl['vir_end']}（{vwin.get('effective_eval_days', tl.get('vir_days', '—'))} 有效天）"
                if (virgin and tl.get("vir_start") and tl.get("vir_end"))
                else (f"{vwin.get('effective_eval_days', vwin.get('calendar_days', '—'))} 个有效天" if virgin else "—")
            )
            cvr_rows = [
                ("统计区间", _clean_claimed_val(claimed.get("window")), dev_win_str, vir_win_str),
                ("区间总收益", _clean_claimed_val(claimed.get("roi_pct")), _fmt_pct(dhl.get("roi_pct")) if dev else "—", _fmt_pct(vhl.get("roi_pct")) if virgin else "—"),
                (
                    "年化 / 超额年化",
                    _clean_claimed_val(claimed.get("cagr_pct")),
                    f"{_fmt_pct(dhl.get('cagr_pct'))}（超额 {_fmt_pct(dhl.get('excess_cagr_pct'))}）" if dev else "—",
                    f"{_fmt_pct(vhl.get('cagr_pct'))}（超额 {_fmt_pct(vhl.get('excess_cagr_pct'))}）" if virgin else "—",
                ),
                (
                    "超额 / 原始夏普",
                    _clean_claimed_val(claimed.get("sharpe")),
                    f"{_fmt_num(dhl.get('sharpe_excess_ann'))} / {_fmt_num(dhl.get('sharpe_ann'))}" if dev else "—",
                    f"{_fmt_num(vhl.get('sharpe_excess_ann'))} / {_fmt_num(vhl.get('sharpe_ann'))}" if virgin else "—",
                ),
                (
                    "最惨盘中回撤",
                    _clean_claimed_val(claimed.get("mdd_pct")),
                    _fmt_pct(dhl.get("peak_intraday_mdd_pct"), signed=False) if dev else "—",
                    _fmt_pct(vhl.get("peak_intraday_mdd_pct"), signed=False) if virgin else "—",
                ),
                (
                    "胜率",
                    _clean_claimed_val(claimed.get("win_rate")),
                    f"{float(dhl.get('win_rate', 0.0)) * 100:.1f}%" if dev else "—",
                    f"{float(vhl.get('win_rate', 0.0)) * 100:.1f}%" if virgin else "—",
                ),
                (
                    "成交笔数",
                    _clean_claimed_val(claimed.get("trades_count")),
                    _fmt_trades_cell(dhl) if dev else "—",
                    _fmt_trades_cell(vhl) if virgin else "—",
                ),
                (
                    "费用与执行假设",
                    _clean_claimed_val(claimed.get("fee_assumption")),
                    _fmt_fee_zh(((dev or {}).get("claimed_vs_replicated") or {}).get("replicated", {}).get("fee_model")),
                    "次根 K 线开盘成交（防偷看未来）" if virgin else "—",
                ),
            ]
            cvr_trs = "".join(
                f"<tr><td class='nowrap'>{_esc(lbl)}</td><td class='mono'>{_esc(c_v)}</td>"
                f"<td class='mono'><strong>{_esc(d_v)}</strong></td><td class='mono'><strong>{_esc(v_v)}</strong></td></tr>"
                for lbl, c_v, d_v, v_v in cvr_rows
            )
            notes_line = f"<p class='muted small' style='margin:10px 0 0;'>原文备注：{_esc(claimed['notes'])}</p>" if claimed.get("notes") else ""
            claimed_html = f"""
            <section class="panel">
              <div class="panel-head">
                <h2>原文宣称 vs 实测复现对照 <span class="sub">把原文给出的宣传数据与真实扣费回测摆在一起对比</span></h2>
              </div>
              <div class="table-wrap">
                <table>
                  <thead><tr><th class="nowrap">对比项</th><th>原文宣称</th><th>历史回测{_esc(dev_short_lbl)}{term_help_btn('dev_phase')}</th><th>留出盲测{_esc(vir_short_lbl)}{term_help_btn('virgin_phase')}</th></tr></thead>
                  <tbody>{cvr_trs}</tbody>
                </table>
              </div>
              {notes_line}
            </section>"""

    # Rule provenance & dual spec section (omit empty right panel / empty tables — zero dead white void!)
    prov = view["rule_provenance"]
    exp_lis = "".join(f"<li>{_esc(r)}</li>" for r in prov["explicit_rules"]) or "<li class='muted'>原文未给出可机械化公式规则。</li>"
    inferred_block = ""
    if prov["inferred_params"]:
        inf_trs = "".join(
            f"<tr><td><code>{_esc(k if str(k).endswith('~') else f'{k}~')}</code></td><td>{_esc(v)}</td></tr>"
            for k, v in prov["inferred_params"].items()
        )
        inferred_block = (
            "<h3 class='sec-h'>复现时补齐的假设参数（带 <code>~</code> 标记）</h3>"
            f"<div class='table-wrap'><table><thead><tr><th>假设参数</th><th>采用值 / 依据</th></tr></thead><tbody>{inf_trs}</tbody></table></div>"
        )
    gaps_block = ""
    if prov["unresolved_gaps"]:
        gap_lis = "".join(f"<li>{_esc(g)}</li>" for g in prov["unresolved_gaps"])
        gaps_block = f"<h3 class='sec-h'>仍未解决的盲区</h3><ul class='clean-list muted'>{gap_lis}</ul>"

    ds_f = view["dual_spec"].get("faithful_spec") or {}
    ds_h = view["dual_spec"].get("hardened_spec") or {}
    ds_keys = [k for k in dict.fromkeys([*ds_f.keys(), *ds_h.keys()]) if k != "description"]
    dual_rows_html: list[str] = []
    for k in ds_keys:
        vf_str = format_spec_val_zh(ds_f.get(k))
        vh_str = format_spec_val_zh(ds_h.get(k))
        if vf_str == "—" and vh_str == "—":
            continue
        k_lbl = SPEC_KEY_LABELS_ZH.get(str(k), str(k))
        dual_rows_html.append(
            f"<tr><td title='{_esc(k)}'>{_esc(k_lbl)}</td><td class='mono'>{_esc(vf_str)}</td><td class='mono'>{_esc(vh_str)}</td></tr>"
        )
    kp_dict = view["dual_spec"].get("kernel_params") or {}
    kp_pretty = _esc(json.dumps(kp_dict, indent=2, ensure_ascii=False))

    rules_panel = f"""
      <div class="panel">
        <div class="panel-head"><h2>策略规则拆解 <span class="sub">分清「原文明确说的」与「复现时补齐的假设」</span></h2></div>
        <h3 class="sec-h">原文明确规则</h3>
        <ul class="clean-list">{exp_lis}</ul>
        {inferred_block}
        {gaps_block}
      </div>"""

    if not is_gated and (dual_rows_html or kp_dict):
        dual_table = (
            f"<div class='table-wrap'><table><thead><tr><th>风控 / 执行项</th><th>原版复现</th><th>生产加固版</th></tr></thead><tbody>{''.join(dual_rows_html)}</tbody></table></div>"
            if dual_rows_html
            else "<p class='muted small' style='margin:0;'>本策略原版与加固版风控参数一致，下方可查看完整执行参数。</p>"
        )
        provenance_html = f"""
        <section class="grid2">
          {rules_panel}
          <div class="panel">
            <div class="panel-head"><h2>原版复现 vs 生产加固对照{term_help_btn('dual_spec')}</h2></div>
            {dual_table}
            <details style="margin-top:14px;">
              <summary class="details-sum">展开底层执行参数 JSON（进阶查看）</summary>
              <pre class="code-box">{kp_pretty}</pre>
            </details>
          </div>
        </section>"""
    else:
        provenance_html = rules_panel

    # Visual Timeline Strip (right under Hero so dates & split are obvious in 1 second!)
    timeline_html = (
        ""
        if is_gated
        else render_timeline_strip_html(
            dev_start=tl.get("dev_start"),
            dev_end=tl.get("dev_end"),
            dev_days=int(tl.get("dev_days") or 0),
            vir_start=tl.get("vir_start"),
            vir_end=tl.get("vir_end"),
            vir_days=int(tl.get("vir_days") or 0),
            warmup_days=int(tl.get("warmup_days") or 0),
        )
    )

    # Main content body: either Honest Stop-Gate Card (RED/BLACK) OR Full Interactive Quant Dashboard
    if is_gated:
        barrier_cards = "".join(
            f"""<div class="barrier-card {'barrier-gap' if b['is_tool_gap'] else 'barrier-inst'}">
              <div class="barrier-top">
                <div class="barrier-zh">{_esc(b['title_zh'])}</div>
                <span class="badge {'badge-warn' if b['is_tool_gap'] else 'badge-neg'}">{'策略机制暂不支持' if b['is_tool_gap'] else '机构/数据硬壁垒'}</span>
              </div>
              <div class="barrier-en muted">{_esc(b['desc_en'])}</div>
              <div class="barrier-code-row"><code class="muted">{_esc(b['code'])}</code></div>
            </div>"""
            for b in feas["barriers"]
        ) or "<div class='muted'>未提供具体拦截原因。</div>"
        stop_heading = (
            "规则过于主观，无法写成量化程序（已诚实拒跑）"
            if light == "BLACK"
            else ("当前引擎暂未内置该专属指标（可另行写脚本复现）" if status.get("only_tool_gap") else "因缺失机构级数据，已诚实停手（不画假曲线）")
        )
        main_sections_html = f"""
        <section class="stop-gate stop-{_esc(seal_tone)}">
          <div class="stop-header">
            <span class="light-pill {light_cls}" title="{_esc(light)} · {_esc(feas['tier'])}">{_esc(light_label_zh(light))}</span>
            <h2>{_esc(stop_heading)}</h2>
          </div>
          <p class="stop-rationale">{_esc(feas['rationale'] or '该策略未满足普通 K 线因果复现前提，已按纪律停手，绝不伪造净值曲线。')}</p>
          <div class="barrier-grid">{barrier_cards}</div>
          <div class="stop-footnote">
            诚实停手原则：对缺失盘口深度 / 期权曲面 / 外部专有源 / 明确公式的策略绝不绘制假净值曲线。
          </div>
        </section>
        {claimed_html}
        {provenance_html}
        """
    else:
        # Build 3x2 KPI cards (generous breathing room, single bold focal number, exact dates!)
        pri = dev or virgin or {}
        phl = pri.get("headline") or {}
        vhl = (virgin or {}).get("headline") or {}
        pdsr = pri.get("dsr") or {}
        crit = lockbox.get("pass_criteria") or {}
        mdd_cap = crit.get("max_intraday_mdd_pct")

        def _val_cls(v: Any, pos_good: bool = True) -> str:
            if v is None:
                return ""
            try:
                f = float(v)
                if f > 0:
                    return "pos" if pos_good else "neg"
                if f < 0:
                    return "neg" if pos_good else "pos"
            except Exception:
                pass
            return ""

        dev_tag_s = f"历史回测{dev_short_lbl}" if dev else f"留出盲测{vir_short_lbl}"
        vir_exc_line = (
            f"<div class='kpi-sub'>留出盲测{_esc(vir_short_lbl)}：<strong class='{_val_cls(vhl.get('excess_cagr_pct'))}'>{_fmt_pct(vhl.get('excess_cagr_pct'))}</strong> · 区间收益 {_fmt_pct(vhl.get('roi_pct'))}</div>"
            if (dev and virgin)
            else f"<div class='kpi-sub'>未扣基准年化 {_fmt_pct(phl.get('cagr_pct'))} · 区间收益 {_fmt_pct(phl.get('roi_pct'))}</div>"
        )
        vir_sr_line = (
            f"<div class='kpi-sub'>留出盲测{_esc(vir_short_lbl)}：<strong class='{_val_cls(vhl.get('sharpe_excess_ann'))}'>{_fmt_num(vhl.get('sharpe_excess_ann'))}</strong> · 对数夏普 {_fmt_num(phl.get('sharpe_log_excess_ann'))}</div>"
            if (dev and virgin)
            else f"<div class='kpi-sub'>对数夏普 {_fmt_num(phl.get('sharpe_log_excess_ann'))} · 未扣基准 {_fmt_num(phl.get('sharpe_ann'))}</div>"
        )
        mdd_sub = f"收盘口径回撤 {_fmt_pct(phl.get('realized_mdd_pct'), signed=False)}"
        if dev and virgin:
            mdd_sub = f"盲测最惨 {_fmt_pct(vhl.get('peak_intraday_mdd_pct'), signed=False)} · 历史收盘口径 {_fmt_pct(phl.get('realized_mdd_pct'), signed=False)}"
        if mdd_cap is not None:
            mdd_sub += f" · 红线 {_fmt_pct(mdd_cap, signed=False)}"

        dsr_val = pdsr.get("dsr_conservative_n_eff_corr")
        if dsr_val is None:
            dsr_val = pdsr.get("dsr_conservative")
        dsr_pct_str = f"{float(dsr_val) * 100:.1f}%" if dsr_val is not None else "—"
        mintrl_val = pdsr.get("min_trl_hac_n_eff_corr") or pdsr.get("min_trl_n_eff_corr") or pdsr.get("min_trl_periods")
        mintrl_str = f"{float(mintrl_val):.0f}天" if mintrl_val is not None else "∞"
        dsr_sub_html = (
            f"独立试验 {_esc(_fmt_num(pdsr.get('n_eff_corr'), 1))} / {_esc(pdsr.get('n_raw', 1))} · "
            f"<span class='nowrap'>最少需验 {_esc(mintrl_str)}{term_help_btn('mintrl')}</span>"
        )

        trades_sub = (
            f"留出盲测 {vhl.get('closed_roundtrips', 0)} 笔 · 持仓占比 {_fmt_num(vhl.get('exposure_pct'), 1, '%')} · 历史持仓 {_fmt_num(phl.get('exposure_pct'), 1, '%')}"
            if (dev and virgin)
            else f"活跃 {phl.get('active_days', 0)} 天 · 持仓占比 {_fmt_num(phl.get('exposure_pct'), 1, '%')}"
        )
        attrib_sub = (
            f"年化波动 {_fmt_num(phl.get('ann_vol_pct'), 1, '%')} · 价差 {_fmt_pct(phl.get('gross_price_pnl_pct'))} · 费 {_fmt_pct(phl.get('fee_drag_pct'))} · 资费 {_fmt_pct(phl.get('funding_pnl_pct'))}"
        )

        kpis_html = f"""
        <section class="kpis">
          <div class="kpi">
            <div class="kpi-lbl">{_esc(dev_tag_s)} · 超额年化{term_help_btn('excess_cagr')}</div>
            <div class="kpi-val {_val_cls(phl.get('excess_cagr_pct'))}">{_fmt_pct(phl.get('excess_cagr_pct'))}</div>
            {vir_exc_line}
          </div>
          <div class="kpi">
            <div class="kpi-lbl">{_esc(dev_tag_s)} · 超额夏普{term_help_btn('excess_sharpe')}</div>
            <div class="kpi-val {_val_cls(phl.get('sharpe_excess_ann'))}">{_fmt_num(phl.get('sharpe_excess_ann'))}</div>
            {vir_sr_line}
          </div>
          <div class="kpi">
            <div class="kpi-lbl">最惨盘中回撤{term_help_btn('intraday_mdd')}</div>
            <div class="kpi-val neg">{_fmt_pct(phl.get('peak_intraday_mdd_pct'), signed=False)}</div>
            <div class="kpi-sub">{_esc(mdd_sub)}</div>
          </div>
          <div class="kpi">
            <div class="kpi-lbl">防过拟合可信度{term_help_btn('batch_dsr')}</div>
            <div class="kpi-val {'pos' if (dsr_val or 0) >= 0.95 else ('warn' if (dsr_val or 0) >= 0.5 else 'neg')}">{dsr_pct_str}</div>
            <div class="kpi-sub">{dsr_sub_html}</div>
          </div>
          <div class="kpi">
            <div class="kpi-lbl">完整成交 / 胜率 · 盈亏比{term_help_btn('trades_count')}</div>
            <div class="kpi-val">{phl.get('closed_roundtrips', phl.get('trades_count', 0))} 笔 <span class="kpi-mini">胜率 {float(phl.get('win_rate', 0.0))*100:.0f}% · {_fmt_num(phl.get('payoff_ratio'), 1, 'x')}</span></div>
            <div class="kpi-sub">{_esc(trades_sub)}</div>
          </div>
          <div class="kpi">
            <div class="kpi-lbl">收益回撤比 &amp; 成本拆解{term_help_btn('calmar')}</div>
            <div class="kpi-val {_val_cls(phl.get('calmar_excess'))}">{_fmt_num(phl.get('calmar_excess'))}</div>
            <div class="kpi-sub">{_esc(attrib_sub)}</div>
          </div>
        </section>"""

        # Optional Ledger Forensics section if forensics.json exists
        ledger_html = ""
        if isinstance(forensics, dict) and forensics.get("botness"):
            bot = forensics["botness"]
            fhl = (forensics.get("forensics") or {}).get("headline") or {}
            obs = forensics.get("observability") or {}
            decomp = forensics.get("decomposition") or {}
            ks_html = "".join(
                f"<div class='callout callout-alert'><strong>{_esc(k.get('code'))}</strong>: {_esc(k.get('evidence'))}</div>"
                for k in (decomp.get("kill_switches") or [])
            ) or "<div class='callout callout-ok'>未触发硬性 Kill-Switch 红旗告警。</div>"
            sl_trs = "".join(
                f"<tr><td><code>{_esc(s.get('sleeve'))}</code></td><td>{s.get('positions', 0)}</td>"
                f"<td>{float(s.get('win_rate', 0))*100:.1f}%</td>"
                f"<td class='{'pos' if float(s.get('net_pnl_usd', 0))>=0 else 'neg'}'>${float(s.get('net_pnl_usd', 0)):+,.2f}</td>"
                f"<td>{float(s.get('pnl_share', 0))*100:.1f}%</td></tr>"
                for s in (bot.get("sleeves") or [])
            )
            axes_bars = "".join(
                f"<div class='axis-row'><span class='axis-lbl'>{_esc(str(k).replace('_', ' '))}</span>"
                f"<div class='axis-track'><div class='axis-fill' style='width:{min(100, max(0, float(v)/25.0*100)):.1f}%'></div></div>"
                f"<span class='axis-val mono'>{float(v):.1f}</span></div>"
                for k, v in sorted((bot.get("evidence_breakdown") or {}).items(), key=lambda kv: kv[1], reverse=True)
            )
            ledger_html = f"""
            <section class="grid2">
              <div class="panel">
                <div class="panel-head">
                  <h2>交割单程序化指纹 <span class="sub">Ledger Bot-ness · {float(bot.get('bot_score', 0)):.0f}/100 ({_esc(bot.get('verdict'))})</span></h2>
                  <span class="chip chip-mono">Obs: {_esc(obs.get('verdict', 'na'))}</span>
                </div>
                <div class="muted small" style="margin-bottom:10px;">
                  实盘已平仓 {fhl.get('closed_positions', 0)} 笔 · 实盘净盈亏 ${float(fhl.get('net_pnl_usd', 0)):+,.2f} · 胜率 {float(fhl.get('win_rate', 0))*100:.1f}% · 实盘日夏普 {_fmt_num(fhl.get('daily_sharpe_ann'))}
                </div>
                {axes_bars}
                <div style="margin-top:12px;">{ks_html}</div>
              </div>
              <div class="panel">
                <div class="panel-head"><h2>子策略分桶归因 <span class="sub">Sub-Sleeve Attribution</span></h2></div>
                <div class="table-wrap">
                  <table><thead><tr><th>Sleeve</th><th>笔数</th><th>胜率</th><th>净盈亏</th><th>占比</th></tr></thead><tbody>{sl_trs}</tbody></table>
                </div>
              </div>
            </section>"""

        has_vir_attr = "" if virgin else "disabled"
        has_btc_attr = "" if view["series"]["has_btc"] else "disabled"
        btc_lbl = "叠加 BTC 基准" if view["series"]["has_btc"] else "BTC 基准 (无数据)"

        btc_legend = '<span><i class="dot dot-btc"></i>买入持有 BTC 对比</span>' if view["series"]["has_btc"] else ""
        btc_chk_html = (
            f'<label class="chk"><input type="checkbox" id="chkBtc" checked/> {_esc(btc_lbl)}</label>'
            if view["series"]["has_btc"]
            else '<label class="chk" style="opacity:0.45;" title="历史数据未包含 BTC 基准列"><input type="checkbox" id="chkBtc" disabled/> 暂无 BTC 对比</label>'
        )

        main_sections_html = f"""
        {timeline_html}
        {kpis_html}
        {claimed_html}
        <section class="panel chart-panel">
          <div class="panel-head">
            <div>
              <h2>资金曲线 &amp; 水下回撤{term_help_btn('warmup_band')} <span class="sub">图上直接分区展示历史回测与留出盲测，悬停看每日净值</span></h2>
            </div>
            <div class="toolbar no-print">
              <div class="seg-group" id="curveModeGroup">
                <button type="button" class="seg active" data-mode="continuous">连续曲线</button>
                <button type="button" class="seg" data-mode="cold_start" {has_vir_attr}>盲测从头重算</button>
                <button type="button" class="seg" data-mode="dev_only">只看历史</button>
                <button type="button" class="seg" data-mode="virgin_only" {has_vir_attr}>只看盲测</button>
              </div>
              {btc_chk_html}
              <label class="chk"><input type="checkbox" id="chkLog"/> 对数坐标</label>
              <label class="chk"><input type="checkbox" id="chkBands" checked/> 预热/空仓底纹</label>
            </div>
          </div>
          <div class="chart-stage" id="chartStage">
            <canvas id="eqCanvas" class="hi-canvas" style="height:315px;"></canvas>
            <canvas id="ddCanvas" class="hi-canvas" style="height:138px;margin-top:4px;"></canvas>
            <div class="crosshair-tip" id="chartTip" style="display:none;"></div>
          </div>
          <div class="legend-bar">
            <span><i class="dot dot-strat"></i>策略资金曲线</span>
            {btc_legend}
            <span><i class="dot dot-gold"></i>参数锁死 · 盲测起点</span>
            <span><i class="dot dot-vir"></i>留出盲测区间</span>
            <span><i class="dot dot-warm"></i>指标预热期</span>
            <span><i class="dot dot-cash"></i>空仓避险期</span>
          </div>
        </section>

        <section class="panel">
          <div class="panel-head">
            <h2>季度收益热力图 <span class="sub">逐季看稳定性（仅统计有效交易 ≥ 45 天的完整季度）</span></h2>
          </div>
          <div id="qHeatmapWrap"></div>
        </section>

        {ledger_html}
        {provenance_html}

        <section class="panel">
          <div class="panel-head">
            <h2>完整成交流水 <span class="sub">零截断分页检索（共 {view['trades']['total']} 笔）</span></h2>
            <div class="muted small mono" id="tradeStatsBar"></div>
          </div>
          <div class="tape-controls no-print">
            <input id="tradeSearch" class="inp" type="search" placeholder="搜索币种、做多/做空或平仓原因（如 BTCUSDT、止损）..."/>
            <select id="tradeSplit" class="sel">
              <option value="ALL">全部阶段（历史 + 盲测）</option>
              <option value="0">仅历史回测</option>
              <option value="1">仅留出盲测</option>
            </select>
            <select id="tradeDir" class="sel">
              <option value="ALL">全部方向</option>
              <option value="1">仅做多</option>
              <option value="-1">仅做空</option>
            </select>
            <select id="tradeSort" class="sel">
              <option value="idx_asc">按时间正序</option>
              <option value="idx_desc">按时间倒序</option>
              <option value="net_desc">净盈亏由高到低</option>
              <option value="net_asc">净盈亏由低到高</option>
              <option value="mae_desc">盘中最惨浮亏 ↓</option>
              <option value="ntl_desc">投入仓位 ↓</option>
            </select>
            <select id="tradePageSize" class="sel">
              <option value="50" selected>50 笔/页</option>
              <option value="100">100 笔/页</option>
              <option value="200">200 笔/页</option>
            </select>
          </div>
          <div class="table-wrap">
            <table class="tape-tbl">
              <thead>
                <tr>
                  <th>#</th><th>阶段</th><th>币种</th><th>方向</th><th>开仓时间</th><th>平仓时间</th>
                  <th class="num">开仓价</th><th class="num">平仓价</th><th class="num">投入仓位</th>
                  <th class="num">净盈亏</th><th class="num">费 / 资费</th><th class="num">最惨浮亏{term_help_btn('mae')}</th><th>平仓原因</th>
                </tr>
              </thead>
              <tbody id="tradeBody"></tbody>
            </table>
          </div>
          <div class="pager no-print" id="tradePager"></div>
        </section>
        """

    # Client JSON payload (strictly XSS-escaped!)
    client_payload = {
        "is_gated": is_gated,
        "slug": slug,
        "timeline": tl,
        "series": view["series"],
        "lockbox": {
            "freeze_sha256": lockbox.get("freeze_sha256"),
            "virgin_start_date": lockbox.get("virgin_start_date"),
            "max_intraday_mdd_pct": (lockbox.get("pass_criteria") or {}).get("max_intraday_mdd_pct"),
        },
        "quarterly_dev": (dev or {}).get("quarterly_stability") or [],
        "quarterly_virgin": (virgin or {}).get("quarterly_stability") or [],
        "trades": view["trades"],
        "share_svg": share_svg,
    }
    payload_json = _safe_json_for_script(client_payload)
    glossary_json = glossary_json_for_script()
    share_btn = (
        '<button class="btn" onclick="downloadCardPng()">导出 PNG 卡片</button>'
        if share_svg
        else ""
    )
    back_link = (
        '<a class="back-link" href="../leaderboard.html">← 返回策略总览</a>'
        if has_lb
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN" data-theme="light">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>{_esc(title)} — rea-quant v{_esc(__version__)}</title>
<style>
  :root, :root[data-theme="light"] {{
    --bg:#FAF8F4; --surface:#FFFFFF; --surface-alt:#F3EFE6; --border:#E5DFD3; --border-strong:#CFC6B4;
    --ink:#18181B; --muted:#64615B; --pos:#0F766E; --pos-bg:rgba(15,118,110,0.09);
    --neg:#BE123C; --neg-bg:rgba(190,18,60,0.08); --warn:#B45309; --warn-bg:rgba(180,83,9,0.09);
    --accent:#1D4ED8; --accent-bg:rgba(29,78,216,0.08); --gold:#B45309; --gold-line:#D97706;
    --code:#EFECE4; --shadow:0 1px 2px rgba(24,24,27,0.04), 0 6px 20px rgba(24,24,27,0.03);
    --warm-band:rgba(180,83,9,0.09); --cash-band:rgba(100,116,139,0.09); --tip-bg:#18181B; --tip-ink:#FAF8F4;
  }}
  :root[data-theme="dark"] {{
    --bg:#0A0D12; --surface:#111620; --surface-alt:#171E2B; --border:#232D3F; --border-strong:#334155;
    --ink:#F1F5F9; --muted:#94A3B8; --pos:#34D399; --pos-bg:rgba(52,211,153,0.12);
    --neg:#FB7185; --neg-bg:rgba(251,113,133,0.12); --warn:#FBBF24; --warn-bg:rgba(251,191,36,0.12);
    --accent:#38BDF8; --accent-bg:rgba(56,189,248,0.12); --gold:#FBBF24; --gold-line:#F59E0B;
    --code:#1B2433; --shadow:0 4px 20px rgba(0,0,0,0.35);
    --warm-band:rgba(251,191,36,0.11); --cash-band:rgba(148,163,184,0.10); --tip-bg:#0F172A; --tip-ink:#F8FAFC;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--ink); font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Hiragino Sans GB","Segoe UI",Roboto,sans-serif; line-height:1.55; -webkit-font-smoothing:antialiased; }}
  code, pre, .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace; font-variant-numeric:tabular-nums; }}
  code {{ background:var(--code); padding:1px 6px; border-radius:4px; font-size:0.86em; }}
  .wrap {{ max-width:1320px; margin:0 auto; padding:20px 22px 64px; }}
  .topbar {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; border-bottom:1px solid var(--border); padding-bottom:12px; margin-bottom:18px; }}
  .brand {{ display:flex; align-items:center; gap:12px; font-size:12px; letter-spacing:1.4px; color:var(--muted); font-weight:700; text-transform:uppercase; }}
  .back-link {{ color:var(--accent); text-decoration:none; font-weight:600; font-size:13px; letter-spacing:0; text-transform:none; padding:4px 10px; border-radius:6px; background:var(--accent-bg); white-space:nowrap; flex-shrink:0; }}
  .back-link:hover {{ text-decoration:underline; }}
  .nowrap {{ white-space:nowrap; }}
  .btn {{ background:var(--surface); color:var(--ink); border:1px solid var(--border-strong); padding:6px 13px; border-radius:8px; cursor:pointer; font-size:12.5px; font-weight:600; transition:border-color 0.15s; }}
  .btn:hover {{ border-color:var(--accent); }}
  .btn-guide {{ background:var(--accent-bg); color:var(--accent); border-color:var(--accent); }}
  .verdict-hero {{ display:grid; grid-template-columns:1fr auto; gap:18px; align-items:center; background:var(--surface); border:1px solid var(--border); border-radius:14px; padding:20px 24px; margin-bottom:16px; box-shadow:var(--shadow); }}
  .verdict-hero h1 {{ margin:0 0 8px; font-size:24px; line-height:1.25; letter-spacing:-0.01em; }}
  .chips {{ display:flex; flex-wrap:wrap; gap:6px; align-items:center; }}
  .chip {{ font-size:11.5px; padding:2px 9px; border-radius:999px; background:var(--surface-alt); border:1px solid var(--border); color:var(--muted); font-weight:600; }}
  .chip-mono {{ font-family:ui-monospace,monospace; }}
  .verdict-badges {{ display:flex; gap:10px; align-items:stretch; flex-wrap:wrap; }}
  .light-pill {{ display:inline-flex; align-items:center; gap:6px; padding:8px 14px; border-radius:10px; font-weight:800; font-size:12px; letter-spacing:0.6px; border:1.5px solid; }}
  .light-green {{ color:var(--pos); background:var(--pos-bg); border-color:var(--pos); }}
  .light-yellow {{ color:var(--warn); background:var(--warn-bg); border-color:var(--warn); }}
  .light-red {{ color:var(--neg); background:var(--neg-bg); border-color:var(--neg); }}
  .light-black {{ color:var(--ink); background:var(--surface-alt); border-color:var(--ink); }}
  .light-muted {{ color:var(--muted); background:var(--surface-alt); border-color:var(--border-strong); }}
  .seal {{ padding:8px 16px; border-radius:10px; border:2px solid; text-align:center; min-width:155px; }}
  .seal-main {{ font-size:14px; font-weight:800; letter-spacing:0.6px; }}
  .seal-sub {{ font-size:10.5px; font-family:ui-monospace,monospace; opacity:0.85; margin-top:2px; }}
  .seal-pos {{ border-color:var(--pos); color:var(--pos); background:var(--pos-bg); }}
  .seal-warn {{ border-color:var(--warn); color:var(--warn); background:var(--warn-bg); }}
  .seal-neg {{ border-color:var(--neg); color:var(--neg); background:var(--neg-bg); }}
  .seal-accent {{ border-color:var(--accent); color:var(--accent); background:var(--accent-bg); }}
  .seal-red {{ border-color:var(--neg); color:var(--neg); background:var(--neg-bg); }}
  .seal-black {{ border-color:var(--ink); color:var(--ink); background:var(--surface-alt); }}
  .seal-muted {{ border-color:var(--border-strong); color:var(--muted); background:var(--surface-alt); }}
  .callout {{ padding:10px 14px; border-radius:10px; margin-bottom:10px; font-size:13px; border:1px solid; }}
  .callout-warn {{ border-color:var(--warn); background:var(--warn-bg); }}
  .callout-alert {{ border-color:var(--neg); background:var(--neg-bg); }}
  .callout-ok {{ border-color:var(--pos); background:var(--pos-bg); }}
  .warn-code {{ font-weight:700; margin-right:6px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:12px; margin-bottom:16px; }}
  .kpi {{ background:var(--surface); border:1px solid var(--border); border-radius:12px; padding:14px 16px; box-shadow:var(--shadow); min-width:0; }}
  .kpi-lbl {{ font-size:11.5px; color:var(--muted); font-weight:700; }}
  .kpi-val {{ font-size:24px; font-weight:800; font-family:ui-monospace,monospace; font-variant-numeric:tabular-nums; margin-top:5px; line-height:1.18; white-space:nowrap; }}
  .kpi-mini {{ font-size:12px; font-weight:600; color:var(--muted); margin-left:4px; }}
  .kpi-sub {{ font-size:11.5px; color:var(--muted); margin-top:6px; font-variant-numeric:tabular-nums; line-height:1.45; }}
  .pos {{ color:var(--pos); }} .neg {{ color:var(--neg); }} .warn {{ color:var(--warn); }} .muted {{ color:var(--muted); }}
  .small {{ font-size:12px; }}
  .panel {{ background:var(--surface); border:1px solid var(--border); border-radius:14px; padding:18px 20px; margin-bottom:16px; box-shadow:var(--shadow); min-width:0; }}
  .panel td, .panel li, .stop-rationale {{ overflow-wrap:anywhere; word-break:break-word; }}
  .panel-head {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:14px; }}
  .panel h2 {{ margin:0; font-size:15.5px; font-weight:750; }}
  .panel h2 .sub {{ font-weight:500; font-size:12px; color:var(--muted); margin-left:6px; }}
  .sec-h {{ font-size:12.5px; color:var(--muted); letter-spacing:0.4px; margin:14px 0 6px; }}
  .sec-h:first-of-type {{ margin-top:4px; }}
  .grid2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(440px,1fr)); gap:16px; align-items:start; }}
  .grid2 > * {{ min-width:0; }}
  .toolbar {{ display:flex; flex-wrap:wrap; gap:10px; align-items:center; }}
  .seg-group {{ display:inline-flex; background:var(--surface-alt); border:1px solid var(--border); border-radius:8px; padding:2px; }}
  .seg {{ background:transparent; border:none; color:var(--muted); padding:5px 10px; border-radius:6px; font-size:12px; font-weight:600; cursor:pointer; }}
  .seg.active {{ background:var(--surface); color:var(--ink); box-shadow:0 1px 2px rgba(0,0,0,0.08); }}
  .seg:disabled {{ opacity:0.4; cursor:not-allowed; }}
  .chk {{ display:inline-flex; align-items:center; gap:5px; font-size:12px; color:var(--muted); cursor:pointer; user-select:none; }}
  .chart-stage {{ position:relative; width:100%; }}
  .hi-canvas {{ width:100%; display:block; cursor:crosshair; }}
  .crosshair-tip {{ position:absolute; pointer-events:none; background:var(--tip-bg); color:var(--tip-ink); border:1px solid var(--border-strong); padding:9px 12px; border-radius:9px; font-size:11.5px; font-family:ui-monospace,monospace; line-height:1.5; box-shadow:0 8px 24px rgba(0,0,0,0.26); z-index:20; min-width:215px; }}
  .legend-bar {{ display:flex; flex-wrap:wrap; gap:14px; font-size:11.5px; color:var(--muted); margin-top:10px; padding-top:8px; border-top:1px solid var(--border); }}
  .dot {{ display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:5px; vertical-align:-1px; }}
  .dot-strat {{ background:var(--pos); }} .dot-btc {{ background:var(--muted); border:1px dashed var(--ink); }}
  .dot-gold {{ background:var(--gold-line); }} .dot-vir {{ background:var(--pos-bg); border:1px solid var(--pos); }}
  .dot-warm {{ background:var(--warm-band); border:1px solid var(--warn); }}
  .dot-cash {{ background:var(--cash-band); border:1px solid var(--muted); }}
  .table-wrap {{ overflow-x:auto; max-width:100%; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; font-variant-numeric:tabular-nums; }}
  th, td {{ text-align:left; padding:8px 8px; border-bottom:1px solid var(--border); vertical-align:middle; }}
  th {{ color:var(--muted); font-size:11px; background:var(--surface-alt); font-weight:700; white-space:nowrap; }}
  .tape-tbl th, .tape-tbl td {{ padding:7px 6px; font-size:11.8px; white-space:nowrap; }}
  th.num, td.num {{ text-align:right; }}
  tbody tr:hover {{ background:var(--surface-alt); }}
  .clean-list {{ margin:0; padding-left:18px; font-size:13px; }}
  .clean-list li {{ margin-bottom:5px; }}
  .details-sum {{ cursor:pointer; font-size:12.5px; font-weight:600; color:var(--accent); }}
  .code-box {{ background:var(--surface-alt); border:1px solid var(--border); border-radius:8px; padding:12px; font-size:11.5px; overflow-x:auto; max-height:300px; }}
  #qHeatmapWrap {{ overflow-x:auto; }}
  .qgrid {{ display:grid; grid-template-columns:80px repeat(4, 1fr); gap:6px; align-items:stretch; min-width:520px; }}
  .qhdr {{ font-size:11px; font-weight:700; color:var(--muted); text-align:center; padding:6px; background:var(--surface-alt); border-radius:6px; }}
  .qyr {{ font-weight:800; font-family:ui-monospace,monospace; display:flex; align-items:center; justify-content:center; background:var(--surface-alt); border-radius:6px; font-size:13px; }}
  .qcell {{ border-radius:8px; padding:9px 10px; border:1px solid var(--border); text-align:center; font-variant-numeric:tabular-nums; }}
  .qcell .qroi {{ font-size:15px; font-weight:800; font-family:ui-monospace,monospace; }}
  .qcell .qmeta {{ font-size:10.5px; color:var(--muted); margin-top:2px; font-family:ui-monospace,monospace; }}
  .qempty {{ border-radius:8px; padding:9px; border:1px dashed var(--border); color:var(--muted); text-align:center; font-size:11.5px; display:flex; align-items:center; justify-content:center; }}
  .tape-controls {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:12px; }}
  .inp, .sel {{ background:var(--bg); color:var(--ink); border:1px solid var(--border-strong); border-radius:8px; padding:7px 11px; font-size:12.5px; }}
  .inp {{ flex:1; min-width:220px; }}
  .pager {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-top:12px; font-size:12.5px; }}
  .pager-btns {{ display:flex; gap:6px; align-items:center; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; white-space:nowrap; }}
  .badge-pos {{ color:var(--pos); background:var(--pos-bg); }}
  .badge-neg {{ color:var(--neg); background:var(--neg-bg); }}
  .badge-warn {{ color:var(--warn); background:var(--warn-bg); }}
  .badge-accent {{ color:var(--accent); background:var(--accent-bg); }}
  .stop-gate {{ background:var(--surface); border:2px solid var(--neg); border-radius:14px; padding:24px; margin-bottom:16px; box-shadow:var(--shadow); }}
  .stop-gate.stop-black {{ border-color:var(--ink); }}
  .stop-gate.stop-yellow {{ border-color:var(--warn); }}
  .stop-header {{ display:flex; align-items:center; flex-wrap:wrap; gap:12px; margin-bottom:12px; }}
  .stop-header h2 {{ margin:0; font-size:19px; }}
  .stop-rationale {{ font-size:14px; background:var(--surface-alt); padding:14px 16px; border-radius:10px; border-left:4px solid var(--neg); margin:0 0 16px; }}
  .stop-gate.stop-black .stop-rationale {{ border-left-color:var(--ink); }}
  .stop-gate.stop-yellow .stop-rationale {{ border-left-color:var(--warn); }}
  .barrier-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(290px,1fr)); gap:12px; margin-bottom:14px; }}
  .barrier-card {{ background:var(--surface-alt); border:1px solid var(--border); border-radius:10px; padding:13px 15px; }}
  .barrier-top {{ display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:6px; }}
  .barrier-zh {{ font-weight:750; font-size:14px; color:var(--ink); }}
  .barrier-en {{ font-size:12px; margin-top:4px; }}
  .barrier-code-row {{ margin-top:8px; font-size:10.5px; }}
  .stop-footnote {{ font-size:12px; color:var(--muted); border-top:1px dashed var(--border-strong); padding-top:10px; }}
  .axis-row {{ display:grid; grid-template-columns:150px 1fr 44px; gap:10px; align-items:center; margin-bottom:7px; font-size:12px; }}
  .axis-lbl {{ color:var(--muted); text-transform:capitalize; }}
  .axis-track {{ height:10px; background:var(--surface-alt); border-radius:5px; overflow:hidden; }}
  .axis-fill {{ height:100%; background:var(--accent); border-radius:5px; }}
  .axis-val {{ text-align:right; font-weight:700; }}
  .footer {{ font-size:11.5px; color:var(--muted); border-top:1px solid var(--border); padding-top:14px; margin-top:24px; display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; }}
  {GLOSSARY_CSS}
  @media (max-width:960px) {{ .kpis {{ grid-template-columns:repeat(2, minmax(0, 1fr)); }} }}
  @media (max-width:760px) {{ .wrap {{ padding:14px 12px 48px; }} .panel {{ padding:14px 12px; }} .verdict-hero {{ grid-template-columns:1fr; padding:16px; }} .grid2 {{ grid-template-columns:1fr; }} }}
  @media (max-width:540px) {{ .kpis {{ grid-template-columns:1fr; }} }}
  @media print {{ .no-print {{ display:none !important; }} body {{ background:#fff; color:#111; }} .panel, .kpi, .verdict-hero {{ box-shadow:none; }} }}
</style>
</head>
<body>
<div class="wrap">
  <header class="topbar">
    <div class="brand">
      {back_link}
      <span>REA-QUANT v{_esc(__version__)} · 策略深度审计报告</span>
    </div>
    <div class="no-print" style="display:flex;gap:8px;flex-wrap:wrap;">
      <button class="btn btn-guide" onclick="openGlossary()">? 怎么看懂这页</button>
      <button class="btn" id="themeBtn" onclick="toggleTheme()">深色模式</button>
      {share_btn}
      <button class="btn" onclick="window.print()">打印 / PDF</button>
    </div>
  </header>

  <section class="verdict-hero">
    <div>
      <h1>{_esc(title)}</h1>
      <div class="chips">{''.join(chips)}</div>
    </div>
    <div class="verdict-badges">
      <div class="light-pill {light_cls}" title="{_esc(light)} · {_esc(feas['tier'])}">{_esc(light_label_zh(light))}{term_help_btn('traffic_light')}</div>
      <div class="seal seal-{_esc(seal_tone)}">
        <div class="seal-main">{_esc(status['label_zh'])}{term_help_btn('lockbox_verdict')}</div>
        <div class="seal-sub">{_esc(seal_sub)}</div>
      </div>
    </div>
  </section>

  {banners_html}
  {main_sections_html}

  <footer class="footer">
    <span><strong>免责声明：</strong>仅供量化研究与工程取证审计，不构成任何投资建议。</span>
    <span class="mono">rea-quant v{_esc(__version__)} · 纯离线单文件 HTML</span>
  </footer>
</div>

{GLOSSARY_HTML}
<script id="rea-glossary" type="application/json">{glossary_json}</script>
<script id="rea-data" type="application/json">{payload_json}</script>
<script>
const DATA = JSON.parse(document.getElementById("rea-data").textContent);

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
  const tip = document.getElementById("chartTip");
  if (tip) tip.style.display = "none";
  hoverIdx = -1;
  try {{ localStorage.setItem("rea_quant_theme", t); }} catch (e) {{}}
  if (!DATA.is_gated) drawCharts();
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

function downloadCardPng() {{
  if (!DATA.share_svg) return;
  const img = new Image();
  const blob = new Blob([DATA.share_svg], {{type:"image/svg+xml;charset=utf-8"}});
  const url = URL.createObjectURL(blob);
  img.onload = () => {{
    const cv = document.createElement("canvas"); cv.width = 2400; cv.height = 1350;
    const ctx = cv.getContext("2d"); ctx.scale(2, 2); ctx.drawImage(img, 0, 0);
    URL.revokeObjectURL(url);
    const a = document.createElement("a"); a.download = (DATA.slug || "strategy") + "-card.png";
    a.href = cv.toDataURL("image/png"); a.click();
  }};
  img.src = url;
}}

// ---------- Interactive HiDPI Equity & Underwater Drawdown Dual Chart ----------
let curveMode = "continuous";
let activeSeries = null;
let hoverIdx = -1;

function buildDisplaySeries(mode) {{
  const dev = DATA.series && DATA.series.dev;
  const vir = DATA.series && DATA.series.virgin;
  const out = {{ dates:[], eq:[], ret:[], dd:[], btcEq:[], btcBase:[], act:[], exp:[], cash:[], warm:[], phase:[], splitIdx:-1 }};

  function appendBlock(blk, phaseName, scaleFactor, startEqRef, btcStartRef) {{
    if (!blk || !blk.dates || !blk.dates.length) return;
    let btcVal = btcStartRef;
    const phaseBtcBase = btcStartRef;
    for (let i = 0; i < blk.dates.length; i++) {{
      out.dates.push(blk.dates[i]);
      const e = blk.eq[i] * scaleFactor;
      out.eq.push(e);
      out.ret.push(blk.ret[i]);
      out.act.push(blk.act[i]);
      out.exp.push(blk.exp[i]);
      out.cash.push(blk.cash[i]);
      out.warm.push(blk.warm[i]);
      out.phase.push(blk.warm[i] ? "WARMUP" : phaseName);
      if (blk.btc_ret && blk.btc_ret[i] !== null && blk.btc_ret[i] !== undefined) {{
        btcVal = btcVal * (1 + blk.btc_ret[i]);
        out.btcEq.push(btcVal);
        out.btcBase.push(phaseBtcBase);
      }} else {{
        out.btcEq.push(null);
        out.btcBase.push(phaseBtcBase);
      }}
    }}
  }}

  if (mode === "dev_only" && dev) {{
    appendBlock(dev, "DEV", 1.0, dev.eq[0] || 10000, dev.eq[0] || 10000);
  }} else if (mode === "virgin_only" && vir) {{
    appendBlock(vir, "VIRGIN", 1.0, vir.eq[0] || 10000, vir.eq[0] || 10000);
  }} else if (mode === "cold_start" && dev && vir) {{
    appendBlock(dev, "DEV", 1.0, dev.eq[0] || 10000, dev.eq[0] || 10000);
    out.splitIdx = out.dates.length;
    appendBlock(vir, "VIRGIN", 1.0, vir.eq[0] || 10000, vir.eq[0] || 10000);
  }} else if (dev && vir) {{
    const d0 = dev.eq[0] || 10000;
    appendBlock(dev, "DEV", 1.0, d0, d0);
    out.splitIdx = out.dates.length;
    const lastDevEq = out.eq.length ? out.eq[out.eq.length - 1] : 10000;
    const vir0 = vir.eq[0] || 10000;
    const sf = lastDevEq / Math.max(vir0, 1e-9);
    const lastBtc = out.btcEq.length && out.btcEq[out.btcEq.length - 1] !== null ? out.btcEq[out.btcEq.length - 1] : lastDevEq;
    appendBlock(vir, "VIRGIN", sf, lastDevEq, lastBtc);
    for (let i = out.splitIdx; i < out.btcBase.length; i++) out.btcBase[i] = d0;
  }} else if (dev) {{
    appendBlock(dev, "DEV", 1.0, dev.eq[0] || 10000, dev.eq[0] || 10000);
  }} else if (vir) {{
    appendBlock(vir, "VIRGIN", 1.0, vir.eq[0] || 10000, vir.eq[0] || 10000);
  }}

  // Compute underwater drawdown (reset peak at split in cold_start mode!)
  let peak = -Infinity;
  for (let i = 0; i < out.eq.length; i++) {{
    if (mode === "cold_start" && i === out.splitIdx) peak = -Infinity;
    if (out.eq[i] > peak) peak = out.eq[i];
    out.dd.push(peak > 1e-9 ? ((out.eq[i] - peak) / peak) * 100 : 0);
  }}
  return out;
}}

function setupHiDpi(canvas) {{
  const dpr = Math.max(1, window.devicePixelRatio || 1);
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(280, Math.floor(rect.width));
  const h = Math.max(110, Math.floor(rect.height));
  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {{
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
  }}
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return {{ ctx, W: w, H: h }};
}}

function drawCharts() {{
  const eqC = document.getElementById("eqCanvas");
  const ddC = document.getElementById("ddCanvas");
  if (!eqC || !ddC) return;
  activeSeries = buildDisplaySeries(curveMode);
  const s = activeSeries;
  const showBtc = document.getElementById("chkBtc") && document.getElementById("chkBtc").checked;
  const useLog = document.getElementById("chkLog") && document.getElementById("chkLog").checked;
  const showBands = document.getElementById("chkBands") && document.getElementById("chkBands").checked;

  const {{ ctx: g1, W: W1, H: H1 }} = setupHiDpi(eqC);
  const {{ ctx: g2, W: W2, H: H2 }} = setupHiDpi(ddC);
  g1.clearRect(0, 0, W1, H1);
  g2.clearRect(0, 0, W2, H2);

  const n = s.dates.length;
  if (n < 2) {{
    g1.fillStyle = css("--muted"); g1.font = "13px ui-monospace,monospace";
    g1.fillText("No daily equity curve available.", 20, 40);
    return;
  }}

  const padL = 62, padR = 18, padT = 26, padB = 26;
  const plotW = W1 - padL - padR;
  const xOf = (i) => padL + plotW * (i / (n - 1));

  // Visual two-zone phase background tint (clearly separates Historical vs Holdout Blind Test!)
  if (s.splitIdx > 0 && s.splitIdx < n) {{
    const sx = xOf(s.splitIdx);
    g1.fillStyle = css("--pos-bg"); g1.globalAlpha = 0.55;
    g1.fillRect(sx, padT, W1 - padR - sx, H1 - padT - padB);
    g1.globalAlpha = 1;
    g2.fillStyle = css("--pos-bg"); g2.globalAlpha = 0.45;
    g2.fillRect(sx, 10, W2 - padR - sx, H2 - 34);
    g2.globalAlpha = 1;
  }}

  // Optional warmup & cash regime bands on BOTH charts
  if (showBands) {{
    const bw = Math.max(1.5, plotW / n + 0.6);
    for (let i = 0; i < n; i++) {{
      if (s.warm[i]) {{
        g1.fillStyle = css("--warm-band"); g1.fillRect(xOf(i) - bw/2, padT, bw, H1 - padT - padB);
        g2.fillStyle = css("--warm-band"); g2.fillRect(xOf(i) - bw/2, 10, bw, H2 - 34);
      }} else if (s.cash[i] && s.act[i] === 0) {{
        g1.fillStyle = css("--cash-band"); g1.fillRect(xOf(i) - bw/2, padT, bw, H1 - padT - padB);
      }}
    }}
  }}

  // Equity Y scaling
  const yVals = s.eq.filter(v => Number.isFinite(v) && (!useLog || v > 0));
  if (showBtc) {{
    s.btcEq.forEach(v => {{ if (v !== null && Number.isFinite(v) && (!useLog || v > 0)) yVals.push(v); }});
  }}
  const tf = (v) => useLog ? Math.log10(Math.max(v, 1)) : v;
  let yMin = Math.min(...yVals.map(tf)), yMax = Math.max(...yVals.map(tf));
  if (Math.abs(yMax - yMin) < 1e-6) {{ yMin -= 1; yMax += 1; }}
  const ySpan = (yMax - yMin) * 1.08;
  yMin -= (yMax - yMin) * 0.04;
  const yOf1 = (v) => padT + (H1 - padT - padB) * (1 - (tf(v) - yMin) / ySpan);

  // Gridlines & Y labels on Equity
  g1.strokeStyle = css("--border"); g1.lineWidth = 1;
  g1.font = "11px ui-monospace,monospace"; g1.fillStyle = css("--muted");
  for (let k = 0; k <= 4; k++) {{
    const frac = k / 4;
    const y = padT + (H1 - padT - padB) * frac;
    const rawV = yMin + ySpan * (1 - frac);
    const dispV = useLog ? Math.pow(10, rawV) : rawV;
    g1.beginPath(); g1.moveTo(padL, y); g1.lineTo(W1 - padR, y); g1.stroke();
    g1.fillText("$" + (dispV >= 1000 ? (dispV/1000).toFixed(1)+"k" : dispV.toFixed(0)), 6, y + 4);
  }}

  // BTC benchmark curve
  if (showBtc && s.btcEq.some(v => v !== null)) {{
    g1.save();
    g1.strokeStyle = css("--muted"); g1.lineWidth = 1.6; g1.setLineDash([5, 4]);
    g1.beginPath();
    let started = false;
    for (let i = 0; i < n; i++) {{
      const v = s.btcEq[i];
      if (v === null || (useLog && v <= 0)) {{ started = false; continue; }}
      const x = xOf(i), y = yOf1(v);
      if (!started || (curveMode === "cold_start" && i === s.splitIdx)) {{ g1.moveTo(x, y); started = true; }} else g1.lineTo(x, y);
    }}
    g1.stroke(); g1.restore();
  }}

  // Strategy NAV curve (break segment at cold_start split!)
  const isUp = s.eq[n - 1] >= s.eq[0];
  const lineCol = isUp ? css("--pos") : css("--neg");
  g1.strokeStyle = lineCol; g1.lineWidth = 2.2;
  g1.beginPath();
  for (let i = 0; i < n; i++) {{
    const x = xOf(i), y = yOf1(s.eq[i]);
    if (i === 0 || (curveMode === "cold_start" && i === s.splitIdx)) g1.moveTo(x, y);
    else g1.lineTo(x, y);
  }}
  g1.stroke();

  // Underwater Drawdown chart
  const ddMin = Math.min(-5, ...s.dd);
  const ddCap = DATA.lockbox && DATA.lockbox.max_intraday_mdd_pct;
  const ddFloor = Math.min(ddMin * 1.12, ddCap ? ddCap * 1.12 : -5);
  const yOf2 = (d) => 10 + (H2 - 34) * (d / ddFloor);

  g2.strokeStyle = css("--border"); g2.lineWidth = 1;
  g2.font = "10.5px ui-monospace,monospace"; g2.fillStyle = css("--muted");
  for (let k = 0; k <= 3; k++) {{
    const dVal = ddFloor * (k / 3);
    const y = yOf2(dVal);
    g2.beginPath(); g2.moveTo(padL, y); g2.lineTo(W2 - padR, y); g2.stroke();
    g2.fillText(dVal.toFixed(0) + "%", 10, y + 3);
  }}

  // Fill drawdown area
  g2.fillStyle = css("--neg-bg");
  g2.beginPath();
  g2.moveTo(xOf(0), yOf2(0));
  for (let i = 0; i < n; i++) g2.lineTo(xOf(i), yOf2(s.dd[i]));
  g2.lineTo(xOf(n - 1), yOf2(0));
  g2.closePath();
  g2.fill();

  g2.strokeStyle = css("--neg"); g2.lineWidth = 1.6;
  g2.beginPath();
  for (let i = 0; i < n; i++) {{
    const x = xOf(i), y = yOf2(s.dd[i]);
    if (i === 0 || (curveMode === "cold_start" && i === s.splitIdx)) g2.moveTo(x, y);
    else g2.lineTo(x, y);
  }}
  g2.stroke();

  // Adaptive Lockbox MDD cap line on DD chart (anchored on LEFT edge so it never overlaps right-side drawdown stroke)
  if (ddCap !== null && ddCap !== undefined && ddCap < 0) {{
    const yCap = yOf2(ddCap);
    g2.save();
    g2.strokeStyle = css("--gold-line"); g2.lineWidth = 1.3; g2.setLineDash([4, 4]);
    g2.beginPath(); g2.moveTo(padL, yCap); g2.lineTo(W2 - padR, yCap); g2.stroke();
    g2.setLineDash([]);
    const capTxt = "回撤红线 " + ddCap.toFixed(1) + "%";
    g2.font = "bold 10px ui-monospace,monospace";
    const cw = g2.measureText(capTxt).width + 10;
    const ch = 15;
    const cx = padL + 6;
    const cy = Math.min(H2 - 24 - ch - 2, Math.max(12, yCap - ch - 3));
    g2.fillStyle = css("--surface"); g2.globalAlpha = 0.94;
    g2.fillRect(cx, cy, cw, ch);
    g2.globalAlpha = 1; g2.strokeStyle = css("--gold-line"); g2.lineWidth = 1;
    g2.strokeRect(cx, cy, cw, ch);
    g2.fillStyle = css("--gold");
    g2.fillText(capTxt, cx + 5, cy + 11);
    g2.restore();
  }}

  // Gold SHA-256 Virgin Lockbox vertical divider + explicit phase zone banners on Equity chart
  const tl = DATA.timeline || {{}};
  if (s.splitIdx > 0 && s.splitIdx < n) {{
    const sx = xOf(s.splitIdx);
    const shaLbl = "🔒 锁死参数" + (DATA.lockbox.virgin_start_date ? " · " + DATA.lockbox.virgin_start_date : "");
    [ [g1, padT, H1 - padB], [g2, 10, H2 - 24] ].forEach(([g, y0, y1]) => {{
      g.save();
      g.strokeStyle = css("--gold-line"); g.lineWidth = 2; g.setLineDash([6, 4]);
      g.beginPath(); g.moveTo(sx, y0); g.lineTo(sx, y1); g.stroke();
      g.restore();
    }});
    g1.save();
    g1.font = "bold 10.5px -apple-system,sans-serif";
    const tw = g1.measureText(shaLbl).width + 12;
    const bx = Math.min(W1 - padR - tw, Math.max(padL + 4, sx - tw / 2));
    g1.fillStyle = css("--gold-line"); g1.fillRect(bx, 3, tw, 17);
    g1.fillStyle = "#fff"; g1.fillText(shaLbl, bx + 6, 15);
    // Subtle zone header labels inside left/right halves
    if (sx - padL > 140) {{
      g1.fillStyle = css("--muted"); g1.font = "bold 10.5px -apple-system,sans-serif";
      const dTxt = "历史回测区" + (tl.dev_short ? " (" + tl.dev_short + ")" : "");
      g1.fillText(dTxt, padL + 8, padT + 14);
    }}
    if (W1 - padR - sx > 95) {{
      g1.fillStyle = css("--pos"); g1.font = "bold 10.5px -apple-system,sans-serif";
      const vTxt = "留出盲测" + (tl.vir_days ? " (" + tl.vir_days + "天)" : "");
      g1.fillText(vTxt, sx + 8, padT + 14);
    }}
    g1.restore();
  }}

  // X-axis date ticks on bottom chart
  g2.fillStyle = css("--muted"); g2.font = "10.5px ui-monospace,monospace";
  const tickCount = Math.min(6, n);
  for (let k = 0; k < tickCount; k++) {{
    const idx = Math.round((n - 1) * k / Math.max(1, tickCount - 1));
    const x = xOf(idx);
    const lbl = s.dates[idx];
    g2.fillText(lbl, Math.min(W2 - padR - 68, Math.max(padL, x - 32)), H2 - 6);
  }}

  // Synchronized Hover Crosshair
  if (hoverIdx >= 0 && hoverIdx < n) {{
    const hx = xOf(hoverIdx);
    const hy1 = yOf1(s.eq[hoverIdx]);
    const hy2 = yOf2(s.dd[hoverIdx]);
    [ [g1, padT, H1 - padB], [g2, 10, H2 - 24] ].forEach(([g, y0, y1]) => {{
      g.save();
      g.strokeStyle = css("--ink"); g.globalAlpha = 0.45; g.lineWidth = 1; g.setLineDash([3, 3]);
      g.beginPath(); g.moveTo(hx, y0); g.lineTo(hx, y1); g.stroke();
      g.restore();
    }});
    g1.fillStyle = lineCol; g1.beginPath(); g1.arc(hx, hy1, 4.5, 0, Math.PI * 2); g1.fill();
    g2.fillStyle = css("--neg"); g2.beginPath(); g2.arc(hx, hy2, 4, 0, Math.PI * 2); g2.fill();
  }}
}}

function bindChartInteractions() {{
  const stage = document.getElementById("chartStage");
  const tip = document.getElementById("chartTip");
  if (!stage || !tip) return;

  document.querySelectorAll("#curveModeGroup .seg").forEach(btn => {{
    btn.addEventListener("click", () => {{
      if (btn.disabled) return;
      document.querySelectorAll("#curveModeGroup .seg").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      curveMode = btn.dataset.mode;
      hoverIdx = -1; tip.style.display = "none";
      drawCharts();
    }});
  }});
  ["chkBtc", "chkLog", "chkBands"].forEach(id => {{
    const el = document.getElementById(id);
    if (el) el.addEventListener("change", drawCharts);
  }});

  function onMove(ev) {{
    if (!activeSeries || activeSeries.dates.length < 2) return;
    const rect = stage.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const padL = 62, padR = 18;
    const frac = Math.max(0, Math.min(1, (mx - padL) / Math.max(1, rect.width - padL - padR)));
    const idx = Math.round(frac * (activeSeries.dates.length - 1));
    hoverIdx = idx;
    drawCharts();
    const s = activeSeries;
    const baseEq = (curveMode === "cold_start" && s.splitIdx > 0 && idx >= s.splitIdx) ? s.eq[s.splitIdx] : s.eq[0];
    const cumPct = ((s.eq[idx] / Math.max(baseEq, 1e-9)) - 1) * 100;
    let btcLine = "";
    if (s.btcEq[idx] !== null) {{
      const b0 = (s.btcBase && s.btcBase[idx]) ? s.btcBase[idx] : (s.btcEq.find(v => v !== null) || baseEq);
      const bPct = ((s.btcEq[idx] / Math.max(b0, 1e-9)) - 1) * 100;
      btcLine = `<div>BTC 基准: ${{bPct >= 0 ? "+" : ""}}${{bPct.toFixed(2)}}%</div>`;
    }}
    const phZh = s.phase[idx] === "VIRGIN" ? "未来盲测" : (s.phase[idx] === "WARMUP" ? "指标预热" : "历史回测");
    tip.innerHTML =
      `<div style="font-weight:700;margin-bottom:3px;">${{esc(s.dates[idx])}} · ${{esc(phZh)}}</div>` +
      `<div>账户资金：$${{s.eq[idx].toLocaleString(undefined, {{minimumFractionDigits:2, maximumFractionDigits:2}})}}（${{cumPct>=0?"+":""}}${{cumPct.toFixed(2)}}%）</div>` +
      `<div>当日涨跌：${{s.ret[idx]>=0?"+":""}}${{s.ret[idx].toFixed(2)}}% · 当前回撤：${{s.dd[idx].toFixed(2)}}%</div>` +
      btcLine +
      `<div>当前持仓：${{s.act[idx]}} 个 · 仓位占比：${{s.exp[idx].toFixed(1)}}%</div>`;
    tip.style.display = "block";
    const leftPos = (mx + 240 > rect.width) ? Math.max(8, mx - 235) : (mx + 14);
    tip.style.left = leftPos + "px";
    tip.style.top = "26px";
  }}
  stage.addEventListener("mousemove", onMove);
  stage.addEventListener("mouseleave", () => {{ hoverIdx = -1; tip.style.display = "none"; drawCharts(); }});
  window.addEventListener("resize", () => {{ hoverIdx = -1; tip.style.display = "none"; if (!DATA.is_gated) drawCharts(); }});
}}

// ---------- Quarterly Returns Heatmap ----------
function renderQuarterlyHeatmap() {{
  const wrap = document.getElementById("qHeatmapWrap");
  if (!wrap) return;
  const allQ = [
    ...(DATA.quarterly_dev || []).map(q => ({{ ...q, _phase: "历史" }})),
    ...(DATA.quarterly_virgin || []).map(q => ({{ ...q, _phase: "盲测" }})),
  ];
  if (!allQ.length) {{
    wrap.innerHTML = '<div class="muted small">当前有效评估期内无 ≥ 45 天的完整季度数据。</div>';
    return;
  }}
  const byYr = {{}};
  allQ.forEach(q => {{
    const m = /^(\\d{{4}})Q([1-4])$/.exec(String(q.quarter || ""));
    if (!m) return;
    if (!byYr[m[1]]) byYr[m[1]] = {{}};
    byYr[m[1]][m[2]] = q;
  }});
  const yrs = Object.keys(byYr).sort();
  let htmlStr = '<div class="qgrid"><div class="qhdr">年份</div><div class="qhdr">Q1</div><div class="qhdr">Q2</div><div class="qhdr">Q3</div><div class="qhdr">Q4</div>';
  yrs.forEach(y => {{
    htmlStr += `<div class="qyr">${{esc(y)}}</div>`;
    ["1","2","3","4"].forEach(qn => {{
      const item = byYr[y][qn];
      if (!item) {{
        htmlStr += '<div class="qempty">—</div>';
      }} else {{
        const r = Number(item.roi_pct || 0);
        const isZero = Math.abs(r) < 0.05;
        const intensity = Math.min(0.42, Math.abs(r) / 60 * 0.42 + 0.06);
        const bg = isZero
          ? "var(--surface-alt)"
          : (r > 0 ? `rgba(15,118,110,${{intensity.toFixed(2)}})` : `rgba(190,18,60,${{intensity.toFixed(2)}})`);
        const colCls = isZero ? "muted" : (r > 0 ? "pos" : "neg");
        const roiTxt = isZero ? "0.0%" : `${{r>0?"+":""}}${{r.toFixed(1)}}%`;
        htmlStr += `<div class="qcell" style="background:${{bg}}"><div class="qroi ${{colCls}}">${{roiTxt}}</div><div class="qmeta">${{esc(item._phase)}} · 夏普 ${{Number(item.sharpe_ann||0).toFixed(2)}} · 回撤 ${{Number(item.mdd_pct||0).toFixed(1)}}% · ${{item.days}}天</div></div>`;
      }}
    }});
  }});
  htmlStr += '</div>';
  wrap.innerHTML = htmlStr;
}}

// ---------- Columnar Paginated Searchable Trade Tape (Zero Truncation) ----------
let tradePage = 1;
function fmtTs(sec) {{
  if (!sec) return "—";
  const d = new Date(sec * 1000);
  return d.toISOString().slice(2, 16).replace("T", " ");
}}
function fmtPx(p) {{
  const n = Number(p);
  if (!Number.isFinite(n)) return "—";
  const a = Math.abs(n);
  if (a >= 1000) return n.toLocaleString(undefined, {{ minimumFractionDigits: 2, maximumFractionDigits: 2 }});
  if (a >= 1) return n.toLocaleString(undefined, {{ minimumFractionDigits: 2, maximumFractionDigits: 4 }});
  return n.toFixed(5);
}}
function fmtSignedUsd(v) {{
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  const sign = n > 0 ? "+" : (n < 0 ? "-" : "");
  return `${{sign}}$${{Math.abs(n).toLocaleString(undefined, {{ minimumFractionDigits: 2, maximumFractionDigits: 2 }})}}`;
}}
function renderTradeTape() {{
  const tb = document.getElementById("tradeBody");
  const pager = document.getElementById("tradePager");
  const statsBar = document.getElementById("tradeStatsBar");
  if (!tb || !DATA.trades) return;

  const q = (document.getElementById("tradeSearch").value || "").trim().toLowerCase();
  const spF = document.getElementById("tradeSplit").value;
  const dirF = document.getElementById("tradeDir").value;
  const sortBy = document.getElementById("tradeSort").value;
  const pageSize = Math.max(10, parseInt(document.getElementById("tradePageSize").value || "50", 10));

  const syms = DATA.trades.syms || [];
  const reasons = DATA.trades.reasons || [];
  const splits = DATA.trades.splits || ["DEV", "VIRGIN"];
  const allRows = DATA.trades.rows || [];

  let filtered = allRows.filter(r => {{
    if (spF !== "ALL" && String(r[14]) !== spF) return false;
    if (dirF !== "ALL" && String(r[2]) !== dirF) return false;
    if (q) {{
      const hay = (syms[r[1]] + " " + (r[2] === 1 ? "long 做多" : "short 做空") + " " + reasons[r[13]] + " " + exitLabel(reasons[r[13]]) + " " + splits[r[14]]).toLowerCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }});

  if (sortBy === "idx_desc") filtered.sort((a, b) => b[0] - a[0]);
  else if (sortBy === "net_desc") filtered.sort((a, b) => b[11] - a[11]);
  else if (sortBy === "net_asc") filtered.sort((a, b) => a[11] - b[11]);
  else if (sortBy === "mae_desc") filtered.sort((a, b) => b[12] - a[12]);
  else if (sortBy === "ntl_desc") filtered.sort((a, b) => b[7] - a[7]);

  const total = filtered.length;
  const wins = filtered.reduce((acc, r) => acc + (r[11] > 0 ? 1 : 0), 0);
  const netSum = filtered.reduce((acc, r) => acc + r[11], 0);
  if (statsBar) {{
    const wr = total ? ((wins / total) * 100).toFixed(1) : "0.0";
    statsBar.textContent = `匹配 ${{total}} / ${{allRows.length}} 笔 · 胜率 ${{wr}}% · 合计净盈亏 ${{fmtSignedUsd(netSum)}}`;
  }}

  const totalPages = Math.max(1, Math.ceil(total / pageSize));
  if (tradePage > totalPages) tradePage = totalPages;
  if (tradePage < 1) tradePage = 1;
  const start = (tradePage - 1) * pageSize;
  const slice = filtered.slice(start, start + pageSize);

  if (!slice.length) {{
    tb.innerHTML = '<tr><td colspan="13" class="muted" style="text-align:center;padding:20px;">无匹配成交记录</td></tr>';
  }} else {{
    tb.innerHTML = slice.map(r => {{
      const spRaw = splits[r[14]] || "DEV";
      const spLbl = r[14] === 1 ? "盲测" : "历史";
      const spCls = r[14] === 1 ? "badge-warn" : "badge-accent";
      const dLbl = r[2] === 1 ? "做多" : "做空";
      const dCls = r[2] === 1 ? "pos" : "neg";
      const netCls = r[11] > 0 ? "pos" : (r[11] < 0 ? "neg" : "muted");
      const rCode = reasons[r[13]] || "";
      return `<tr>
        <td class="mono muted">#${{r[0]}}</td>
        <td><span class="badge ${{spCls}}" title="${{esc(spRaw)}}">${{esc(spLbl)}}</span></td>
        <td><code>${{esc(syms[r[1]])}}</code></td>
        <td class="mono ${{dCls}}" style="font-weight:700;">${{dLbl}}</td>
        <td class="mono">${{esc(fmtTs(r[3]))}}</td>
        <td class="mono">${{esc(fmtTs(r[4]))}}</td>
        <td class="num mono">${{esc(fmtPx(r[5]))}}</td>
        <td class="num mono">${{esc(fmtPx(r[6]))}}</td>
        <td class="num mono">$${{Number(r[7]).toLocaleString(undefined, {{maximumFractionDigits:0}})}}</td>
        <td class="num mono ${{netCls}}" style="font-weight:700;">${{esc(fmtSignedUsd(r[11]))}}</td>
        <td class="num mono muted">-${{r[9].toFixed(2)}} / ${{r[10]>=0?"+":""}}${{r[10].toFixed(2)}}</td>
        <td class="num mono">${{r[12].toFixed(2)}}%</td>
        <td title="${{esc(rCode)}}">${{esc(exitLabel(rCode))}}</td>
      </tr>`;
    }}).join("");
  }}

  if (pager) {{
    pager.innerHTML = `
      <span class="muted">显示第 ${{total ? start + 1 : 0}}–${{Math.min(start + pageSize, total)}} 笔，共 ${{total}} 笔</span>
      <div class="pager-btns">
        <button class="btn" onclick="goPage(1)" ${{tradePage<=1?"disabled":""}}>首页</button>
        <button class="btn" onclick="goPage(${{tradePage-1}})" ${{tradePage<=1?"disabled":""}}>上一页</button>
        <span class="mono" style="padding:0 8px;">${{tradePage}} / ${{totalPages}}</span>
        <button class="btn" onclick="goPage(${{tradePage+1}})" ${{tradePage>=totalPages?"disabled":""}}>下一页</button>
        <button class="btn" onclick="goPage(${{totalPages}})" ${{tradePage>=totalPages?"disabled":""}}>末页</button>
      </div>`;
  }}
}}
function goPage(p) {{ tradePage = p; renderTradeTape(); }}

if (!DATA.is_gated) {{
  bindChartInteractions();
  drawCharts();
  renderQuarterlyHeatmap();
  ["tradeSearch", "tradeSplit", "tradeDir", "tradeSort", "tradePageSize"].forEach(id => {{
    const el = document.getElementById(id);
    if (el) el.addEventListener(id === "tradeSearch" ? "input" : "change", () => {{ tradePage = 1; renderTradeTape(); }});
  }});
  renderTradeTape();
}}
</script>
</body>
</html>
"""


def render_strategy_report(
    pkg_dir: str | Path,
    out_path: str | Path | None = None,
    rf_annual_pct: float = 4.0,
) -> Path:
    """Load a strategy directory directly from disk and write self-contained offline `report.html`."""
    root = Path(pkg_dir)
    view = load_strategy_view(root, rf_annual_pct=rf_annual_pct)
    target = Path(out_path) if out_path else (root / "report.html")
    target.parent.mkdir(parents=True, exist_ok=True)
    share_svg = (
        (root / "share-card.svg").read_text(encoding="utf-8")
        if (root / "share-card.svg").exists()
        else render_view_card_svg(view)
    )
    target.write_text(render_strategy_html(view, share_svg=share_svg), encoding="utf-8")
    return target


def write_html_report(out_dir: str | Path, bundle: LedgerBundle, analysis: dict[str, Any]) -> Path:
    """Backward-compatible Ledger Mode `dissect_bundle` report writer using the v0.7.0 editorial UI."""
    root = Path(out_dir)
    share_svg = render_share_card_svg(bundle, analysis)
    view = load_strategy_view(root, rf_annual_pct=4.0)

    # Enrich Ledger Mode equity curve & positions directly from bundle when no replicate dir exists yet
    has_rep_dirs = (root / "rep_dev").exists() or (root / "rep_virgin").exists() or (root / "replication").exists()
    if not has_rep_dirs and bundle.equity_curve:
        base_eq = next((float(pt.equity_usd) for pt in bundle.equity_curve if pt.equity_usd is not None), 10_000.0)
        dates: list[str] = []
        eqs: list[float] = []
        rets: list[float] = []
        dds: list[float] = []
        peak = -1e18
        prev = base_eq
        from datetime import datetime, timezone

        for pt in bundle.equity_curve:
            if pt.twr_index is None and pt.equity_usd is None:
                continue
            eq_v = round(base_eq * float(pt.twr_index), 2) if pt.twr_index is not None else round(float(pt.equity_usd), 2)
            d_str = datetime.fromtimestamp(int(pt.timestamp_ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
            r_pct = ((eq_v / max(prev, 1e-9)) - 1.0) * 100.0
            prev = eq_v
            if eq_v > peak:
                peak = eq_v
            dd_v = ((eq_v - peak) / max(peak, 1e-9)) * 100.0 if peak > 0 else 0.0
            dates.append(d_str)
            eqs.append(eq_v)
            rets.append(round(r_pct, 4))
            dds.append(round(dd_v, 3))
        if dates:
            view["series"]["dev"] = {
                "dates": dates,
                "eq": eqs,
                "ret": rets,
                "dd": dds,
                "act": [1] * len(dates),
                "exp": [100.0] * len(dates),
                "cash": [0] * len(dates),
                "warm": [0] * len(dates),
                "btc_ret": None,
                "has_btc": False,
            }
            hl_f = (analysis.get("forensics") or {}).get("headline") or {}
            rf_ann = 4.0
            roi_dec = (eqs[-1] / max(eqs[0], 1e-9)) - 1.0
            cal_days = max(1, int(hl_f.get("calendar_days") or len(dates)))
            if (1.0 + roi_dec) > 1e-12:
                cagr_v = round(float(math.expm1(min(20.0, max(-20.0, math.log(1.0 + roi_dec) * (365.0 / cal_days)))) * 100.0), 2)
            else:
                cagr_v = -100.0
            exc_cagr_v = round(cagr_v - rf_ann, 2)
            r_arr = np.asarray([x / 100.0 for x in rets], dtype=float)
            sd_r = float(np.std(r_arr, ddof=1)) if len(r_arr) >= 2 else 0.0
            ann_vol_v = round(sd_r * math.sqrt(365.0) * 100.0, 2) if len(r_arr) >= 2 else 0.0
            rf_daily = (1.0 + rf_ann / 100.0) ** (1.0 / 365.0) - 1.0
            log_rf_d = math.log(1.0 + rf_ann / 100.0) / 365.0
            if len(r_arr) >= 2 and sd_r > 1e-12:
                ex_r = r_arr - rf_daily
                sr_ex_v = round(float(np.mean(ex_r) / max(float(np.std(ex_r, ddof=1)), 1e-12) * math.sqrt(365.0)), 3)
                log_ex = np.log(np.maximum(1.0 + r_arr, 1e-9)) - log_rf_d
                sd_l = float(np.std(log_ex, ddof=1))
                sr_log_v = round(float(np.mean(log_ex) / sd_l * math.sqrt(365.0)), 3) if sd_l > 1e-12 else 0.0
            else:
                sr_ex_v = hl_f.get("daily_sharpe_ann")
                sr_log_v = None
            peak_mdd_v = float(hl_f.get("max_drawdown_pct", min(dds) if dds else 0.0))
            calmar_v = round(exc_cagr_v / abs(peak_mdd_v), 2) if abs(peak_mdd_v) > 1e-6 else None

            view["status"]["is_gated"] = False
            view["dev"] = {
                "headline": {
                    "roi_pct": round(roi_dec * 100.0, 2),
                    "cagr_pct": cagr_v,
                    "excess_cagr_pct": exc_cagr_v,
                    "sharpe_ann": hl_f.get("daily_sharpe_ann"),
                    "sharpe_excess_ann": sr_ex_v,
                    "sharpe_log_excess_ann": sr_log_v,
                    "peak_intraday_mdd_pct": peak_mdd_v,
                    "realized_mdd_pct": float(hl_f.get("max_drawdown_pct", 0.0)),
                    "win_rate": hl_f.get("win_rate", 0.0),
                    "payoff_ratio": hl_f.get("payoff_ratio") or hl_f.get("profit_factor", 0.0),
                    "trades_count": hl_f.get("closed_positions", len(bundle.positions)),
                    "closed_roundtrips": hl_f.get("closed_positions", len(bundle.positions)),
                    "active_days": hl_f.get("active_trading_days", len(dates)),
                    "exposure_pct": round(100.0 * float(hl_f.get("active_trading_days", len(dates))) / max(1.0, float(cal_days)), 1),
                    "calmar_excess": calmar_v,
                    "ann_vol_pct": ann_vol_v,
                    "htar": 1.0,
                },
                "dsr": analysis.get("dsr") or {},
                "quarterly_stability": [],
                "warnings": [],
            }
    if view["trades"]["total"] == 0 and bundle.positions:
        from rea_quant.report.loader import _pack_columnar_trades

        pos_dicts = [p.to_summary_dict() for p in bundle.positions]
        view["trades"] = _pack_columnar_trades(pos_dicts, [])

    path = root / "report.html"
    path.write_text(render_strategy_html(view, share_svg=share_svg), encoding="utf-8")
    return path
