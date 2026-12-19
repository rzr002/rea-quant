"""1200x675 shareable X/Twitter forensic summary card generator (crisp vector SVG)."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

from rea_quant.schema import LedgerBundle


def _sparkline_path(values: list[float], x0: float, y0: float, w: float, h: float) -> str:
    if len(values) < 2:
        return ""
    vmin, vmax = min(values), max(values)
    span = max(vmax - vmin, 1e-9)
    pts = []
    for i, v in enumerate(values):
        x = x0 + (i / (len(values) - 1)) * w
        y = y0 + h - ((v - vmin) / span) * h
        pts.append(f"{x:.1f},{y:.1f}")
    return "M " + " L ".join(pts)


def render_share_card_svg(bundle: LedgerBundle, analysis: dict[str, Any]) -> str:
    """Render a 1200x675 dark-terminal vector share card ready for X/Twitter posts."""
    hl = analysis["forensics"]["headline"]
    bot = analysis["botness"]
    obs = analysis["observability"]
    ks = analysis["decomposition"]["kill_switches"]

    title = html.escape(bundle.name[:34])
    verdict = bot["verdict"]
    if verdict == "CONFIRMED_SYSTEMATIC_BOT":
        stamp_color = "#c8ff2e"
        stamp_bg = "#1b2810"
        stamp_txt = "SYSTEMATIC BOT"
    elif verdict == "LIKELY_SYSTEMATIC_OR_SEMI_AUTO":
        stamp_color = "#38bdf8"
        stamp_bg = "#0e2436"
        stamp_txt = "SEMI-SYSTEMATIC"
    else:
        stamp_color = "#f87171"
        stamp_bg = "#301417"
        stamp_txt = "DISCRETIONARY · REJECT"

    arch = html.escape(bot["primary_archetype"])
    conf = f"{bot['primary_confidence']*100:.0f}%"
    pnl_color = "#34d399" if hl["net_pnl_usd"] >= 0 else "#f87171"
    pnl_str = f"${hl['net_pnl_usd']:+,.0f}"
    wr_str = f"{hl['win_rate']*100:.1f}%"
    sr_str = f"{hl['daily_sharpe_ann']:.2f}"
    mdd_str = f"{hl['max_drawdown_pct']:.1f}%"

    eq_vals = [
        pt.twr_index if pt.twr_index is not None else pt.equity_usd
        for pt in bundle.equity_curve
        if (pt.twr_index is not None or pt.equity_usd is not None)
    ]
    spark = _sparkline_path(eq_vals, 60, 415, 520, 140)
    spark_fill = (spark + " L 580,555 L 60,555 Z") if spark else ""

    # Bot-ness evidence bars (right column)
    bars_svg = []
    items = sorted(bot["evidence_breakdown"].items(), key=lambda kv: kv[1], reverse=True)[:5]
    for idx, (k, v) in enumerate(items):
        by = 415 + idx * 31
        bw = min(280.0, max(4.0, (v / 25.0) * 280.0))
        label = html.escape(k.replace("_", " "))
        bars_svg.append(
            f'<text x="640" y="{by+13}" fill="#94a3b8" font-size="13" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">{label}</text>'
            f'<rect x="860" y="{by}" width="280" height="16" rx="4" fill="#161c26"/>'
            f'<rect x="860" y="{by}" width="{bw:.1f}" height="16" rx="4" fill="{stamp_color}"/>'
            f'<text x="1146" y="{by+13}" text-anchor="end" fill="#e2e8f0" font-size="12" font-family="ui-monospace,monospace">{v:.0f}</text>'
        )

    ks_text = ", ".join(k["code"] for k in ks[:3]) if ks else "NONE"
    ks_text = html.escape(ks_text[:72])

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 675" width="1200" height="675">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#070a0f"/>
      <stop offset="100%" stop-color="#0f1622"/>
    </linearGradient>
    <linearGradient id="eqFill" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="{pnl_color}" stop-opacity="0.30"/>
      <stop offset="100%" stop-color="{pnl_color}" stop-opacity="0.0"/>
    </linearGradient>
  </defs>
  <rect width="1200" height="675" fill="url(#bg)"/>
  <rect x="24" y="24" width="1152" height="627" rx="18" fill="none" stroke="#1e293b" stroke-width="1.5"/>

  <!-- Header -->
  <text x="60" y="76" fill="#64748b" font-size="14" font-weight="700" letter-spacing="2" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">REA-QUANT · STRATEGY FORENSIC CARD</text>
  <text x="60" y="128" fill="#f8fafc" font-size="40" font-weight="800" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif">{title}</text>
  <text x="60" y="162" fill="#94a3b8" font-size="18" font-family="ui-monospace,monospace">ARCHETYPE~: {arch} ({conf})  ·  OBSERVABILITY: {html.escape(obs['verdict'])}  ·  N={hl['closed_positions']} POS</text>

  <!-- Verdict Stamp -->
  <rect x="820" y="54" width="320" height="86" rx="12" fill="{stamp_bg}" stroke="{stamp_color}" stroke-width="2"/>
  <text x="980" y="88" text-anchor="middle" fill="{stamp_color}" font-size="18" font-weight="800" letter-spacing="1" font-family="ui-monospace,monospace">{stamp_txt}</text>
  <text x="980" y="122" text-anchor="middle" fill="#f8fafc" font-size="24" font-weight="700" font-family="ui-monospace,monospace">BOT-NESS {bot['bot_score']:.0f} / 100</text>

  <!-- 4 KPI Cards -->
  <g font-family="ui-monospace,SFMono-Regular,Menlo,monospace">
    <rect x="60" y="198" width="252" height="118" rx="12" fill="#0d131d" stroke="#1e293b"/>
    <text x="82" y="228" fill="#64748b" font-size="13" font-weight="700">NET PNL (USD)</text>
    <text x="82" y="284" fill="{pnl_color}" font-size="36" font-weight="800">{pnl_str}</text>

    <rect x="336" y="198" width="252" height="118" rx="12" fill="#0d131d" stroke="#1e293b"/>
    <text x="358" y="228" fill="#64748b" font-size="13" font-weight="700">WIN RATE / PF</text>
    <text x="358" y="284" fill="#f8fafc" font-size="32" font-weight="800">{wr_str} · {hl['profit_factor']}</text>

    <rect x="612" y="198" width="252" height="118" rx="12" fill="#0d131d" stroke="#1e293b"/>
    <text x="634" y="228" fill="#64748b" font-size="13" font-weight="700">DAILY SHARPE (ANN)</text>
    <text x="634" y="284" fill="#38bdf8" font-size="36" font-weight="800">{sr_str}</text>

    <rect x="888" y="198" width="252" height="118" rx="12" fill="#0d131d" stroke="#1e293b"/>
    <text x="910" y="228" fill="#64748b" font-size="13" font-weight="700">MAX DRAWDOWN</text>
    <text x="910" y="284" fill="#fb923c" font-size="36" font-weight="800">{mdd_str}</text>
  </g>

  <!-- Equity Sparkline -->
  <text x="60" y="388" fill="#94a3b8" font-size="14" font-weight="700" letter-spacing="1" font-family="ui-monospace,monospace">RECONSTRUCTED EQUITY CURVE</text>
  <rect x="60" y="400" width="520" height="168" rx="10" fill="#0b1018" stroke="#1e293b"/>
  {f'<path d="{spark_fill}" fill="url(#eqFill)"/>' if spark_fill else ''}
  {f'<path d="{spark}" fill="none" stroke="{pnl_color}" stroke-width="3" stroke-linejoin="round"/>' if spark else '<text x="320" y="490" text-anchor="middle" fill="#475569" font-size="14" font-family="ui-monospace,monospace">Insufficient equity checkpoints</text>'}

  <!-- Bot-ness Evidence -->
  <text x="640" y="388" fill="#94a3b8" font-size="14" font-weight="700" letter-spacing="1" font-family="ui-monospace,monospace">PROGRAMMATIC FINGERPRINT AXES</text>
  {''.join(bars_svg)}

  <!-- Footer -->
  <line x1="60" y1="598" x2="1140" y2="598" stroke="#1e293b" stroke-width="1"/>
  <text x="60" y="628" fill="#fb923c" font-size="13" font-family="ui-monospace,monospace">FLAGS: {ks_text}</text>
  <text x="1140" y="628" text-anchor="end" fill="#64748b" font-size="13" font-family="ui-monospace,monospace">REA-QUANT · github.com/rzr002/rea-quant · NOT FINANCIAL ADVICE</text>
</svg>
"""


def render_view_card_svg(view: dict[str, Any]) -> str:
    """Render a crisp 1200x675 shareable SVG forensic card directly from a disk-loaded `view` (`v0.7.0`)."""
    title = html.escape(str(view.get("title") or view.get("name") or view.get("slug") or "Strategy")[:38])
    feas = view.get("feasibility") or {}
    status = view.get("status") or {}
    light = str(feas.get("traffic_light") or "GREEN").upper()
    tier = str(feas.get("tier") or "")
    kernel = str(view.get("kernel") or "GATED")
    tf = str(view.get("timeframe") or "auto")
    is_gated = bool(status.get("is_gated")) and view.get("dev") is None and view.get("virgin") is None

    tone = str(status.get("tone") or "muted")
    color_map = {
        "pos": ("#34d399", "#0f2922"),
        "warn": ("#fbbf24", "#2b200d"),
        "neg": ("#fb7185", "#2d1219"),
        "red": ("#fb7185", "#2d1219"),
        "black": ("#e2e8f0", "#1e293b"),
        "accent": ("#38bdf8", "#0e2436"),
    }
    stamp_color, stamp_bg = color_map.get(tone, ("#94a3b8", "#161c26"))
    stamp_txt = html.escape(str(status.get("label_en") or status.get("verdict") or "AUDITED")[:24])
    stamp_sub = html.escape(f"{light} · {kernel}"[:26])

    if is_gated:
        bcodes = ", ".join(feas.get("barrier_codes") or []) or tier
        rationale = html.escape(str(feas.get("rationale") or "Replication blocked by feasibility gate.")[:108])
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 675" width="1200" height="675">
  <rect width="1200" height="675" fill="#090d14"/>
  <rect x="24" y="24" width="1152" height="627" rx="18" fill="none" stroke="#1e293b" stroke-width="1.5"/>
  <text x="60" y="76" fill="#64748b" font-size="14" font-weight="700" letter-spacing="2" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">REA-QUANT v0.7 · HONEST STOP-GATE CARD</text>
  <text x="60" y="130" fill="#f8fafc" font-size="36" font-weight="800" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif">{title}</text>
  <text x="60" y="166" fill="#94a3b8" font-size="17" font-family="ui-monospace,monospace">FEASIBILITY: {html.escape(light)} ({html.escape(tier)}) · NO FAKE EQUITY GENERATED</text>
  <rect x="820" y="54" width="320" height="86" rx="12" fill="{stamp_bg}" stroke="{stamp_color}" stroke-width="2"/>
  <text x="980" y="90" text-anchor="middle" fill="{stamp_color}" font-size="18" font-weight="800" font-family="ui-monospace,monospace">{stamp_txt}</text>
  <text x="980" y="122" text-anchor="middle" fill="#f8fafc" font-size="15" font-weight="700" font-family="ui-monospace,monospace">{stamp_sub}</text>
  <rect x="60" y="218" width="1080" height="330" rx="14" fill="#111620" stroke="{stamp_color}" stroke-width="1.5"/>
  <text x="92" y="274" fill="{stamp_color}" font-size="22" font-weight="800" font-family="ui-monospace,monospace">BARRIERS: {html.escape(bcodes[:78])}</text>
  <text x="92" y="330" fill="#e2e8f0" font-size="19" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif">{rationale}</text>
  <text x="92" y="505" fill="#64748b" font-size="15" font-family="ui-monospace,monospace">REA Epistemic Discipline: Stop honestly when required data or formulas are absent.</text>
  <line x1="60" y1="598" x2="1140" y2="598" stroke="#1e293b" stroke-width="1"/>
  <text x="1140" y="628" text-anchor="end" fill="#64748b" font-size="13" font-family="ui-monospace,monospace">REA-QUANT v0.7.0 · ZERO-CDN OFFLINE AUDIT · NOT FINANCIAL ADVICE</text>
</svg>
"""

    dev_hl = (view.get("dev") or {}).get("headline") or {}
    vir_hl = (view.get("virgin") or {}).get("headline") or {}
    pri_hl = vir_hl if vir_hl else dev_hl
    exc_cagr = pri_hl.get("excess_cagr_pct")
    exc_sr = pri_hl.get("sharpe_excess_ann", pri_hl.get("sharpe_ann"))
    mdd = pri_hl.get("peak_intraday_mdd_pct", pri_hl.get("realized_mdd_pct"))
    trades_n = pri_hl.get("closed_roundtrips", pri_hl.get("trades_count", 0))
    cagr_str = f"{float(exc_cagr):+.1f}%" if exc_cagr is not None else "—"
    sr_str = f"{float(exc_sr):.2f}" if exc_sr is not None else "—"
    mdd_str = f"{float(mdd):.1f}%" if mdd is not None else "—"
    pnl_color = "#34d399" if (exc_cagr is None or float(exc_cagr) >= 0.0) else "#fb7185"
    phase_lbl = "VIRGIN LOCKBOX" if vir_hl else "DEV REPLICATION"

    spark_vals = [float(x) for x in ((view.get("series") or {}).get("spark") or [])]
    spark = _sparkline_path(spark_vals, 60, 410, 1080, 148)
    spark_fill = (spark + " L 1140,558 L 60,558 Z") if spark else ""
    warns = ", ".join((view.get("warnings") or [])[:3]) or "NONE"

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 675" width="1200" height="675">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#070a0f"/>
      <stop offset="100%" stop-color="#0f1622"/>
    </linearGradient>
    <linearGradient id="eqFill" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="{pnl_color}" stop-opacity="0.28"/>
      <stop offset="100%" stop-color="{pnl_color}" stop-opacity="0.0"/>
    </linearGradient>
  </defs>
  <rect width="1200" height="675" fill="url(#bg)"/>
  <rect x="24" y="24" width="1152" height="627" rx="18" fill="none" stroke="#1e293b" stroke-width="1.5"/>
  <text x="60" y="76" fill="#64748b" font-size="14" font-weight="700" letter-spacing="2" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">REA-QUANT v0.7 · {html.escape(phase_lbl)} · Rf={float(view.get('rf_annual_pct', 4.0)):.1f}%</text>
  <text x="60" y="128" fill="#f8fafc" font-size="36" font-weight="800" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif">{title}</text>
  <text x="60" y="162" fill="#94a3b8" font-size="17" font-family="ui-monospace,monospace">KERNEL: {html.escape(kernel)} · TF: {html.escape(tf)} · LIGHT: {html.escape(light)}</text>
  <rect x="820" y="54" width="320" height="86" rx="12" fill="{stamp_bg}" stroke="{stamp_color}" stroke-width="2"/>
  <text x="980" y="90" text-anchor="middle" fill="{stamp_color}" font-size="18" font-weight="800" font-family="ui-monospace,monospace">{stamp_txt}</text>
  <text x="980" y="122" text-anchor="middle" fill="#f8fafc" font-size="15" font-weight="700" font-family="ui-monospace,monospace">{stamp_sub}</text>
  <g font-family="ui-monospace,SFMono-Regular,Menlo,monospace">
    <rect x="60" y="198" width="252" height="118" rx="12" fill="#0d131d" stroke="#1e293b"/>
    <text x="82" y="228" fill="#64748b" font-size="13" font-weight="700">EXCESS CAGR</text>
    <text x="82" y="284" fill="{pnl_color}" font-size="34" font-weight="800">{html.escape(cagr_str)}</text>
    <rect x="336" y="198" width="252" height="118" rx="12" fill="#0d131d" stroke="#1e293b"/>
    <text x="358" y="228" fill="#64748b" font-size="13" font-weight="700">EXCESS SHARPE</text>
    <text x="358" y="284" fill="#38bdf8" font-size="34" font-weight="800">{html.escape(sr_str)}</text>
    <rect x="612" y="198" width="252" height="118" rx="12" fill="#0d131d" stroke="#1e293b"/>
    <text x="634" y="228" fill="#64748b" font-size="13" font-weight="700">INTRADAY MDD</text>
    <text x="634" y="284" fill="#fb7185" font-size="34" font-weight="800">{html.escape(mdd_str)}</text>
    <rect x="888" y="198" width="252" height="118" rx="12" fill="#0d131d" stroke="#1e293b"/>
    <text x="910" y="228" fill="#64748b" font-size="13" font-weight="700">CLOSED TRADES</text>
    <text x="910" y="284" fill="#f8fafc" font-size="34" font-weight="800">{int(trades_n or 0)}</text>
  </g>
  <text x="60" y="384" fill="#94a3b8" font-size="14" font-weight="700" letter-spacing="1" font-family="ui-monospace,monospace">CAUSAL EQUITY CURVE (DEV + VIRGIN)</text>
  <rect x="60" y="396" width="1080" height="172" rx="10" fill="#0b1018" stroke="#1e293b"/>
  {f'<path d="{spark_fill}" fill="url(#eqFill)"/>' if spark_fill else ''}
  {f'<path d="{spark}" fill="none" stroke="{pnl_color}" stroke-width="3" stroke-linejoin="round"/>' if spark else '<text x="600" y="486" text-anchor="middle" fill="#475569" font-size="14" font-family="ui-monospace,monospace">Insufficient equity checkpoints</text>'}
  <line x1="60" y1="598" x2="1140" y2="598" stroke="#1e293b" stroke-width="1"/>
  <text x="60" y="628" fill="#fbbf24" font-size="13" font-family="ui-monospace,monospace">FLAGS: {html.escape(warns[:76])}</text>
  <text x="1140" y="628" text-anchor="end" fill="#64748b" font-size="13" font-family="ui-monospace,monospace">REA-QUANT v0.7.0 · NOT FINANCIAL ADVICE</text>
</svg>
"""


def write_share_card(out_dir: str | Path, bundle: LedgerBundle, analysis: dict[str, Any]) -> Path:
    path = Path(out_dir) / "share-card.svg"
    path.write_text(render_share_card_svg(bundle, analysis), encoding="utf-8")
    return path
