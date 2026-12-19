"""Command-line interface for `rea-quant` v0.7.0."""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path

from rea_quant import __version__
from rea_quant.fixtures import ARCHETYPES, generate_demo_bundle
from rea_quant.ingest import (
    fetch_binance_copy_portfolio,
    fetch_hyperliquid_wallet,
    fetch_market_data_for_bundle,
    fetch_market_data_standalone,
    fetch_okx_copy_trader,
    fetch_polymarket_wallet,
    load_ledger,
    parse_timestamp_ms,
)
from rea_quant.pipeline import dissect_bundle
from rea_quant.protocol import (
    apply_review_answers,
    generate_review_tasks,
    validate_strategy_package,
    write_text_spec_package,
)
from rea_quant.report import render_leaderboard_report, render_strategy_report
from rea_quant.reverse import (
    ReplicationGovernanceError,
    VirginLockboxBarrierError,
    compute_batch_dsr,
    evaluate_virgin_lockbox,
    freeze_virgin_lockbox,
    resolve_replication_mode,
    run_gap_diagnosis,
    run_replication,
    validate_lockbox_freeze_governance,
)


def _cmd_demo(args: argparse.Namespace) -> int:
    targets = list(ARCHETYPES) if args.archetype == "all" else [args.archetype]
    base_out = Path(args.output)
    for arch in targets:
        bundle = generate_demo_bundle(arch, seed=args.seed)
        sub_out = base_out / arch if len(targets) > 1 else base_out
        res = dissect_bundle(bundle, sub_out, seed=args.seed)
        # Export synthetic market OHLCV to `<out>/market/` so `replicate` & `diagnose-gap` work out-of-the-box
        if bundle.market_ohlcv:
            mdir = sub_out / "market"
            mdir.mkdir(parents=True, exist_ok=True)
            for sym, df in bundle.market_ohlcv.items():
                if df is not None and not df.empty:
                    safe = sym.replace(":", "__")
                    df.to_csv(mdir / f"{safe}.csv.gz", index=False, compression="gzip")
        bot = res["botness"]
        obs = res["observability"]
        hl = res["forensics"]["headline"]
        val = res["validation"]
        print(
            f"[demo:{arch}] bot={bot['bot_score']:.0f}/100 ({bot['verdict']}) | "
            f"archetype~={bot['primary_archetype']} ({bot['primary_confidence']:.0%}) | "
            f"obs={obs['verdict']} | pnl=${hl['net_pnl_usd']:+,.2f} | check={'OK' if val['ok'] else 'FAIL'} -> {sub_out}"
        )
    return 0


def _cmd_fetch(args: argparse.Namespace) -> int:
    venue = args.venue.lower()
    if venue == "binance-copy":
        out = fetch_binance_copy_portfolio(args.target, args.output)
    elif venue == "okx-copy":
        out = fetch_okx_copy_trader(args.target, args.output)
    elif venue == "hyperliquid":
        out = fetch_hyperliquid_wallet(args.target, args.output)
    elif venue == "polymarket":
        out = fetch_polymarket_wallet(args.target, args.output)
    else:
        print(f"Unsupported venue: {venue}", file=sys.stderr)
        return 2
    print(f"[rea-quant fetch] saved {venue} ledger -> {out}")
    return 0


def _cmd_fetch_market(args: argparse.Namespace) -> int:
    ctx_tfs = [t.strip() for t in args.context_tfs.split(",") if t.strip()] if args.context_tfs else None
    if not args.input:
        if not args.output:
            print("[fetch-market error] -o/--output is required when running standalone without a ledger directory.", file=sys.stderr)
            return 2
        syms = [s.strip() for s in args.symbols.split(",") if s.strip()] if args.symbols else None
        try:
            res = fetch_market_data_standalone(
                out_dir=Path(args.output),
                symbols=syms,
                since=args.since,
                until=args.until,
                tf=args.tf,
                benchmark=args.benchmark if args.benchmark.lower() != "none" else None,
                include_mark_price=args.include_mark_price,
                include_funding=args.include_funding,
                include_oi=args.include_oi,
                include_spot=args.include_spot,
                universe_mode=args.universe_mode,
                universe_size=args.universe_size,
                pre_window_days=args.pre_window_days,
                cutoff_utc=args.cutoff_utc,
                context_tfs=ctx_tfs,
                skip_existing=args.skip_existing,
                venue=args.venue,
            )
        except ValueError as exc:
            print(f"[fetch-market error] {exc}", file=sys.stderr)
            return 2
        print(
            f"[rea-quant fetch-market:standalone] venue={res.get('venue')} mode={res.get('universe_mode')} "
            f"fetched={res.get('fetched')} skipped={res.get('skipped', 0)} failed={len(res.get('failed') or [])} -> {res.get('out_dir')}"
        )
        return 0

    bundle = load_ledger(args.input, enforce_manifest_cutoff=False)
    out_dir = (
        Path(args.output)
        if args.output
        else (Path(args.input) / "market" if Path(args.input).is_dir() else Path(args.input).parent / "market")
    )
    res = fetch_market_data_for_bundle(
        bundle,
        out_dir=out_dir,
        tf=args.tf,
        top_n=args.top_n,
        benchmark=args.benchmark if args.benchmark.lower() != "none" else None,
        include_mark_price=args.include_mark_price,
        include_funding=args.include_funding,
        universe_mode=args.universe_mode,
        universe_size=args.universe_size,
        pre_window_days=args.pre_window_days,
        cutoff_utc=args.cutoff_utc,
        context_tfs=ctx_tfs,
        include_oi=args.include_oi,
        include_spot=args.include_spot,
        skip_existing=args.skip_existing,
    )
    print(
        f"[rea-quant fetch-market] venue={res.get('venue')} mode={res.get('universe_mode')} "
        f"fetched={res.get('fetched')} skipped={res.get('skipped', 0)} failed={len(res.get('failed') or [])} -> {res.get('out_dir')}"
    )
    return 0


def _cmd_dissect(args: argparse.Namespace) -> int:
    bundle = load_ledger(
        args.input,
        name=args.name,
        sibling_path=args.sibling,
        market_dir=args.market_dir,
        initial_balance_usd=args.initial_balance,
        since=args.since,
        until=args.until,
        era=args.era,
        mtf=args.mtf,
        benchmarks=args.benchmarks,
    )
    res = dissect_bundle(bundle, args.output, seed=args.seed)
    bot = res["botness"]
    obs = res["observability"]
    hl = res["forensics"]["headline"]
    val = res["validation"]
    print(f"STRATEGY.md -> {Path(args.output) / 'STRATEGY.md'}")
    print(f"report.html -> {Path(args.output) / 'report.html'}")
    print(f"share-card  -> {Path(args.output) / 'share-card.svg'}")
    print(
        f"Verdict: Bot={bot['bot_score']:.0f}/100 ({bot['verdict']}) | "
        f"Archetype~={bot['primary_archetype']} ({bot['primary_confidence']:.0%}) | "
        f"Obs={obs['verdict']} | NetPnL=${hl['net_pnl_usd']:+,.2f} | Conformance={'PASS' if val['ok'] else 'FAIL'}"
    )
    if not val["ok"]:
        for err in val["errors"]:
            print(f"  [ERROR] {err}", file=sys.stderr)
        return 1
    return 0


def _safe_refresh_html_report(pkg_dir: Path, rf_annual_pct: float = 4.0) -> Path | None:
    """Best-effort auto-refresh of `<pkg_dir>/report.html` after render-spec / replicate / lockbox eval."""
    try:
        if pkg_dir.is_dir() and ((pkg_dir / "strategy_spec.json").exists() or (pkg_dir / "forensics.json").exists()):
            return render_strategy_report(pkg_dir, rf_annual_pct=rf_annual_pct)
    except Exception:
        return None
    return None


def _cmd_replicate(args: argparse.Namespace) -> int:
    try:
        res = run_replication(
            spec_or_pkg_dir=args.spec,
            market_dir=args.market_dir,
            out_dir=args.output,
            ledger_dir=args.ledger,
            kernel=args.kernel,
            spec_variant=args.spec_variant,
            timing=args.timing,
            mode=args.mode,
            exec_tf=args.exec_tf,
            since=args.since,
            until=args.until,
            universe_top_n=args.universe_top_n,
            maker_fee_bps=args.maker_fee_bps,
            taker_fee_bps=args.taker_fee_bps,
            slippage_bps=args.slippage_bps,
            rf_annual_pct=args.rf_annual_pct,
            allow_zero_cost_debug=args.allow_zero_cost_debug,
            ablate_components=args.ablate_components,
            risk_audit=args.risk_audit,
            eval_tag=args.eval_tag,
            trial_ledger_path=args.trial_ledger,
        )
    except (ReplicationGovernanceError, ValueError) as exc:
        print(f"[replicate governance error] {exc}", file=sys.stderr)
        return 2

    sp_in = Path(args.spec)
    pkg_root = sp_in if sp_in.is_dir() else sp_in.parent
    _safe_refresh_html_report(pkg_root, rf_annual_pct=args.rf_annual_pct)

    rep = res["report"]
    hl = rep["headline"]
    dsr = rep["dsr"]
    print(
        f"[replicate:{rep['kernel']}] tag={rep['eval_tag']} mode={rep.get('mode')} tf={rep.get('exec_tf')} | "
        f"ROI={hl['roi_pct']:+.2f}% ExCAGR={hl.get('excess_cagr_pct', 0.0):+.2f}% "
        f"ExSharpe={hl.get('sharpe_excess_ann', hl['sharpe_ann']):.2f} "
        f"MDD={hl['realized_mdd_pct']:.2f}% (intraday {hl['peak_intraday_mdd_pct']:.2f}%) "
        f"trades={hl['trades_count']} ({hl.get('closed_roundtrips', hl['trades_count'])} RT) | "
        f"DSR(N_raw={dsr.get('n_raw')})={dsr.get('dsr_conservative_n_raw')} "
        f"DSR(N_eff={dsr.get('n_eff_corr')})={dsr.get('dsr_conservative_n_eff_corr')} -> {res['out_dir']}"
    )
    return 0


def _cmd_diagnose_gap(args: argparse.Namespace) -> int:
    tol_hours = None
    if args.match_tol_hours:
        tol_hours = [float(x.strip()) for x in args.match_tol_hours.split(",") if x.strip()]
    rebal_hr = None if (args.rebalance_hour_utc is None or str(args.rebalance_hour_utc).lower() == "auto") else int(args.rebalance_hour_utc)
    try:
        doc = run_gap_diagnosis(
            ledger_or_pkg_dir=args.input,
            market_dir=args.market_dir,
            dev_end=args.dev_end,
            sim_path=args.sim,
            dev_start=args.dev_start,
            eval_tag=args.eval_tag,
            match_tol_min=args.match_tol_min,
            match_tol_hours=tol_hours,
            universe_top_n=args.universe_top_n,
            rebalance_hour_utc=rebal_hr,
            n_subperiods=args.n_subperiods,
            fdr_alpha=args.fdr_alpha,
            max_clauses=args.max_clauses,
            virgin_manifest=args.virgin_manifest,
            trial_ledger_path=args.trial_ledger,
            out_dir=args.output,
        )
    except (VirginLockboxBarrierError, ValueError) as exc:
        print(f"[diagnose-gap barrier] {exc}", file=sys.stderr)
        return 2

    print(
        f"[diagnose-gap] tag={doc['eval_tag']} verdict={doc['replication_verdict']} "
        f"refit_prohibited={doc['refit_prohibited']} filters={len(doc['candidate_filters'])} "
        f"tags={doc['root_cause_tags']}"
    )
    return 0


def _cmd_render_spec(args: argparse.Namespace) -> int:
    spec_path = Path(args.spec)
    if not spec_path.exists():
        print(f"[render-spec error] File not found: {spec_path}", file=sys.stderr)
        return 2
    try:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        if not isinstance(spec, dict):
            raise ValueError("strategy_spec.json root must be a JSON object")
        out_dir = Path(args.output) if args.output else spec_path.parent
        md_path = write_text_spec_package(out_dir, spec)
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"[render-spec error] {exc}", file=sys.stderr)
        return 2
    val = validate_strategy_package(out_dir)
    rep_html = _safe_refresh_html_report(out_dir)
    feas = (json.loads((out_dir / "strategy_spec.json").read_text(encoding="utf-8")).get("feasibility") or {})
    print(
        f"[render-spec] STRATEGY.md -> {md_path} | report.html -> {rep_html or 'skipped'} | "
        f"feasibility={feas.get('traffic_light')} ({feas.get('tier')}) | check={'PASS' if val['ok'] else 'FAIL'}"
    )
    if not val["ok"]:
        for err in val["errors"]:
            print(f"  [ERROR] {err}", file=sys.stderr)
        return 1
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    res = validate_strategy_package(args.dir)
    if res["ok"]:
        print(f"[PASS] {args.dir}: all {res['checks_total']} STRATEGY.md v1 conformance invariants passed.")
        return 0
    print(f"[FAIL] {args.dir}: {len(res['errors'])} conformance error(s):", file=sys.stderr)
    for e in res["errors"]:
        print(f"  - {e}", file=sys.stderr)
    return 1


def _is_text_spec_dir(pkg_dir: str | Path) -> bool:
    sj = Path(pkg_dir) / "strategy_spec.json"
    if not sj.exists():
        return False
    try:
        doc = json.loads(sj.read_text(encoding="utf-8"))
        return isinstance(doc, dict) and str(doc.get("source_mode") or "").strip().lower() == "text_spec"
    except Exception:
        return False


def _cmd_review(args: argparse.Namespace) -> int:
    if not (Path(args.dir) / "forensics.json").exists() and _is_text_spec_dir(args.dir):
        print(
            f"[review] `{args.dir}` is a source_mode=text_spec package (no ledger forensics.json); "
            "edit strategy_spec.json and re-run `rea-quant render-spec` + `rea-quant check`.",
            file=sys.stderr,
        )
        return 2
    tasks = generate_review_tasks(args.dir)
    print(f"[review] generated {tasks['task_count']} tasks -> {Path(args.dir) / 'review_tasks.json'}")
    return 0


def _cmd_apply_review(args: argparse.Namespace) -> int:
    if not (Path(args.dir) / "forensics.json").exists() and _is_text_spec_dir(args.dir):
        print(
            f"[apply-review] `{args.dir}` is a source_mode=text_spec package (no ledger forensics.json); "
            "edit strategy_spec.json and re-run `rea-quant render-spec` + `rea-quant check`.",
            file=sys.stderr,
        )
        return 2
    res = apply_review_answers(args.dir, reviewer=args.by)
    val = validate_strategy_package(args.dir)
    print(
        f"[apply-review] by={res['reviewed_by']} resolved={res['resolved_count']}/{res['total_answers']} "
        f"check={'PASS' if val['ok'] else 'FAIL'}"
    )
    return 0 if val["ok"] else 1


def _cmd_lockbox(args: argparse.Namespace) -> int:
    root = Path(args.dir)
    if args.lb_action == "freeze":
        spec_path = Path(args.spec) if args.spec else (root / "strategy_spec.json")
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        fj = root / "forensics.json"
        f_doc = json.loads(fj.read_text(encoding="utf-8")) if fj.exists() else None
        data_sha = (f_doc.get("fingerprint") or {}).get("source_sha256", "manual") if isinstance(f_doc, dict) else "manual"

        rep_path: Path | None = None
        if args.replication_report:
            cand_rep = Path(args.replication_report)
            if cand_rep.is_dir():
                cand_rep = cand_rep / "replication_report.json"
            if not cand_rep.exists():
                print(
                    f"[lockbox freeze error] --replication-report not found: {cand_rep}",
                    file=sys.stderr,
                )
                return 2
            rep_path = cand_rep
        else:
            for cand in (
                root / "replication_report.json",
                root / "rep_dev" / "replication_report.json",
                root / "replication" / "replication_report.json",
            ):
                if cand.exists():
                    rep_path = cand
                    break
        rep_doc = json.loads(rep_path.read_text(encoding="utf-8")) if (rep_path and rep_path.exists()) else None

        from rea_quant.ingest.market_data import format_bar_resolution
        from rea_quant.reverse.stats_lockbox import VALID_FROZEN_EXEC_TFS

        def _resolve_valid_tf(*cands: Any) -> str | None:
            for c in cands:
                if c is None:
                    continue
                s = str(c).strip().lower()
                if s in VALID_FROZEN_EXEC_TFS:
                    return s
            return None

        bar_sec_tf: str | None = None
        if isinstance(rep_doc, dict):
            bsec = (rep_doc.get("warmup") or {}).get("bar_interval_sec")
            if bsec is not None:
                try:
                    bar_sec_tf = format_bar_resolution(float(bsec))
                except Exception:
                    bar_sec_tf = None
        eff_exec_tf = _resolve_valid_tf(
            getattr(args, "exec_tf", None),
            (rep_doc or {}).get("exec_tf"),
            spec.get("timeframe"),
            bar_sec_tf,
        )

        gov = validate_lockbox_freeze_governance(
            spec,
            forensics_doc=f_doc,
            replication_report_doc=rep_doc,
            spec_variant=getattr(args, "spec_variant", "hardened"),
            exec_tf=eff_exec_tf,
        )
        block_reasons = gov["block_reasons"]
        gov_warnings = gov["warnings"]
        inst_blocked = bool(gov.get("institutional_barrier_blocked"))
        force_gov = bool(getattr(args, "force_override_governance", False))
        allow_research = bool(args.allow_underpowered_research_freeze)

        if inst_blocked and not force_gov:
            print(
                "[lockbox freeze blocked] Feasibility barrier detected: "
                + "; ".join(block_reasons)
                + ". Pass --force-override-governance to explicitly override.",
                file=sys.stderr,
            )
            return 2

        if block_reasons and not (allow_research or force_gov):
            print(
                "[lockbox freeze blocked] Pre-freeze governance check failed: "
                + "; ".join(block_reasons)
                + ". Pass --allow-underpowered-research-freeze (or --force-override-governance) to explicitly override for research.",
                file=sys.stderr,
            )
            return 2

        if gov_warnings and (allow_research or force_gov):
            print(
                f"[lockbox freeze warning] Governance override active with warnings: {gov_warnings}",
                file=sys.stderr,
            )

        virgin_ts = parse_timestamp_ms(args.virgin_start_utc) if args.virgin_start_utc else None
        eff_top_n = getattr(args, "universe_top_n", None)
        if eff_top_n is None and isinstance(rep_doc, dict) and rep_doc.get("universe_top_n") is not None:
            eff_top_n = int(rep_doc["universe_top_n"])
        from rea_quant.reverse.replicate import resolve_kernel_name

        rk = resolve_kernel_name(spec, "auto")
        if eff_top_n is None:
            kp_all = spec.get("kernel_params") or {}
            spec_top_n = spec.get("universe_top_n")
            if spec_top_n is None:
                spec_top_n = (kp_all.get(rk) or {}).get("universe_top_n") or (
                    kp_all.get("cross_sectional_rotational") or {}
                ).get("universe_top_n")
            if spec_top_n is not None:
                eff_top_n = int(spec_top_n)

        eff_mode = getattr(args, "mode", None)
        if not eff_mode or eff_mode == "auto":
            rep_mode = str((rep_doc or {}).get("mode") or "").strip().lower()
            eff_mode = (
                rep_mode
                if rep_mode in ("long_only", "long_short_neutral", "both")
                else resolve_replication_mode(
                    spec, rk, spec_variant=getattr(args, "spec_variant", "hardened"), mode_arg="auto"
                )
            )

        fp, sp = freeze_virgin_lockbox(
            root,
            spec,
            data_sha256=data_sha,
            virgin_start_ts_ms=virgin_ts,
            underpowered_research_freeze=bool(block_reasons and (allow_research or force_gov)),
            governance_warnings=gov_warnings or None,
            universe_top_n=eff_top_n,
            replication_report_doc=rep_doc,
            mode=eff_mode,
            exec_tf=eff_exec_tf,
            rf_annual_pct=float(getattr(args, "rf_annual_pct", 4.0)),
        )
        print(f"[lockbox freeze] frozen -> {fp} | sha256 -> {sp}")
        return 0
    if args.lb_action in ("eval", "evaluate"):
        from_rep = getattr(args, "from_report", None)
        if not from_rep and (args.roi is None or args.sharpe is None or args.mdd is None):
            print(
                "[lockbox eval error] Provide --from-report <rep_virgin/replication_report.json> OR all three --roi, --sharpe, --mdd.",
                file=sys.stderr,
            )
            return 2
        try:
            if from_rep:
                res = evaluate_virgin_lockbox(root, from_report=from_rep)
            else:
                res = evaluate_virgin_lockbox(
                    root,
                    {"roi_pct": args.roi, "sharpe_ann": args.sharpe, "max_drawdown_pct": args.mdd},
                )
        except (ValueError, RuntimeError, FileNotFoundError) as exc:
            print(f"[lockbox eval error] {exc}", file=sys.stderr)
            return 2
        _safe_refresh_html_report(root)
        print(f"[lockbox eval] VERDICT={res['verdict']} checks={res['checks']} reasons={res.get('verdict_reasons')}")
        return 0 if res["verdict"] == "PASS" else 1
    return 2


def _cmd_batch_dsr(args: argparse.Namespace) -> int:
    doc = compute_batch_dsr(
        args.dir,
        split=args.split,
        rf_annual_pct=args.rf_annual_pct,
        write_json=True,
    )
    print(
        f"[batch-dsr] split={doc['split']} Rf={doc['rf_annual_pct']:.1f}% | "
        f"strategies={doc['n_strategies']} N_raw={doc['n_raw']} N_eff_corr={doc['n_eff_corr']:.2f} | "
        f"SR*(N_eff)={doc['sr_star_ann_n_eff_corr']:.2f} SR*(N_raw)={doc['sr_star_ann_n_raw']:.2f} | "
        f"DSR>=0.95: {doc['survivors_dsr95_n_eff']}(N_eff) / {doc['survivors_dsr95_n_raw']}(N_raw) -> {Path(args.dir) / 'batch_dsr.json'}"
    )
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    target_dir = Path(args.dir)
    if not target_dir.exists():
        print(f"[report error] Path not found: {target_dir}", file=sys.stderr)
        return 2
    if args.leaderboard:
        res = render_leaderboard_report(
            target_dir,
            out_path=args.output,
            rf_annual_pct=args.rf_pct,
            also_render_children=not args.no_children,
        )
        out_p = Path(res["leaderboard_path"])
        fn = res["funnel"]
        print(
            f"[report:leaderboard] -> {out_p} | children={res['children_rendered']} | "
            f"total={fn['total']} pass={fn['virgin_pass']} inconc={fn['virgin_inconclusive']} "
            f"fail={fn['virgin_fail']} gated={fn['gated_total']}"
        )
    else:
        out_p = render_strategy_report(target_dir, out_path=args.output, rf_annual_pct=args.rf_pct)
        print(f"[report] -> {out_p}")
    if args.open:
        webbrowser.open(out_p.resolve().as_uri())
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rea-quant",
        description="Reverse Engineer Any Quant Strategy -> STRATEGY.md + report.html + Causal Replication",
    )
    p.add_argument("--version", action="version", version=f"rea-quant {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="Run zero-API-key multi-archetype ground-truth demo")
    p_demo.add_argument("--archetype", default="all", choices=["all", *ARCHETYPES])
    p_demo.add_argument("-o", "--output", default="out/demo")
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.set_defaults(func=_cmd_demo)

    p_fetch = sub.add_parser("fetch", help="Fetch public strategy ledger (no API key)")
    p_fetch.add_argument("--venue", required=True, choices=["binance-copy", "okx-copy", "hyperliquid", "polymarket"])
    p_fetch.add_argument("--target", required=True, help="Portfolio ID, OKX uniqueCode, or 0x wallet/proxy address")
    p_fetch.add_argument("-o", "--output", required=True)
    p_fetch.set_defaults(func=_cmd_fetch)

    p_fm = sub.add_parser("fetch-market", help="Fetch geo-451-safe OHLCV / MTF / funding / OI / spot / liquid universe")
    p_fm.add_argument("input", nargs="?", default=None, help="Path to ledger directory or CSV file (optional in standalone --symbols mode)")
    p_fm.add_argument("-o", "--output", default=None, help="Output market directory (default: <input>/market; required standalone)")
    p_fm.add_argument("--symbols", default=None, help="Comma-separated symbols for ledger-free standalone fetch (e.g. BTCUSDT,ETHUSDT)")
    p_fm.add_argument("--since", default=None, help="Start UTC ISO8601 or epoch ms (standalone mode)")
    p_fm.add_argument("--until", default=None, help="End UTC ISO8601 or epoch ms (standalone mode)")
    p_fm.add_argument("--venue", default="binance", help="Venue for standalone fetch (default: binance)")
    p_fm.add_argument("--tf", default="1m", choices=["1m", "5m", "15m", "1h", "4h", "1d"])
    p_fm.add_argument("--top-n", type=int, default=25, help="Max top traded symbols to fetch (ledger_only mode)")
    p_fm.add_argument("--benchmark", default="BTCUSDT", help="Benchmark symbol to include (or 'none')")
    p_fm.add_argument("--universe-mode", default="ledger_only", choices=["ledger_only", "venue_top_liquid"])
    p_fm.add_argument("--universe-size", type=int, default=100, help="Top liquid venue contracts when venue_top_liquid")
    p_fm.add_argument("--pre-window-days", type=int, default=0, help="Extra pre-window warmup days")
    p_fm.add_argument("--cutoff-utc", default=None, help="Hard UTC timestamp cutoff (ISO8601) truncating saved bars")
    p_fm.add_argument("--context-tfs", default=None, help="Comma-separated higher TFs to save in subdirs (e.g. 1h,4h,1d)")
    p_fm.add_argument("--include-mark-price", action="store_true", help="Also fetch mark-price klines (Binance UM)")
    p_fm.add_argument("--include-funding", action="store_true", help="Also save standalone & merged historical funding rates")
    p_fm.add_argument("--include-oi", action="store_true", help="Best-effort 1h open interest with retention coverage audit")
    p_fm.add_argument("--include-spot", action="store_true", help="Also fetch Binance Spot OHLCV into spot/ subdir for real basis MDD")
    p_fm.add_argument("--skip-existing", action="store_true", help="Skip downloading symbols whose files already exist locally")
    p_fm.set_defaults(func=_cmd_fetch_market)

    p_dis = sub.add_parser("dissect", help="Dissect a local ledger directory or CSV file")
    p_dis.add_argument("input", help="Path to ledger directory or CSV file")
    p_dis.add_argument("-o", "--output", required=True)
    p_dis.add_argument("--name", default=None)
    p_dis.add_argument("--sibling", default=None, help="Optional sibling portfolio JSON/dir for cross-account sync")
    p_dis.add_argument("--market-dir", default=None, help="Optional local OHLCV / 1s / MTF bars directory")
    p_dis.add_argument("--initial-balance", type=float, default=None)
    p_dis.add_argument("--since", default=None, help="Half-open start UTC ISO8601 or epoch ms (preserves pre-since warmup)")
    p_dis.add_argument("--until", default=None, help="Half-open end UTC ISO8601 or epoch ms (truncates future market bars)")
    p_dis.add_argument("--era", default="all", choices=["all", "auto-post-break", "pre-break"])
    p_dis.add_argument("--mtf", default="auto", help="Multi-TF context: auto | none | csv e.g. 4h,1d")
    p_dis.add_argument("--benchmarks", default="auto", help="Benchmark series: auto | none | csv symbols")
    p_dis.add_argument("--seed", type=int, default=42)
    p_dis.set_defaults(func=_cmd_dissect)

    p_rep = sub.add_parser("replicate", help="Run single frozen-spec causal strategy replication")
    p_rep.add_argument("spec", help="Path to strategy_spec.json or dissected package directory")
    p_rep.add_argument("--market-dir", required=True, help="Local market OHLCV directory")
    p_rep.add_argument("-o", "--output", default=None, help="Output directory for replication artifacts")
    p_rep.add_argument("--ledger", default=None, help="Optional ledger dir for universe survivorship audit")
    p_rep.add_argument(
        "--kernel",
        default="auto",
        choices=[
            "auto",
            "passive_wick_ladder",
            "cross_sectional_rotational",
            "asymmetric_cta",
            "pairs_spread",
            "funding_carry",
        ],
    )
    p_rep.add_argument("--spec-variant", default="hardened", choices=["hardened", "faithful"])
    p_rep.add_argument("--timing", default="next_bar_strict", choices=["next_bar_strict", "close_confirmed"])
    p_rep.add_argument("--mode", default="auto", choices=["auto", "long_only", "long_short_neutral", "both"])
    p_rep.add_argument("--exec-tf", default="auto", choices=["auto", "1m", "5m", "15m", "1h", "4h", "1d"])
    p_rep.add_argument("--since", default=None)
    p_rep.add_argument("--until", default=None)
    p_rep.add_argument("--universe-top-n", type=int, default=None, help="Causal universe top-N cap (default: 80, or frozen lockbox value)")
    p_rep.add_argument("--maker-fee-bps", type=float, default=2.0)
    p_rep.add_argument("--taker-fee-bps", type=float, default=5.0)
    p_rep.add_argument("--slippage-bps", type=float, default=5.0)
    p_rep.add_argument("--rf-annual-pct", type=float, default=4.0, help="Annual risk-free hurdle rate in percent (default: 4.0)")
    p_rep.add_argument("--allow-zero-cost-debug", action="store_true")
    p_rep.add_argument("--ablate-components", action="store_true", help="Dev-only component ablations")
    p_rep.add_argument("--risk-audit", action="store_true", help="Dev-only risk / timing-parity audit")
    p_rep.add_argument("--eval-tag", default="DEV", choices=["DEV", "SPENT_DIAGNOSTIC", "VIRGIN_LOCKBOX"])
    p_rep.add_argument("--trial-ledger", default=None, help="Optional path to append-only trial_ledger.jsonl")
    p_rep.set_defaults(func=_cmd_replicate)

    p_gap = sub.add_parser("diagnose-gap", help="Dev-only 4-layer replication gap diagnosis & causal error-diff")
    p_gap.add_argument("input", help="Path to ledger directory or dissected package directory")
    p_gap.add_argument("--market-dir", required=True, help="Local market OHLCV directory")
    p_gap.add_argument("--sim", default=None, help="Replication output dir or sim_trades.json path")
    p_gap.add_argument("--dev-end", required=True, help="Exclusive Dev end UTC ISO8601 or epoch ms (Virgin Barrier checked!)")
    p_gap.add_argument("--dev-start", default=None, help="Optional inclusive Dev start UTC ISO8601 or epoch ms")
    p_gap.add_argument("--eval-tag", default="DEV", choices=["DEV", "SPENT_DIAGNOSTIC"])
    p_gap.add_argument("--match-tol-min", type=int, default=60)
    p_gap.add_argument("--match-tol-hours", default=None, help="Comma-separated extra tolerances in hours (e.g. 4,12)")
    p_gap.add_argument("--universe-top-n", type=int, default=80)
    p_gap.add_argument("--rebalance-hour-utc", default="auto", help="UTC rebalance hour (0..23) or 'auto'")
    p_gap.add_argument("--n-subperiods", type=int, default=3)
    p_gap.add_argument("--fdr-alpha", type=float, default=0.05)
    p_gap.add_argument("--max-clauses", type=int, default=3)
    p_gap.add_argument("--virgin-manifest", default=None, help="Optional JSON declaring virgin_start_ts_ms")
    p_gap.add_argument("--trial-ledger", default=None, help="Optional path to append-only trial_ledger.jsonl")
    p_gap.add_argument("-o", "--output", default=None, help="Output directory for gap_diagnosis.{json,md}")
    p_gap.set_defaults(func=_cmd_diagnose_gap)

    p_rs = sub.add_parser("render-spec", help="Render conformant STRATEGY.md package from a text_spec strategy_spec.json")
    p_rs.add_argument("spec", help="Path to text_spec strategy_spec.json")
    p_rs.add_argument("-o", "--output", default=None, help="Output package directory (default: parent dir of spec)")
    p_rs.set_defaults(func=_cmd_render_spec)

    p_chk = sub.add_parser("check", help="Validate STRATEGY.md v1 conformance invariants")
    p_chk.add_argument("dir")
    p_chk.set_defaults(func=_cmd_check)

    p_rev = sub.add_parser("review", help="Emit review_tasks.json for flagged ambiguities")
    p_rev.add_argument("dir")
    p_rev.set_defaults(func=_cmd_review)

    p_app = sub.add_parser("apply-review", help="Fuse review_answers.json without mutating observed facts")
    p_app.add_argument("dir")
    p_app.add_argument("--by", default="agent")
    p_app.set_defaults(func=_cmd_apply_review)

    p_lb = sub.add_parser("lockbox", help="Pre-registered SHA-256 Virgin Lockbox freeze/eval")
    lb_sub = p_lb.add_subparsers(dest="lb_action", required=True)
    p_lbf = lb_sub.add_parser("freeze", help="Freeze strategy_spec.json with SHA-256")
    p_lbf.add_argument("dir")
    p_lbf.add_argument("--spec", default=None)
    p_lbf.add_argument("--spec-variant", default="hardened", choices=["hardened", "faithful"])
    p_lbf.add_argument("--replication-report", default=None)
    p_lbf.add_argument("--universe-top-n", type=int, default=None, help="Freeze causal universe top-N cap into lockbox_freeze.json")
    p_lbf.add_argument("--mode", default="auto", choices=["auto", "long_only", "long_short_neutral", "both"])
    p_lbf.add_argument("--exec-tf", default="auto", choices=["auto", "1m", "5m", "15m", "1h", "4h", "1d"])
    p_lbf.add_argument("--rf-annual-pct", type=float, default=4.0)
    p_lbf.add_argument("--virgin-start-utc", default=None, help="Register Virgin Lockbox start UTC for diagnose-gap barrier")
    p_lbf.add_argument("--allow-underpowered-research-freeze", action="store_true")
    p_lbf.add_argument("--force-override-governance", action="store_true", help="Explicitly override HIGH_INSTITUTIONAL_BARRIER / governance freeze blocks")
    p_lbf.set_defaults(func=_cmd_lockbox)
    p_lbe = lb_sub.add_parser("eval", aliases=["evaluate"], help="One-shot 3-state evaluation of frozen virgin lockbox")
    p_lbe.add_argument("dir")
    p_lbe.add_argument("--from-report", default=None, help="Path to rep_virgin/replication_report.json (auto-verifies eval_tag & SHA-256)")
    p_lbe.add_argument("--roi", type=float, default=None)
    p_lbe.add_argument("--sharpe", type=float, default=None)
    p_lbe.add_argument("--mdd", type=float, default=None)
    p_lbe.set_defaults(func=_cmd_lockbox)

    p_bdsr = sub.add_parser("batch-dsr", help="Compute batch-level N_raw / N_eff_corr / SR* & HAC-DSR across an audit root")
    p_bdsr.add_argument("dir", help="Audit root directory containing strategy subdirectories")
    p_bdsr.add_argument("--split", default="dev", choices=["dev", "virgin", "virgin_lockbox"])
    p_bdsr.add_argument("--rf-annual-pct", type=float, default=4.0)
    p_bdsr.set_defaults(func=_cmd_batch_dsr)

    p_rpt = sub.add_parser("report", help="Render zero-CDN offline interactive report.html or batch leaderboard.html")
    p_rpt.add_argument("dir", help="Strategy package directory (or audit root when --leaderboard is set)")
    p_rpt.add_argument("--leaderboard", action="store_true", help="Render batch leaderboard.html + all child report.html files")
    p_rpt.add_argument("--no-children", action="store_true", help="With --leaderboard, skip regenerating individual child report.html")
    p_rpt.add_argument("--rf-pct", type=float, default=4.0, help="Annual risk-free hurdle rate in percent (default: 4.0)")
    p_rpt.add_argument("-o", "--output", default=None, help="Optional custom output HTML path")
    p_rpt.add_argument("--open", action="store_true", help="Open generated HTML report in default browser")
    p_rpt.set_defaults(func=_cmd_report)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
