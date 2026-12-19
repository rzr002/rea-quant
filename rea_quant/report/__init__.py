"""Human-facing zero-CDN offline interactive report.html, leaderboard.html & share-card generators."""

from rea_quant.report.card import render_share_card_svg, render_view_card_svg, write_share_card
from rea_quant.report.html import render_strategy_html, render_strategy_report, write_html_report
from rea_quant.report.leaderboard import render_leaderboard_html, render_leaderboard_report
from rea_quant.report.loader import load_batch_audit_view, load_strategy_view

__all__ = [
    "load_strategy_view",
    "load_batch_audit_view",
    "render_strategy_html",
    "render_strategy_report",
    "render_leaderboard_html",
    "render_leaderboard_report",
    "write_html_report",
    "write_share_card",
    "render_share_card_svg",
    "render_view_card_svg",
]
