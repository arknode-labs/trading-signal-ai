from __future__ import annotations

from html import escape
from typing import assert_never

from .artifact_schema import DeflationStamp, MonteCarloStatus, RegimeCell
from .report_charts import render_dsr_strip, render_equity_chart, render_trial_strip
from .report_data import ReportData, ReportTrade

FAMILY_EXHAUSTION_N = 25
TRADES_COLLAPSE_AT = 200

_EXIT_CHIPS = {"stop_loss": "chip-stop", "take_profit": "chip-tp"}

_VERDICT_STATE = {
    DeflationStamp.GREEN: "green",
    DeflationStamp.YELLOW: "yellow",
    DeflationStamp.RED: "red",
    DeflationStamp.OFF_LEDGER: "gray",
}
_VERDICT_WORD = {
    DeflationStamp.GREEN: "GREEN",
    DeflationStamp.YELLOW: "YELLOW",
    DeflationStamp.RED: "RED",
    DeflationStamp.OFF_LEDGER: "OFF-LEDGER",
}
_VERDICT_LEDGER = {
    DeflationStamp.GREEN: "ON-LEDGER · GRADUATED",
    DeflationStamp.YELLOW: "ON-LEDGER · GRADUABLE",
    DeflationStamp.RED: "KILLED · SEARCH-EXHAUSTED",
    DeflationStamp.OFF_LEDGER: "EXPLORATORY · NOT GRADUABLE",
}


def _safe(value: str) -> str:
    return escape(value, quote=True)


def _number(value: float | None, digits: int = 2) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _percent(value: float | None, digits: int = 2, *, signed: bool = False) -> str:
    if value is None:
        return "—"
    sign = "+" if signed and value > 0 else ""
    return f"{sign}{value:.{digits}f}%"


def _sign_class(value: float | None) -> str:
    if value is None or value == 0:
        return ""
    return "positive" if value > 0 else "negative"


def _exit_chip(reason: str) -> str:
    return _EXIT_CHIPS.get(reason, "chip-timeout")


def _status_class(stamp: DeflationStamp) -> str:
    match stamp:
        case DeflationStamp.GREEN:
            return "stamp-green"
        case DeflationStamp.YELLOW:
            return "stamp-yellow"
        case DeflationStamp.RED:
            return "stamp-red"
        case DeflationStamp.OFF_LEDGER:
            return "stamp-off-ledger"
        case unreachable:
            assert_never(unreachable)


def _card_class(stamp: DeflationStamp) -> str:
    match stamp:
        case DeflationStamp.YELLOW | DeflationStamp.OFF_LEDGER:
            return "card warning area-family"
        case DeflationStamp.RED:
            return "card critical area-family"
        case DeflationStamp.GREEN:
            return "card area-family"
        case unreachable:
            assert_never(unreachable)


def render_verdict(data: ReportData) -> str:
    """The masthead verdict badge driven by the family deflation stamp."""
    deflation = data.metrics.deflation
    stamp = deflation.stamp
    state = _VERDICT_STATE[stamp]
    word = _VERDICT_WORD[stamp]
    gate_line = f"DSR {_number(deflation.family_dsr)} / {_number(deflation.dsr_threshold)}"
    ledger_line = _VERDICT_LEDGER[stamp]
    aria = f"Verdict: {word}. {gate_line}. {ledger_line}."
    return f"""<div class="verdict verdict-{state}" role="status" aria-label="{aria}">
  <span class="verdict-word">{word}</span>
  <span class="verdict-gate num">{gate_line}</span>
  <span class="verdict-ledger">{ledger_line}</span>
</div>"""


def render_integrity_banner(data: ReportData) -> str:
    if not data.integrity_warnings:
        return ""
    items = "".join(f"<li>{_safe(warning)}</li>" for warning in data.integrity_warnings)
    return f"""<section class="card critical area-integrity" role="alert" aria-labelledby="integrity-title">
  <h2 id="integrity-title">Integrity warning</h2>
  <p>This report rendered from immutable, hash-verified artifacts, but one or more within-run consistency checks did not pass. Treat the figures below with caution and reconcile against the sealed ledger record.</p>
  <ul class="next-list">{items}</ul>
</section>"""


def _metric_tile(label: str, value: str, style: str, sub: str) -> str:
    # Inputs must be pre-trusted: all callers pass constant labels + numeric-formatted values/subs.
    # If a future caller passes artifact-derived text, escape it via _safe before this call.
    class_attr = f' class="num {style}"' if style else ' class="num"'
    return f'<div class="metric-tile"><dt>{label}</dt><dd{class_attr}>{value}<span class="sub">{sub}</span></dd></div>'


def render_metrics(data: ReportData) -> str:
    legacy = data.metrics.legacy
    canonical = data.metrics.canonical
    deflation = data.metrics.deflation
    wins = sum(1 for trade in data.trades if trade.pnl_pct > 0)
    losses = len(data.trades) - wins
    max_drawdown = canonical.max_drawdown_pct
    drawdown = _percent(-abs(max_drawdown)) if max_drawdown is not None else _number(None)
    equity_low = min((float(point.equity) for point in data.equity), default=None)
    drawdown_sub = "" if equity_low is None else f"equity low {equity_low:.2f}"

    tiles = [
        _metric_tile(
            "Sharpe (canonical)",
            _number(canonical.sharpe),
            _sign_class(canonical.sharpe),
            "capacity-limited NAV book",
        ),
        _metric_tile("Calmar", _number(canonical.calmar), _sign_class(canonical.calmar), "canonical"),
        _metric_tile(
            "Total return",
            _percent(canonical.total_return_pct, signed=True),
            _sign_class(canonical.total_return_pct),
            f"Sortino {_number(canonical.sortino)}",
        ),
        _metric_tile("Max drawdown", drawdown, "negative" if max_drawdown else "", drawdown_sub),
        _metric_tile("Win rate", _percent(legacy.win_rate * 100, 1), "", f"{wins}W · {losses}L"),
        _metric_tile("Trades", str(legacy.n_trades), "", f"canonical {canonical.n_trades}"),
        _metric_tile(
            "Avg hold",
            f"{legacy.avg_hold_bars:.0f} bars",
            "",
            f"avg {_percent(legacy.avg_trade_pnl_pct, signed=True)}/trade",
        ),
    ]
    dsr = deflation.family_dsr
    if dsr is None:
        tiles.append(
            '<div class="metric-tile"><dt>Family DSR</dt><dd class="unavailable" aria-label="Unavailable">—</dd></div>'
        )
    else:
        tiles.append(_metric_tile("Family DSR", _number(dsr), "" if dsr >= 0.95 else "negative", "gate ≥ 0.95"))

    canonical_text = (
        f"Canonical metrics (capacity-limited confidence-priority NAV book) — Sharpe {_number(canonical.sharpe)} · "
        f"Sortino {_number(canonical.sortino)} · Calmar {_number(canonical.calmar)} · "
        f"Total return {_percent(canonical.total_return_pct, signed=True)} · "
        f"legacy = uncapped pooled per-trade book"
    )
    realized_metrics = f"""<section class="area-metrics" aria-labelledby="headline-metrics">
  <h2 class="visually-hidden" id="headline-metrics">Headline metrics</h2>
  <dl class="metrics">{"".join(tiles)}</dl>
  <p class="metric-context secondary num">{canonical_text}</p>
</section>"""
    mtm = data.metrics.mtm
    if mtm is None:
        return realized_metrics
    realized_drawdown = (
        "-"
        if canonical.max_drawdown_pct is None
        else "0.00%"
        if canonical.max_drawdown_pct == 0
        else f"-{_number(canonical.max_drawdown_pct)}%"
    )
    mtm_drawdown = (
        "-"
        if mtm.max_drawdown_pct is None
        else "0.00%"
        if mtm.max_drawdown_pct == 0
        else f"-{_number(mtm.max_drawdown_pct)}%"
    )
    comparison = f"""<section class="card" aria-labelledby="two-book-title">
  <h2 id="two-book-title">Realized vs mark-to-market NAV</h2>
  <div class="showcase-grid two-book-grid">
    <section class="two-book-section" aria-labelledby="realized-book-title">
      <h2 id="realized-book-title">Realized on exit</h2>
      <dl class="metrics two-book-metrics">
        {_metric_tile("Sharpe", _number(canonical.sharpe), _sign_class(canonical.sharpe), "daily_returns.csv")}
        {_metric_tile("Max drawdown", realized_drawdown, "negative" if canonical.max_drawdown_pct else "", "exit-booked path")}
        {_metric_tile("Calmar", _number(canonical.calmar), _sign_class(canonical.calmar), "canonical")}
      </dl>
    </section>
    <section class="two-book-section" aria-labelledby="mtm-book-title">
      <h2 id="mtm-book-title">Mark to market</h2>
      <dl class="metrics two-book-metrics">
        {_metric_tile("Sharpe", _number(mtm.sharpe), _sign_class(mtm.sharpe), "daily closes")}
        {_metric_tile("Max drawdown", mtm_drawdown, "negative" if mtm.max_drawdown_pct else "", "open positions marked")}
        {_metric_tile("Calmar", _number(mtm.calmar), _sign_class(mtm.calmar), "path risk")}
      </dl>
    </section>
  </div>
  <p class="metric-context secondary">MTM values render only after terminal NAV reconciliation against the canonical realized book passes. Phase 1 is measure-only. Family DSR remains pinned to <code>daily_returns.csv:daily_return</code>.</p>
</section>"""
    return realized_metrics + "\n" + comparison


def _envelope_row(
    label: str,
    observed: float,
    band: dict[float, float],
    digits: int = 2,
    *,
    percent: bool = True,
) -> str:
    formatter = _percent if percent else _number
    return (
        f'<tr><td class="left">{label}</td>'
        f'<td class="num">{formatter(observed, digits)}</td>'
        f'<td class="num">{formatter(band[0.05], digits)}</td>'
        f'<td class="num">{formatter(band[0.50], digits)}</td>'
        f'<td class="num">{formatter(band[0.95], digits)}</td></tr>'
    )


def _mc_cost_conditioning(data: ReportData) -> str:
    envelope = data.metrics.monte_carlo
    if envelope is None:  # pragma: no cover - caller already guards this
        return ""
    costs = envelope.cost_assumptions
    funding = "included" if costs.include_funding_costs else "excluded"
    return (
        '<p class="metric-context secondary"><b>'
        f"{_safe(envelope.cost_conditioning)}</b>: fees {_number(costs.fees_pct_per_side)}%/side, "
        f"slippage {_safe(costs.slippage_model)}, funding {funding}. "
        "Monte Carlo inherits these inputs and does not add missing cost or funding realism.</p>"
    )


def render_monte_carlo(data: ReportData) -> str:
    """The advisory path-risk envelope beside the run's own path (#448).

    Renders no envelope card for runs sealed before it existed. Renders an explicit
    unavailable state — never a plausible-looking band — whenever the mark-to-market
    series could not support a screen.
    """
    envelope = data.metrics.monte_carlo
    if envelope is None:
        return ""
    header = """<section class="card area-monte-carlo" aria-labelledby="monte-carlo-title">
  <h2 id="monte-carlo-title">Path-risk envelope <span class="mc-tag">advisory</span></h2>"""
    cost_conditioning = _mc_cost_conditioning(data)
    if envelope.status is not MonteCarloStatus.OK or envelope.observed is None:
        return f"""{header}
  <p class="unavailable" role="status">Unavailable — {_safe(envelope.reason)}</p>
  <p class="metric-context secondary">The screen reads <code>mtm_daily_returns.csv</code> only. It never falls back to the realized-on-exit series, so no envelope is drawn from an input that cannot support one.</p>
  {cost_conditioning}
</section>"""

    bands: dict[str, dict[float, float]] = {}
    for quantile in envelope.quantiles:
        bands.setdefault(quantile.statistic, {})[quantile.level] = quantile.value
    observed = envelope.observed
    rows = "".join(
        (
            _envelope_row("Max drawdown", observed.max_drawdown_pct, bands["max_drawdown_pct"]),
            _envelope_row("Terminal return", observed.terminal_return_pct, bands["terminal_return_pct"]),
            _envelope_row("Time under water", observed.time_under_water_pct, bands["time_under_water_pct"], 1),
        )
    )
    if observed.sharpe is not None and "sharpe" in bands:
        rows += _envelope_row(
            "Sharpe cross-check of PSR/DSR",
            observed.sharpe,
            bands["sharpe"],
            percent=False,
        )
        sharpe_note = (
            "<b>Sharpe cross-check of PSR/DSR:</b> DSR already adjusts for skew, kurtosis, "
            "and AR(1) serial dependence. The Monte Carlo interval checks consistency; "
            "disagreement is a flag, not a competing Sharpe."
        )
    else:
        sharpe_note = (
            "This sealed sandbox-mc/v1 envelope predates the Sharpe cross-check; no competing Sharpe is inferred."
        )
    tail = "".join(
        f'<li>MDDaR{int(level * 100)} <b class="num">{_percent(bands["max_drawdown_pct"][level])}</b></li>'
        for level in envelope.mddar_levels
        if level in bands["max_drawdown_pct"]
    )
    sensitivity = "".join(
        f'<tr><td class="left num">{entry.block_length}d</td>'
        f'<td class="num">{_percent(entry.median_max_drawdown_pct)}</td>'
        f'<td class="num">{_percent(entry.mddar_95_pct)}</td></tr>'
        for entry in envelope.block_sensitivity
    )
    return f"""{header}
  <h3 class="mc-subhead" id="mc-primary-title">Primary view · {envelope.primary_block_length}-day mean block · {envelope.n_replicates} paths</h3>
  <div class="table-region" role="region" aria-labelledby="mc-primary-title" tabindex="0">
    <table><caption>This run's path beside its resampled distribution</caption>
      <thead><tr><th class="left">Statistic</th><th>This run</th><th>P5</th><th>Median</th><th>P95</th></tr></thead>
      <tbody>{rows}</tbody>
    </table>
  </div>
  <ul class="mc-tail">{tail}</ul>
  <h3 class="mc-subhead" id="mc-sensitivity-title">Block-length sensitivity</h3>
  <div class="table-region" role="region" aria-labelledby="mc-sensitivity-title" tabindex="0">
    <table><caption>Every pinned block length is reported, so block-length dependence stays visible</caption>
      <thead><tr><th class="left">Mean block</th><th>Median max drawdown</th><th>MDDaR95</th></tr></thead>
      <tbody>{sensitivity}</tbody>
    </table>
  </div>
  <p class="metric-context secondary">{sharpe_note}</p>
  {cost_conditioning}
  <p class="metric-context secondary">Single sealed-window screen over {envelope.n_dense_days} dense mark-to-market days: how differently this window's own days could have been ordered. It is <b>not</b> an out-of-sample forecast — the sandbox runs one sealed window with no walk-forward folds and no holdout. Advisory only: it does not enter the DSR stamp, graduation eligibility, or any ranking. Sampler <code>{_safe(envelope.sampler)}</code>, seed <code>{_safe(envelope.seed or "")}</code>, all settings service-pinned.</p>
</section>"""


def render_chart(data: ReportData) -> str:
    return f"""<section class="card area-chart" aria-labelledby="chart-title">
  <h2 id="chart-title">Equity &amp; drawdown</h2>
  {render_equity_chart(data.equity)}
</section>"""


def render_per_symbol(data: ReportData) -> str:
    if not data.trades:
        return """<section class="card area-symbol" aria-labelledby="symbol-title">
  <h2 id="symbol-title">Per-symbol breakdown</h2>
  <p class="muted">No executed trades in the sealed evaluation window.</p>
</section>"""
    rows: list[str] = []
    for symbol in sorted({trade.ticker for trade in data.trades}):
        symbol_trades = [trade for trade in data.trades if trade.ticker == symbol]
        count = len(symbol_trades)
        wins = sum(1 for trade in symbol_trades if trade.pnl_pct > 0)
        win_rate = wins / count * 100.0
        sum_pnl = sum(trade.pnl_pct for trade in symbol_trades)
        avg_pnl = sum_pnl / count
        avg_hold = sum(trade.bars_held for trade in symbol_trades) / count
        sum_bar = min(50.0, abs(sum_pnl) / 20.0 * 50.0)
        bar_dir = "neg" if sum_pnl < 0 else "pos"
        rows.append(
            f'<tr><td class="left mono">{_safe(symbol)}</td>'
            f'<td class="num">{count}</td><td class="num">{wins}</td>'
            f'<td class="num"><span class="bar" aria-hidden="true"><i style="width:{win_rate:.1f}%"></i></span>{win_rate:.1f}%</td>'
            f'<td class="num {_sign_class(sum_pnl)}"><span class="bar bar-mid" aria-hidden="true"><i class="{bar_dir}" style="width:{sum_bar:.1f}%"></i></span>{_percent(sum_pnl, signed=True)}</td>'
            f'<td class="num {_sign_class(avg_pnl)}">{_percent(avg_pnl, signed=True)}</td>'
            f'<td class="num">{avg_hold:.0f} bars</td></tr>'
        )
    return f"""<section class="card area-symbol" aria-labelledby="symbol-title">
  <h2 id="symbol-title">Per-symbol breakdown</h2>
  <div class="table-region" role="region" aria-label="Per-symbol breakdown table" tabindex="0">
    <table><caption>Per-symbol performance breakdown</caption>
      <thead><tr><th class="left">Symbol</th><th>Trades</th><th>Wins</th><th>Win rate</th><th>Σ trade PnL</th><th>Avg PnL / trade</th><th>Avg hold</th></tr></thead>
      <tbody>{"".join(rows)}</tbody>
    </table>
  </div>
  <p class="muted" style="font-size:11px;margin-top:8px">Σ trade PnL is the arithmetic sum of per-trade returns (not compounded portfolio return).</p>
</section>"""


_TREND_ROWS = (("Bull", 0), ("Bear", 1), ("Chop", 2))
# Below this executed-trade count a bucket Sharpe is noise: its cell is muted (never hidden —
# the value and n stay visible) and excluded from the colour-scale magnitude.
REGIME_LOW_N = 5


def _regime_cell(cell: RegimeCell, scale: float) -> str:
    if cell.sharpe is None:
        aria = f"Canonical Sharpe unavailable, {cell.n} trades"
        return f'<td class="cell heat-cell unavailable" data-heat="0" aria-label="{aria}">—<span class="cell-n num">n={cell.n}</span></td>'
    # Diverging heat: magnitude 1..4 by |Sharpe| against a symmetric scale, signed so a strong
    # loss reads red and a strong gain reads blue (the old single-hue ramp hid the sign).
    magnitude = min(4, round(4 * abs(cell.sharpe) / scale)) if scale > 0 else 0
    heat = magnitude if cell.sharpe > 0 else -magnitude
    low_conf = " low-n" if cell.n < REGIME_LOW_N else ""
    confidence = " (low confidence)" if low_conf else ""
    aria = f"Canonical Sharpe {cell.sharpe:.2f}, {cell.n} trades{confidence}"
    return (
        f'<td class="cell heat-cell{low_conf}" data-heat="{heat}" aria-label="{aria}">'
        f'<span class="num">{cell.sharpe:.2f}</span><span class="cell-n num">n={cell.n}</span></td>'
    )


def render_regime(data: ReportData) -> str:
    """Regime-by-ticker Sharpe matrix; empty state for runs without report.regime_analysis."""
    matrix = data.metrics.regime_matrix
    if matrix is None:
        symbols = " ".join(_safe(symbol) for symbol in data.manifest.symbols)
        return f"""<section class="card area-regime" aria-labelledby="regime-title">
  <h2 id="regime-title">Regime × ticker matrix</h2>
  <div class="table-region" role="region" aria-label="Regime by ticker Sharpe matrix" tabindex="0">
    <table class="regime-table"><caption>Per-regime Sharpe by ticker: trend regime rows, volatility columns</caption>
      <thead><tr><th class="left">{symbols} · trend ↓ / vol →</th><th class="cell">Hi vol</th><th class="cell">Lo vol</th></tr></thead>
      <tbody>
        <tr><td class="left">Bull</td><td class="cell unavailable">—</td><td class="cell unavailable">—</td></tr>
        <tr><td class="left">Bear</td><td class="cell unavailable">—</td><td class="cell unavailable">—</td></tr>
        <tr><td class="left">Chop</td><td class="cell unavailable">—</td><td class="cell unavailable">—</td></tr>
      </tbody>
    </table>
  </div>
  <p class="regime-empty-note">No regime analysis for this run. Cells populate with per-regime Sharpe when the run is submitted with <code>report.regime_analysis: true</code>.</p>
</section>"""
    entries = ((matrix.pooled,) if matrix.pooled is not None else ()) + matrix.tickers
    # Scale the diverging ramp on robust buckets so one lone noisy outlier cannot wash the rest
    # out; fall back to every defined bucket when nothing clears the confidence floor.
    robust = [
        abs(cell.sharpe)
        for entry in entries
        for cell in entry.cells
        if cell.sharpe is not None and cell.n >= REGIME_LOW_N
    ]
    every = [abs(cell.sharpe) for entry in entries for cell in entry.cells if cell.sharpe is not None]
    scale = max(robust) if robust else (max(every) if every else 0.0)
    bodies = []
    for entry in entries:
        rows = "".join(
            f'<tr><td class="left">{label}</td>'
            f"{_regime_cell(entry.cells[trend * 2 + 1], scale)}"
            f"{_regime_cell(entry.cells[trend * 2], scale)}</tr>"
            for label, trend in _TREND_ROWS
        )
        pooled_entry = entry is matrix.pooled
        suffix = " (pooled across tickers)" if pooled_entry else ""
        open_tag = '<tbody class="regime-pooled">' if pooled_entry else "<tbody>"
        header = (
            f'<tr class="regime-ticker"><th class="left" colspan="3" scope="rowgroup">{_safe(entry.ticker)}{suffix}'
            f'<span class="muted"> · unclassified n={entry.n_unclassified}</span></th></tr>'
        )
        bodies.append(f"{open_tag}{header}{rows}</tbody>")
    return f"""<section class="card area-regime" aria-labelledby="regime-title">
  <h2 id="regime-title">Regime × ticker matrix</h2>
  <div class="table-region" role="region" aria-label="Regime by ticker Sharpe matrix" tabindex="0">
    <table class="regime-table"><caption>Per-regime canonical Sharpe by ticker: trend regime rows, volatility columns</caption>
      <thead><tr><th class="left">trend ↓ / vol →</th><th class="cell">Hi vol</th><th class="cell">Lo vol</th></tr></thead>
      {"".join(bodies)}
    </table>
  </div>
  <p class="muted" style="font-size:11px;margin-top:8px">Cells show the conditional canonical Sharpe of each bucket's executed trades (booked from initial capital — not a decomposition of the headline Sharpe); n = executed trades. Shading is by Sharpe sign — blue positive, red negative — and dimmed for buckets under {REGIME_LOW_N} trades (low confidence). Buckets under 2 trades show no Sharpe. Trades entered before the classifier has {matrix.warmup_bars} bars of history count as unclassified (classifier warmup; pre-window lookback bars cover this when the mirror has them).</p>
</section>"""


def render_family(data: ReportData) -> str:
    deflation = data.metrics.deflation
    dsr = _number(deflation.family_dsr)
    progress = min(deflation.family_n / FAMILY_EXHAUSTION_N * 100.0, 100.0)
    warnings = (
        "".join(f"<li>{_safe(warning)}</li>" for warning in deflation.warnings) or "<li>No deflation warnings.</li>"
    )
    dsr_strip = ""
    if deflation.family_dsr_history:
        dsr_strip = (
            '<p class="rail-sub">DSR vs N <span class="muted">(pass ≥ 0.95 · kill @ 25)</span></p>'
            + render_dsr_strip(tuple(deflation.family_dsr_history), FAMILY_EXHAUSTION_N)
        )
    accounting = data.metrics.trial_measurement
    accounting_copy = ""
    if accounting is not None:
        version = accounting.pinned_measurement_version
        accounting_copy = (
            '<p class="family-copy">Trial accounting: '
            f'<strong class="num">{accounting.behaviors_tested}</strong> behaviors tested · '
            f'<strong class="num">{accounting.duplicates_collapsed}</strong> duplicates collapsed · '
            f'<strong class="num">{accounting.imputed_zeros}</strong> imputed zeros · '
            f'<strong class="num">{accounting.unmeasurable_at_version}</strong> unmeasurable at version'
            f'<br><span class="muted">{_safe(accounting.policy_version)} · '
            f"{_safe(version.bars_version)} · {_safe(version.simcore_sha)}</span></p>"
        )
    return f"""<section class="{_card_class(deflation.stamp)}" aria-labelledby="family-title">
  <h2 id="family-title">Family context — {_safe(deflation.family)}</h2>
  <p><span class="stamp stamp-off-ledger">AS RECORDED</span> <span class="muted">immutable stamped-at-run projection</span></p>
  <p><span class="stamp {_status_class(deflation.stamp)}">{deflation.stamp.value} · DSR {dsr} / {_number(deflation.dsr_threshold)}</span></p>
  <p class="family-copy">Distinct trials in family <strong class="num">{deflation.family_n} / {FAMILY_EXHAUSTION_N}</strong> before search-exhausted.</p>
  <div class="progress" role="img" aria-label="Family trial use: {deflation.family_n} of {FAMILY_EXHAUSTION_N}"><div class="progress-fill" style="width:{progress:.2f}%"></div><div class="progress-kill"></div></div>
  <div class="progress-legend" aria-hidden="true"><span>0</span><span>kill @ {FAMILY_EXHAUSTION_N}</span></div>
  <p class="rail-sub">Family trial Sharpes <span class="muted">(behavior first-seen order · measured-zero imputations included)</span></p>
  {render_trial_strip(tuple(deflation.family_sharpe_history))}
  {dsr_strip}
  {accounting_copy}
  <p class="family-copy">Global distinct behavior trials: <strong class="num">{deflation.global_n}</strong></p>
  <ul class="next-list">{warnings}</ul>
</section>"""


def _trade_row(trade: ReportTrade) -> str:
    pnl_class = "positive" if trade.pnl_pct >= 0 else "negative"
    direction = "Long" if trade.direction == "long" else "Short"
    chip = _exit_chip(trade.exit_reason)
    return f"""<tr>
  <td class="left mono">{trade.entry_time.strftime("%Y-%m-%d %H:%M")}</td>
  <td class="left mono">{trade.exit_time.strftime("%Y-%m-%d %H:%M")}</td>
  <td class="left">{_safe(trade.ticker)}</td><td class="left">{direction}</td>
  <td>{trade.entry_price:.4f}</td><td>{trade.exit_price:.4f}</td><td>{trade.bars_held}</td>
  <td class="left"><span class="chip {chip}">{_safe(trade.exit_reason)}</span></td><td class="{pnl_class}">{_percent(trade.pnl_pct, signed=True)}</td>
</tr>"""


def render_trades(data: ReportData) -> str:
    count = len(data.trades)
    rows = (
        "".join(_trade_row(trade) for trade in data.trades)
        or '<tr><td colspan="9" class="table-empty"><span class="table-empty-message">No trades executed in the sealed evaluation window.</span></td></tr>'
    )
    wins = sum(1 for trade in data.trades if trade.pnl_pct > 0)
    losses = count - wins
    collapse_note = (
        "" if count <= TRADES_COLLAPSE_AT else ' <span class="muted">(runs over 200 trades render collapsed)</span>'
    )
    open_attr = " open" if count <= TRADES_COLLAPSE_AT else ""
    table = f"""<div class="table-region" role="region" aria-label="Executed trades table" tabindex="0">
  <table><caption>Executed trades — all {count} records</caption>
    <thead><tr><th class="left">Entry (UTC)</th><th class="left">Exit (UTC)</th><th class="left">Ticker</th><th class="left">Direction</th><th>Entry price</th><th>Exit price</th><th>Bars</th><th class="left">Exit reason</th><th>PnL</th></tr></thead>
    <tbody>{rows}</tbody>
  </table>
</div>"""
    return f"""<section class="card area-trades" aria-labelledby="trades-title">
  <h2 id="trades-title">Executed trades ({count})</h2>
  <details class="trades-details"{open_attr}>
    <summary class="num">{count} trades · {wins} wins / {losses} losses{collapse_note}</summary>
    {table}
  </details>
</section>"""


def render_resolved_config(data: ReportData) -> str:
    if not data.resolved_yaml.strip():
        return ""
    config_hash = data.manifest.resolved_config_sha256
    short = f"{config_hash[:8]}…{config_hash[-4:]}"
    return f"""<section class="card area-config" aria-labelledby="config-title">
  <h2 id="config-title">Resolved config</h2>
  <details class="config-details">
    <summary>run.yaml that produced this run <span class="muted">(sha-256 {short})</span></summary>
    <pre class="config">{_safe(data.resolved_yaml)}</pre>
  </details>
</section>"""


def render_next_step(data: ReportData) -> str:
    stamp = data.metrics.deflation.stamp
    match stamp:
        case DeflationStamp.GREEN:
            lead = "Family DSR clears the v1 gate line. Preserve the mechanism and move to preregistration review."
        case DeflationStamp.YELLOW:
            lead = (
                "Family DSR is below the gate line. Vary the mechanism, preregister the best run, or kill the family."
            )
        case DeflationStamp.RED:
            lead = "The family is search-exhausted without a pass. Preregister the best candidate or kill the family."
        case DeflationStamp.OFF_LEDGER:
            lead = (
                "This local run is off-ledger and non-graduable. Re-run through the counted service before comparison."
            )
        case unreachable:
            assert_never(unreachable)
    return f"""<section class="card area-next" aria-labelledby="next-title">
  <h2 id="next-title">Agent next-step</h2><p class="next-copy">{lead}</p>
</section>"""


def render_provenance(data: ReportData) -> str:
    manifest = data.manifest
    ledger = "ON-LEDGER / GRADUABLE" if manifest.on_ledger else "OFF_LEDGER / NON-GRADUABLE"
    symbols = " ".join(_safe(symbol) for symbol in manifest.symbols)
    return f"""<section class="card area-provenance" aria-labelledby="provenance-title">
  <h2 id="provenance-title">Provenance</h2>
  <p class="mono secondary">run_id <strong>{manifest.run_id}</strong> · submission_hash <strong>{manifest.submission_hash}</strong><br>
  bars_version <strong>{_safe(manifest.bars_version)}</strong> · simcore_sha <strong>{_safe(manifest.simcore_sha)}</strong> · headline engine <strong>{manifest.pinned.metric_engine}</strong><br>
  pinned: fees {_number(manifest.pinned.fees_pct)}%/side · slippage {_safe(manifest.pinned.slippage_model)} · funding off · entry {_safe(manifest.pinned.entry_price_mode)} · sealed ≤ {_safe(manifest.pinned.end_date_seal)}<br>
  portfolio pins: {manifest.portfolio_pinned.max_positions} slots · {_number(manifest.portfolio_pinned.position_size_pct * 100, 0)}%/slot · {_number(manifest.portfolio_pinned.leverage, 0)}x · priority {_safe(manifest.portfolio_pinned.priority_col)} · {_safe(manifest.portfolio_pinned.booking)} booking · ${manifest.portfolio_pinned.initial_capital:,.0f} base<br>
  {ledger} · window {_safe(manifest.window.start)} → {_safe(manifest.window.end)} · {_safe(manifest.timeframe)} · {symbols}</p>
</section>"""
