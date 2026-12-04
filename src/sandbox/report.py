from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Final

from .report_data import ReportArtifactError, ReportData, load_report_data
from .report_sections import (
    render_chart,
    render_family,
    render_integrity_banner,
    render_metrics,
    render_monte_carlo,
    render_next_step,
    render_per_symbol,
    render_provenance,
    render_regime,
    render_resolved_config,
    render_trades,
    render_verdict,
)

THEME_PATH: Final = Path(__file__).with_name("report_theme.css")
MTM_THEME_EXTENSION: Final = """
.two-book-section {
  min-width: 0;
}

.two-book-metrics {
  grid-template-columns: repeat(3, minmax(0, 1fr));
}

@media (max-width: 600px) {
  .two-book-grid {
    grid-template-columns: minmax(0, 1fr);
  }
}

@media (max-width: 480px) {
  .two-book-metrics {
    grid-template-columns: minmax(0, 1fr);
  }
}
"""
MONTE_CARLO_THEME_EXTENSION: Final = """
.mc-tag {
  background: var(--grid);
  border: 1px solid var(--border);
  border-radius: 999px;
  color: var(--ink-2);
  font-size: 0.6875rem;
  font-weight: 600;
  letter-spacing: 0.04em;
  margin-left: var(--space-2);
  padding: 2px 8px;
  text-transform: uppercase;
  vertical-align: middle;
}

.mc-subhead {
  color: var(--ink-3);
  font-size: 0.6875rem;
  font-weight: 650;
  letter-spacing: 0.04em;
  margin: 0 0 var(--space-2);
  text-transform: uppercase;
}

.mc-tail + .mc-subhead {
  margin-top: var(--space-5);
}

.mc-tail {
  color: var(--ink-2);
  display: flex;
  flex-wrap: wrap;
  gap: var(--space-3);
  font-size: 0.75rem;
  list-style: none;
  margin: var(--space-3) 0 0;
  padding: 0;
}

.area-monte-carlo .metric-context {
  margin-top: var(--space-4);
}
"""


def render_report_html(run_directory: Path) -> str:
    """Render one deterministic, offline Variant C Loop Card document."""
    return render_report_data(load_report_data(run_directory))


def render_report_data(data: ReportData) -> str:
    """Render one typed report snapshot without reading artifact paths again."""
    try:
        theme = THEME_PATH.read_text(encoding="utf-8")
    except OSError as error:
        raise ReportArtifactError(detail=f"cannot load the report theme: {error}") from error
    if data.metrics.mtm is not None:
        theme += MTM_THEME_EXTENSION
    if data.metrics.monte_carlo is not None:
        theme += MONTE_CARLO_THEME_EXTENSION
    manifest = data.manifest
    strategy = escape(manifest.strategy_name, quote=True)
    run_suffix = manifest.run_id[-5:]
    family = escape(manifest.family, quote=True)
    window_start = escape(manifest.window.start, quote=True)
    window_end = escape(manifest.window.end, quote=True)
    timeframe = escape(manifest.timeframe, quote=True)
    symbols = ", ".join(escape(symbol, quote=True) for symbol in manifest.symbols)
    engine = escape(manifest.pinned.metric_engine, quote=True)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="Ark Strategy Sandbox evidence report for {strategy}.">
  <link rel="icon" href="data:,">
  <title>Sandbox Run Report — {strategy} · {run_suffix}</title>
  <style>{theme}</style>
</head>
<body>
  <a class="skip-link" href="#report-main">Skip to report</a>
  <main class="report-shell" id="report-main">
    <header class="masthead">
      <div>
        <p class="overline">Ark Strategy Sandbox · Loop Card</p>
        <h1>{strategy}<span class="run-id">run {run_suffix}</span></h1>
        <p class="masthead-meta">family <b>{family}</b> · window <b>{window_start} → {window_end}</b> · <b>{timeframe}</b> · <b>{symbols}</b> · engine <b>{engine}</b></p>
      </div>
      {render_verdict(data)}
    </header>
    {render_integrity_banner(data)}
    <div class="report-grid">
      <div class="report-main">
        {render_metrics(data)}
        {render_monte_carlo(data)}
        {render_chart(data)}
        {render_per_symbol(data)}
        {render_regime(data)}
        {render_trades(data)}
        {render_resolved_config(data)}
      </div>
      <aside class="report-rail" aria-label="Family context, guidance and provenance">
        {render_family(data)}
        {render_next_step(data)}
        {render_provenance(data)}
      </aside>
    </div>
  </main>
</body>
</html>
"""
