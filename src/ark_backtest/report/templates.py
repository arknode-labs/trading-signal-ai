"""
Markdown report templates for ArkBacktest.

Provides Jinja2-style string templates for generating human-readable
backtest reports. Used by ``ReportGenerator``.
"""

REPORT_HEADER = """# ArkBacktest Report: {experiment_name}

**Project:** {project_name}
**Model Type:** {model_type}
**Generated:** {timestamp}
**Elapsed:** {elapsed_seconds:.1f}s
"""

AGGREGATED_METRICS = """
## Pooled trade statistics

| Metric | Value |
|--------|-------|
| Total Trades | {total_trades} |
| Win Rate | {win_rate:.2%} |
| Avg Return | {avg_return_pct:.4f}% |
| Total Return | {total_return_pct:.2f}% |
| Compounded Return | {compounded_return_pct:.4f}% |
| Sharpe Ratio | {sharpe_ratio:.4f} |
| Max Drawdown | {max_drawdown_pct:.2f}% |
| Profit Factor | {profit_factor} |
| CAGR | {cagr_pct:.2f}% |
| MAR Ratio | {mar_ratio:.4f} |
| Avg Hold Hours | {avg_hold_hours:.1f} |
"""

PER_TICKER_HEADER = """
## Per-Ticker Results

| Ticker | Trades | Win Rate | Avg Return | Sharpe | Max DD |
|--------|--------|----------|------------|--------|--------|
"""

PER_TICKER_ROW = "| {ticker} | {trades} | {win_rate:.2%} | {avg_return:.4f}% | {sharpe:.4f} | {max_dd:.2f}% |"

COMPARISON_HEADER = """
## Approach Comparison

| Approach | Trades | Win Rate | Avg Return | Total Return | Sharpe | Max DD | PF |
|----------|--------|----------|------------|--------------|--------|--------|-----|
"""

COMPARISON_ROW = "| {approach} | {trades} | {win_rate:.2%} | {avg_return:.4f}% | {total_return:.2f}% | {sharpe:.4f} | {max_dd:.2f}% | {pf} |"

SIGNIFICANCE_SECTION = """
## Statistical Significance

{significance_report}
"""

WALK_FORWARD_HEADER = """
## Walk-Forward Folds

| Fold | Ticker | Train Bars | Test Bars | Trades | Win Rate | Sharpe |
|------|--------|------------|-----------|--------|----------|--------|
"""

WALK_FORWARD_ROW = "| {fold} | {ticker} | {train_bars} | {test_bars} | {trades} | {win_rate:.2%} | {sharpe:.4f} |"

ROUTING_DISTRIBUTION_HEADER = """
## V2 Strategy Selection Distribution

Percentage of trades routed to each strategy across all tickers.

| Strategy | Trades | % of Total |
|----------|--------|------------|
"""

ROUTING_DISTRIBUTION_ROW = "| {strategy} | {trades} | {pct:.1f}% |"

METALABEL_QUALITY_HEADER = """
## Per-Strategy MetaLabel Quality

How well each metalabel model discriminates wins from losses.

| Strategy | Mean PoP (Wins) | Mean PoP (Losses) | Gap | ROC-AUC | Trades |
|----------|-----------------|-------------------|-----|---------|--------|
"""

METALABEL_QUALITY_ROW = (
    "| {strategy} | {mean_pop_wins:.4f} | {mean_pop_losses:.4f} | {pop_gap:+.4f} | {roc_auc:.4f} | {n_trades} |"
)

VERDICT_SECTION = """
## Verdict

**{verdict}**: {reason}

Decision criteria (at T={threshold:.2f}):
- **DEPLOY**: v2_routed Sharpe > best_fixed AND > no_filter, with >= 20 trades
- **INVESTIGATE**: v2_routed > no_filter but not > best_fixed
- **ABORT**: v2_routed does not beat baselines
"""

MONTE_CARLO_HEADER = """
## Monte Carlo Risk Envelope ({mode})

Sampler: **{sampler}** · Replicates: **{n_replicates:,}** · OOS days: **{n_oos_days}** · Folds: **{n_folds}** · Primary block: **{primary_block_length}d** · Mode: **{mode}**

Observed backtest **beside** the simulated path-risk distribution at the preregistered {primary_block_length}-day block. {fold_boundary_note}

| Metric | Observed | Quantiles | Simulated |
|--------|----------|-----------|-----------|
"""

MONTE_CARLO_ROW = "| {metric} | {observed} | {quantiles} | {simulated} |"

MONTE_CARLO_TAIL = """
- **P(terminal loss):** {p_terminal_loss:.2%}
- **Terminal NAV ({nav_quantiles}):** {nav_values} (observed {nav_observed:.2f}, base {capital_base:.2f})
- **MC standard error (mean max drawdown):** {mc_se_mdd:.4f}
- **Sharpe interval is a _cross-check_ of PSR/DSR**, not a competing Sharpe number (DSR already adjusts skew/kurtosis + AR(1); disagreement is a flag).
- **Cost/funding conditioning:** {cost_conditioning} Source-book assumptions: {cost_summary}.

Block-length sensitivity ({block_grid} day mean blocks) is in `{sensitivity_csv}`; per-metric quantiles in `{quantiles_csv}`.
"""

MONTE_CARLO_UNAVAILABLE = """
## Monte Carlo Risk Envelope ({mode})

**Unavailable:** {reason}

- **Cost/funding conditioning:** {cost_conditioning} Source-book assumptions: {cost_summary}.
"""

CONFIG_SECTION = """
## Configuration

```yaml
{config_yaml}
```
"""
