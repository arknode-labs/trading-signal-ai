from __future__ import annotations

from .report_data import ReportEquityPoint


def _index_positions(count: int, left: float, right: float) -> tuple[float, ...]:
    if count == 1:
        return ((left + right) / 2,)
    return tuple(left + index * (right - left) / (count - 1) for index in range(count))


def _time_positions(points: tuple[ReportEquityPoint, ...], left: float, right: float) -> tuple[float, ...]:
    timestamps = tuple(point.time.timestamp() for point in points)
    start, end = min(timestamps), max(timestamps)
    if start == end:
        return tuple((left + right) / 2 for _ in timestamps)
    return tuple(left + (timestamp - start) / (end - start) * (right - left) for timestamp in timestamps)


def render_equity_chart(points: tuple[ReportEquityPoint, ...]) -> str:
    if not points:
        return '<p class="chart-empty">No executed trades. Equity and drawdown are unavailable for this run.</p>'
    width = 100.0
    top, equity_bottom = 1.0, 25.0
    drawdown_top, drawdown_bottom = 30.0, 41.0
    values = tuple(float(point.equity) for point in points)
    low, high = min(values), max(values)
    value_span = high - low or 1.0
    xs = _time_positions(points, 0.0, width)
    ys = tuple(top + (high - value) / value_span * (equity_bottom - top) for value in values)
    peak = values[0]
    drawdowns: list[float] = []
    for value in values:
        peak = max(peak, value)
        drawdowns.append((value / peak - 1.0) * 100.0)
    minimum_drawdown = min(drawdowns)
    drawdown_span = abs(minimum_drawdown) or 1.0
    drawdown_ys = tuple(
        drawdown_top + abs(value) / drawdown_span * (drawdown_bottom - drawdown_top) for value in drawdowns
    )
    equity_path = " ".join(
        f"{'M' if index == 0 else 'L'} {x:.2f} {y:.2f}" for index, (x, y) in enumerate(zip(xs, ys, strict=True))
    )
    area_path = (
        f"M {xs[0]:.2f} {drawdown_top:.2f} "
        + " ".join(f"L {x:.2f} {y:.2f}" for x, y in zip(xs, drawdown_ys, strict=True))
        + f" L {xs[-1]:.2f} {drawdown_top:.2f} Z"
    )
    equity_fill = (
        f"M {xs[0]:.2f} {equity_bottom:.2f} "
        + " ".join(f"L {x:.2f} {y:.2f}" for x, y in zip(xs, ys, strict=True))
        + f" L {xs[-1]:.2f} {equity_bottom:.2f} Z"
    )
    grid_lines = "".join(
        f'<line class="chart-grid" x1="0" x2="{width:.0f}" y1="{y:.2f}" y2="{y:.2f}"/>'
        for y in (top, (top + equity_bottom) / 2, equity_bottom, drawdown_top, drawdown_bottom)
    )
    vertical_grid = "".join(
        f'<line class="chart-grid-v" x1="{x:.0f}" x2="{x:.0f}" y1="{top:.0f}" y2="{drawdown_bottom:.0f}"/>'
        for x in (25, 50, 75)
    )
    start_date = points[0].time.strftime("%Y-%m-%d")
    end_date = points[-1].time.strftime("%Y-%m-%d")
    drawdown_class = " negative" if minimum_drawdown < 0 else ""
    mid_value = (high + low) / 2.0
    callout_top = f"{ys[-1] / 42.0 * 100.0:.1f}%"
    return f"""<figure class="equity-figure">
  <div class="chart-summary chart-axis-label" aria-hidden="true"><span>High {high:.2f}</span><span>Low {low:.2f}</span><span class="{drawdown_class.strip()}">Max drawdown {minimum_drawdown:.1f}%</span><span>Final {values[-1]:.2f}</span></div>
  <div class="chart-wrap">
    <svg class="chart" viewBox="0 0 100 42" preserveAspectRatio="none" role="img" aria-labelledby="equity-title equity-desc">
      <title id="equity-title">Equity curve and drawdown</title>
      <desc id="equity-desc">Equity from {values[0]:.2f} to {values[-1]:.2f}; maximum drawdown {minimum_drawdown:.2f} percent. Horizontal position represents elapsed UTC time. Lower band shades drawdown depth.</desc>
      {grid_lines}{vertical_grid}
      <line class="band-divider" x1="0" x2="100" y1="{drawdown_top:.2f}" y2="{drawdown_top:.2f}"/>
      <path class="equity-fill" d="{equity_fill}"/>
      <path class="drawdown-area" d="{area_path}"/>
      <path class="equity-line" d="{equity_path}"/>
    </svg>
    <span class="chart-ylab" style="top:2.4%" aria-hidden="true">{high:.2f}</span>
    <span class="chart-ylab" style="top:30.9%" aria-hidden="true">{mid_value:.2f}</span>
    <span class="chart-ylab" style="top:59.5%" aria-hidden="true">{low:.2f}</span>
    <span class="band-tag" style="top:66%" aria-hidden="true">DRAWDOWN</span>
    <span class="chart-ylab right" style="top:71.4%" aria-hidden="true">0%</span>
    <span class="chart-ylab right" style="top:93%" aria-hidden="true">{minimum_drawdown:.1f}%</span>
    <span class="chart-callout num" style="top:{callout_top}" aria-hidden="true">{values[-1]:.2f}</span>
  </div>
  <div class="chart-dates chart-axis-label" aria-hidden="true"><span>{start_date}</span><span>{end_date}</span></div>
</figure>"""


def render_trial_strip(history: tuple[float, ...]) -> str:
    if not history:
        return '<p class="chart-empty">No prior distinct trials are recorded for this family.</p>'
    width, height, padding = 300.0, 72.0, 10.0
    low, high = min(min(history), 0.0), max(max(history), 0.1)
    span = high - low or 1.0
    xs = _index_positions(len(history), padding, width - padding)
    ys = tuple(padding + (high - value) / span * (height - 2 * padding) for value in history)
    zero_y = padding + (high - 0.0) / span * (height - 2 * padding)
    dots = "".join(
        f'<circle class="trial-dot{" trial-current" if index == len(history) - 1 else ""}" '
        f'cx="{x:.2f}" cy="{y:.2f}" r="{5 if index == len(history) - 1 else 3}"><title>Trial {index + 1}: Sharpe {history[index]:.2f}</title></circle>'
        for index, (x, y) in enumerate(zip(xs, ys, strict=True))
    )
    return f"""<svg class="trial-strip" width="300" height="72" viewBox="0 0 300 72" role="img" aria-labelledby="trial-title trial-desc">
  <title id="trial-title">Family trial Sharpes in submission order</title>
  <desc id="trial-desc">{len(history)} distinct trial observations; current Sharpe {history[-1]:.2f}.</desc>
  <line class="chart-grid" x1="{padding:.0f}" x2="{width - padding:.0f}" y1="{zero_y:.2f}" y2="{zero_y:.2f}"/>
  {dots}
</svg>"""


def render_dsr_strip(history: tuple[float, ...], trials_max: int) -> str:
    """DSR-by-N sparkline: the run's DSR recomputed at each trial count, with the 0.95 pass line
    and the kill line at N = trials_max. Inert (no <text>); labels live in the HTML caption."""
    if not history:
        return ""
    span = 276.0 / max(trials_max - 1, 1)

    def _y(value: float) -> float:
        return 8.0 + (1.0 - min(1.0, max(0.0, value))) * 54.0

    points = tuple((12.0 + index * span, _y(value)) for index, value in enumerate(history))
    line = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in points)
    current_x, current_y = points[-1]
    pass_y = _y(0.95)
    return f"""<svg class="trial-strip" width="300" height="70" viewBox="0 0 300 70" role="img" aria-labelledby="dsrn-title dsrn-desc">
  <title id="dsrn-title">Family DSR against trial count</title>
  <desc id="dsrn-desc">DSR by trial count N; pass line at 0.95, kill at N equals {trials_max}. Current DSR {history[-1]:.3f} at N={len(history)}.</desc>
  <line class="spark-pass" x1="12" x2="288" y1="{pass_y:.2f}" y2="{pass_y:.2f}"/>
  <line class="spark-kill" x1="288" x2="288" y1="4" y2="66"/>
  <path class="spark-line" d="{line}"/>
  <circle class="trial-current" cx="{current_x:.2f}" cy="{current_y:.2f}" r="4"><title>N={len(history)}: DSR {history[-1]:.3f}</title></circle>
</svg>"""
