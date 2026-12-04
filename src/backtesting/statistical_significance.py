"""
Statistical Significance Tests for Backtesting

Implements the Deflated Sharpe Ratio (DSR) from Bailey & Lopez de Prado (2014)
and minimum backtest length calculations for assessing whether backtested
results are statistically significant after accounting for multiple testing.

References:
- Bailey, D. & Lopez de Prado, M. (2014) "The Deflated Sharpe Ratio"
- Chan, E. (2009) "Quantitative Trading" Ch. 2
- Harvey, C. & Liu, Y. (2015) "Backtesting"
- Lo, A. (2002) "The Statistics of Sharpe Ratios"

Author: Claude Opus 4.6
Date: 2026-02-12
"""

import numpy as np
from scipy import stats

EULER_MASCHERONI = 0.5772156649015329


def _se_sharpe(
    observed_sharpe: float,
    sample_size: int,
    skewness: float,
    kurtosis: float,
) -> float:
    """Standard error of the Sharpe ratio estimator.

    Accounts for non-normality of returns via skewness and kurtosis.
    From Lo (2002) and Mertens (2002).

    Args:
        observed_sharpe: The observed Sharpe ratio (non-annualized, per-trade)
        sample_size: Number of return observations
        skewness: Sample skewness of returns
        kurtosis: Sample kurtosis of returns (regular, not excess; 3.0 = normal)

    Returns:
        Standard error of the Sharpe ratio estimator
    """
    sr = observed_sharpe
    T = max(sample_size, 2)
    # Formula: SE = sqrt([1 - skew*SR + (kurt-1)/4 * SR^2] / (T-1))
    # For normal returns (skew=0, kurt=3): reduces to sqrt([1 + 0.5*SR^2] / (T-1))
    inner = 1.0 - skewness * sr + ((kurtosis - 1.0) / 4.0) * sr**2
    return np.sqrt(max(inner, 1e-10) / (T - 1))


def _expected_max_sharpe_null(num_trials: int, sample_size: int) -> float:
    """Expected maximum Sharpe ratio under the null hypothesis (true SR = 0).

    Uses extreme value theory approximation for the maximum of N iid
    standard normal random variables, scaled by the SE of the Sharpe
    estimator under the null (where higher-moment terms vanish).

    E[max(Z_1,...,Z_N)] ~ (1-gamma)*Phi^{-1}(1-1/N) + gamma*Phi^{-1}(1-1/(Ne))

    Args:
        num_trials: Number of independent strategy variations tested
        sample_size: Number of return observations

    Returns:
        Expected maximum SR from pure noise given N trials
    """
    if num_trials <= 1:
        return 0.0

    T = max(sample_size, 2)
    # Under null (SR=0), SE simplifies to sqrt(1/(T-1))
    se_null = np.sqrt(1.0 / (T - 1))

    # Expected maximum of N iid standard normals (EVT approximation)
    gamma = EULER_MASCHERONI
    p1 = np.clip(1.0 - 1.0 / num_trials, 1e-10, 1.0 - 1e-10)
    p2 = np.clip(1.0 - 1.0 / (num_trials * np.e), 1e-10, 1.0 - 1e-10)

    e_max_z = (1.0 - gamma) * stats.norm.ppf(p1) + gamma * stats.norm.ppf(p2)

    return se_null * e_max_z


def compute_deflated_sharpe_ratio(
    observed_sharpe: float,
    num_trials: int,
    sample_size: int,
    skewness: float,
    kurtosis: float,
) -> dict:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio.

    Tests whether the observed Sharpe ratio is statistically significant
    after accounting for the number of strategy variations tried (multiple
    testing correction).

    DSR = Phi((SR_obs - E[max_null(SR)]) / SE(SR_obs))

    Args:
        observed_sharpe: Observed Sharpe ratio (non-annualized, per-trade)
        num_trials: Number of independent strategy variations tested
        sample_size: Number of return observations (trades)
        skewness: Sample skewness of returns
        kurtosis: Sample kurtosis of returns (regular; 3.0 = normal)

    Returns:
        Dict with keys:
            dsr: Probability that true Sharpe > 0 after multiple testing correction
            expected_max_sharpe: E[max(SR)] from num_trials under null
            se_sharpe: Standard error of the Sharpe estimator
            is_significant: Whether dsr > 0.95 (95% confidence)
    """
    if sample_size < 2:
        return {
            "dsr": 0.0,
            "expected_max_sharpe": 0.0,
            "se_sharpe": 0.0,
            "is_significant": False,
        }

    se = _se_sharpe(observed_sharpe, sample_size, skewness, kurtosis)
    e_max = _expected_max_sharpe_null(num_trials, sample_size)

    if se < 1e-10:
        dsr = 1.0 if observed_sharpe > e_max else 0.0
    else:
        z = (observed_sharpe - e_max) / se
        dsr = float(stats.norm.cdf(z))

    return {
        "dsr": dsr,
        "expected_max_sharpe": e_max,
        "se_sharpe": se,
        "is_significant": dsr > 0.95,
    }


def compute_minimum_backtest_length(
    observed_sharpe: float,
    target_sharpe: float = 0.0,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    alpha: float = 0.05,
) -> int:
    """Minimum number of return observations for statistical significance.

    Computes the minimum track record length (minTRL) needed for the
    observed Sharpe ratio to be statistically distinguishable from
    the target Sharpe ratio at the given significance level.

    Formula (Bailey et al.):
        minTRL = 1 + [1 - skew*SR + (kurt-1)/4*SR^2] * (z_alpha / (SR - SR_0))^2

    Args:
        observed_sharpe: Observed Sharpe ratio (non-annualized, per-trade)
        target_sharpe: Null hypothesis Sharpe ratio (default 0.0)
        skewness: Sample skewness of returns (default 0.0)
        kurtosis: Sample kurtosis of returns (regular; default 3.0 = normal)
        alpha: Significance level (default 0.05 for 95% one-sided)

    Returns:
        Minimum number of observations needed (always >= 2)
    """
    sr_diff = observed_sharpe - target_sharpe
    if abs(sr_diff) < 1e-10:
        return 2**31 - 1  # Effectively infinite

    z_alpha = stats.norm.ppf(1.0 - alpha)

    sr = observed_sharpe
    inner = 1.0 - skewness * sr + ((kurtosis - 1.0) / 4.0) * sr**2
    inner = max(inner, 1e-10)

    min_trl = 1.0 + inner * (z_alpha / sr_diff) ** 2

    return max(int(np.ceil(min_trl)), 2)


def compute_returns_higher_moments(returns: np.ndarray) -> dict:
    """Compute skewness and kurtosis of trade returns.

    Args:
        returns: Array of per-trade return values

    Returns:
        Dict with keys:
            skewness: Sample skewness (0.0 for symmetric/normal)
            kurtosis: Sample kurtosis (regular, not excess; 3.0 for normal)
            mean: Sample mean
            std: Sample standard deviation
    """
    returns = np.asarray(returns, dtype=float)

    mean = float(np.mean(returns)) if len(returns) else 0.0
    std = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0
    if len(returns) < 3 or std <= np.finfo(float).eps * abs(mean):
        return {"skewness": 0.0, "kurtosis": 3.0, "mean": mean, "std": std}

    return {
        "skewness": float(stats.skew(returns, bias=False)),
        "kurtosis": float(stats.kurtosis(returns, bias=False, fisher=False)),
        "mean": mean,
        "std": std,
    }


def format_significance_report(
    observed_sharpe: float,
    num_trials: int,
    sample_size: int,
    returns: np.ndarray,
    annualized_sharpe: float | None = None,
) -> str:
    """Generate human-readable statistical significance report.

    Args:
        observed_sharpe: Per-trade Sharpe ratio (mean/std of returns)
        num_trials: Number of strategy variations tried
        sample_size: Number of trades
        returns: Array of per-trade returns
        annualized_sharpe: Optional annualized Sharpe for display

    Returns:
        Formatted multi-line PASS/FAIL significance report
    """
    moments = compute_returns_higher_moments(returns)
    dsr_result = compute_deflated_sharpe_ratio(
        observed_sharpe,
        num_trials,
        sample_size,
        moments["skewness"],
        moments["kurtosis"],
    )
    min_trades = compute_minimum_backtest_length(
        observed_sharpe,
        target_sharpe=0.0,
        skewness=moments["skewness"],
        kurtosis=moments["kurtosis"],
    )

    display_sharpe = annualized_sharpe if annualized_sharpe is not None else observed_sharpe

    lines = [
        "=" * 80,
        "STATISTICAL SIGNIFICANCE (Deflated Sharpe Ratio)",
        "=" * 80,
        f"Annualized Sharpe:    {display_sharpe:.2f}",
        f"Per-Trade Sharpe:     {observed_sharpe:.4f}",
        f"Number of Trials:     {num_trials}",
        f"Sample Size:          {sample_size:,} trades",
        f"Returns Skewness:     {moments['skewness']:.2f}",
        f"Returns Kurtosis:     {moments['kurtosis']:.2f}",
        "",
        f"Expected Max SR:      {dsr_result['expected_max_sharpe']:.4f}  (from {num_trials} trials under null)",
        f"SE(Sharpe):           {dsr_result['se_sharpe']:.4f}",
        f"Deflated Sharpe:      {dsr_result['dsr']:.4f}  (need > 0.95 for significance)",
        f"Min Trades Needed:    {min_trades:,}  (for this per-trade Sharpe to be significant)",
        "",
    ]

    if dsr_result["is_significant"]:
        lines.append("VERDICT: PASS - Results are statistically significant")
    else:
        lines.append("VERDICT: FAIL - Results not statistically significant")

    lines.append("=" * 80)

    return "\n".join(lines)
