"""DSR / PBO / MRP deflation gates (exit/overfitting playbook Section B).

Pure, dependency-light gate primitives (numpy/scipy only) so they can be unit-tested
in isolation and called from any grading flow — the walk-forward pipeline, a parameter
sweep, or a standalone audit. Each ``evaluate_*`` returns a :class:`GateVerdict`.

References (all source-verified in docs/design/2026-06-exit-overfitting-playbook.md):
  B1 DSR  -- Bailey & Lopez de Prado (2014), J. Portfolio Management, SSRN 2460551
  B2 PBO  -- Bailey/Borwein/LdP/Zhu, CSCV, J. Computational Finance (2016), SSRN 2326253
  B5 MRP  -- Alexander & Fabozzi (2026), arXiv:2604.08356
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Collection, Hashable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Final, TypedDict

import numpy as np
from scipy.stats import kurtosis, norm, skew

EULER_GAMMA = 0.5772156649015329

# Playbook thresholds (Section B "Apply to R0-R4" + Section C).
DSR_THRESHOLD = 0.95  # survive: P(true SR > deflated benchmark) >= 0.95
PBO_THRESHOLD = 0.50  # survive: probability of backtest overfitting <= 0.50 (ideally <=0.2)
MRP_THRESHOLD = 0.0  # survive: worst regime-year risk-adjusted return > 0

RHO_CLUSTER: Final = 0.95
P_MIN: Final = 0.02
# Calmar drawdown-denominator floor so a near-zero-drawdown cell yields a large FINITE Calmar, not 0.0 or non-finite.
_DD_FLOOR: Final = 1e-6


class TrialRecord(TypedDict):
    """T5 #350 ledger record consumed by T4; T5 owns the ledger writer."""

    trial_id: str
    config_hash: str
    return_series: Sequence[float] | np.ndarray


class _CellParticipationScore(TypedDict):
    cell: tuple[Hashable, int]
    score: float | None
    mean_abs_exposure: float
    participating: bool
    exempt: bool
    participation_failed: bool


@dataclass
class GateVerdict:
    """Uniform gate result. ``passed``/``reason`` mirror deployment.recent_regime_gate."""

    name: str
    passed: bool
    reason: str
    metrics: dict = field(default_factory=dict)


def effective_trial_count(
    trial_returns: Iterable[Sequence[float] | np.ndarray] | np.ndarray,
    *,
    rho_cluster: float = RHO_CLUSTER,
) -> int:
    """Count single-linkage clusters of aligned allocator trial returns."""
    series = list(trial_returns)
    if not series:
        return 0
    if np.asarray(series[0]).ndim == 0:
        series = [series]
    matrix = np.asarray(series, dtype=float)
    raw_count = matrix.shape[0]
    if raw_count < 2:
        return raw_count

    with np.errstate(divide="ignore", invalid="ignore"):
        correlations = np.corrcoef(matrix)
    linked = np.isfinite(correlations) & (correlations >= rho_cluster)
    seen = np.zeros(raw_count, dtype=bool)
    cluster_count = 0
    for root in range(raw_count):
        if seen[root]:
            continue
        cluster_count += 1
        seen[root] = True
        pending = [root]
        while pending:
            current = pending.pop()
            neighbors = np.flatnonzero(linked[current] & ~seen)
            seen[neighbors] = True
            pending.extend(neighbors.tolist())
    return cluster_count


def trial_returns_from_ledger(records: Iterable[TrialRecord]) -> list[np.ndarray]:
    """Extract trial returns from the mechanical ledger written by T5 #350."""
    return [np.asarray(record["return_series"], dtype=float) for record in records]


def effective_n_obs(
    returns: Sequence[float] | np.ndarray,
    *,
    min_obs: float = 3.0,
) -> float:
    """Return the AR(1)-adjusted observation count with the pinned conservative clip."""
    values = np.asarray(returns, dtype=float)
    finite = np.isfinite(values)
    finite_values = values[finite]
    n_obs = len(finite_values)
    if n_obs < 2 or np.ptp(finite_values) == 0:
        return max(float(n_obs), min_obs)
    valid_pairs = finite[:-1] & finite[1:]
    if np.count_nonzero(valid_pairs) < 2:
        lag_one = 0.0
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            lag_one = float(np.corrcoef(values[:-1][valid_pairs], values[1:][valid_pairs])[0, 1])
    if not np.isfinite(lag_one):
        lag_one = 0.0
    lag_one = float(np.clip(lag_one, 0.0, 0.99))
    adjusted = n_obs * (1.0 - lag_one) / (1.0 + lag_one)
    return max(float(adjusted), min_obs)


def regime_year_cells(
    confirmed_labels: Iterable[Hashable],
    years: Iterable[int],
) -> list[tuple[Hashable, int]]:
    """Pair each confirmed detector label with its aligned calendar year."""
    labels = list(confirmed_labels)
    calendar_years = list(years)
    if len(labels) != len(calendar_years):
        message = "confirmed_labels and years must have equal length"
        raise ValueError(message)
    return [(label, int(year)) for label, year in zip(labels, calendar_years, strict=True)]


# --------------------------------------------------------------------- B1 DSR


def psr(sr: float, sr_star: float, n_obs: int, g3: float, g4: float) -> float:
    """Probabilistic Sharpe Ratio: P(true SR > ``sr_star``).

    ``sr`` is per-observation (NOT annualized); ``g3`` = skew, ``g4`` = non-excess
    kurtosis (normal == 3). Bailey & Lopez de Prado (2012/2014). Returns nan when the
    variance-adjustment denominator is non-positive or the sample is too short.
    """
    if n_obs is None or n_obs < 3 or not np.isfinite(sr):
        return float("nan")
    denom_sq = 1.0 - g3 * sr + ((g4 - 1.0) / 4.0) * sr * sr
    if denom_sq <= 0:
        return float("nan")
    z = (sr - sr_star) * math.sqrt(n_obs - 1) / math.sqrt(denom_sq)
    return float(norm.cdf(z))


def deflated_sr_star(trial_sharpes, n_trials: int | None = None) -> float:
    """Expected-max per-observation Sharpe of N trials under the null (Bailey & LdP 2014).

    ``sr_star = sqrt(Var[SR]) * [ (1-gamma) Z^-1(1-1/N) + gamma Z^-1(1-1/(N e)) ]``,
    using the cross-trial dispersion of the observed per-trial Sharpes as ``Var[SR]``.
    ``n_trials`` overrides the count (e.g. to include trials not passed in explicitly).
    """
    sr = np.asarray([s for s in trial_sharpes if np.isfinite(s)], dtype=float)
    N = n_trials if n_trials is not None else len(sr)
    if len(sr) < 2 or N < 2:
        return 0.0
    var_sr = float(np.var(sr, ddof=1))
    z1 = norm.ppf(1.0 - 1.0 / N)
    z2 = norm.ppf(1.0 - 1.0 / (N * math.e))
    return math.sqrt(var_sr) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)


def evaluate_dsr(
    returns,
    *,
    n_trials: int,
    sr_star: float | None = None,
    trial_sharpes=None,
    effective_n_obs: float | None = None,
    threshold: float = DSR_THRESHOLD,
) -> GateVerdict:
    """DSR gate on a candidate's per-observation ``returns`` (e.g. per-trade pnl).

    The deflated benchmark ``sr_star`` may be passed directly, else it is computed from
    ``trial_sharpes`` (the Sharpes of every config tried) via :func:`deflated_sr_star`.
    Passes iff ``PSR(sr, sr_star) >= threshold``.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    # np.ptp==0 catches a constant series whose variance is float-dust (not exactly 0).
    if len(r) < 3 or np.ptp(r) == 0 or r.std(ddof=1) == 0:
        return GateVerdict("DSR", False, "insufficient/degenerate returns", {"n_obs": len(r)})
    sr = float(r.mean() / r.std(ddof=1))
    if sr_star is None:
        if trial_sharpes is None:
            raise ValueError("evaluate_dsr needs sr_star or trial_sharpes")
        # Fail-closed on degenerate cross-trial dispersion: deflated_sr_star estimates
        # Var[SR] from the realized spread of trial_sharpes. When n_trials > 1 but the
        # trials are near-identical (std ~ 0), that estimate collapses to sr_star ~ 0,
        # silently disabling deflation exactly when selection risk (many trials tried)
        # is highest. Refuse to compute a near-zero sr_star in that case and demand
        # manual review instead of a false PASS.
        trial_arr = np.asarray([s for s in trial_sharpes if np.isfinite(s)], dtype=float)
        if n_trials is not None and n_trials > 1 and len(trial_arr) > 1:
            trial_std = float(np.std(trial_arr, ddof=1))
            trial_mean_abs = abs(float(np.mean(trial_arr)))
            if trial_std < max(1e-6, 0.01 * trial_mean_abs):
                return GateVerdict(
                    "DSR",
                    False,
                    "clustered_trials: cross-trial Sharpe dispersion ~0 — DSR deflation "
                    "degenerate, manual review required",
                    {
                        "n_obs": len(r),
                        "n_trials": int(n_trials),
                        "trial_sharpe_std": trial_std,
                        "trial_sharpe_mean": float(np.mean(trial_arr)),
                        "clustered_trials": True,
                    },
                )
        sr_star = deflated_sr_star(trial_sharpes, n_trials=n_trials)
    g3 = float(skew(r))
    g4 = float(kurtosis(r, fisher=False))
    n_for_psr = len(r) if effective_n_obs is None else math.floor(effective_n_obs)
    dsr = psr(sr, sr_star, n_for_psr, g3, g4)
    passed = bool(np.isfinite(dsr) and dsr >= threshold)
    return GateVerdict(
        "DSR",
        passed,
        f"DSR={dsr:.3f} {'>=' if passed else '<'} {threshold} (SR/obs={sr:.3f}, SR*={sr_star:.3f}, N={n_trials}, n_eff={n_for_psr})",
        {
            "dsr": dsr,
            "sr_per_obs": sr,
            "sr_star": sr_star,
            "n_trials": int(n_trials),
            "n_obs": len(r),
            "n_eff": n_for_psr,
            "skew": g3,
            "kurtosis": g4,
        },
    )


def evaluate_switching_layer_dsr(
    returns: Sequence[float] | np.ndarray,
    *,
    trial_returns: Iterable[Sequence[float] | np.ndarray] | np.ndarray,
    threshold: float = DSR_THRESHOLD,
    rho_cluster: float = RHO_CLUSTER,
) -> GateVerdict:
    """Evaluate DSR using effective allocator-trial and observation counts."""
    trials = list(trial_returns)
    if trials and np.asarray(trials[0]).ndim == 0:
        trials = [trials]
    trial_arrays = [np.asarray(trial, dtype=float) for trial in trials]
    trial_sharpes: list[float] = []
    for trial in trial_arrays:
        finite_trial = trial[np.isfinite(trial)]
        standard_deviation = float(finite_trial.std(ddof=1)) if len(finite_trial) > 1 else 0.0
        trial_sharpes.append(
            float(finite_trial.mean() / standard_deviation) if standard_deviation > 0 else float("nan")
        )

    usable_n_trials = sum(
        bool(trial.size > 1 and np.all(np.isfinite(trial)) and np.ptp(trial) != 0 and np.isfinite(trial_sharpe))
        for trial, trial_sharpe in zip(trial_arrays, trial_sharpes, strict=True)
    )
    if usable_n_trials < 2:
        return GateVerdict(
            "DSR",
            False,
            "insufficient finite/non-degenerate trial series — switching-layer deflation undefined, fail-closed",
            {
                "raw_n_trials": len(trial_arrays),
                "usable_n_trials": usable_n_trials,
            },
        )

    n_eff_trials = effective_trial_count(trial_arrays, rho_cluster=rho_cluster)
    n_eff_obs = effective_n_obs(returns)
    verdict = evaluate_dsr(
        returns,
        n_trials=n_eff_trials,
        trial_sharpes=trial_sharpes,
        effective_n_obs=n_eff_obs,
        threshold=threshold,
    )
    metrics = {
        **verdict.metrics,
        "n_eff_trials": n_eff_trials,
        "raw_n_trials": len(trial_arrays),
        "n_eff_obs": n_eff_obs,
    }
    if verdict.metrics.get("clustered_trials") is True:
        return GateVerdict(
            verdict.name,
            False,
            "clustered_trials: deterministic FAIL after effective-N clustering",
            metrics,
        )
    return GateVerdict(verdict.name, verdict.passed, verdict.reason, metrics)


# --------------------------------------------------------------------- B2 PBO


def cscv_pbo(returns_matrix, n_blocks: int = 10, block_labels=None) -> dict:
    """Probability of Backtest Overfitting via CSCV.

    ``returns_matrix``: 2-D array-like, rows = aligned time periods, cols = configs.
    Splits rows into S blocks, forms all C(S, S/2) IS/OOS partitions, and for each
    measures the OOS rank of the IS-best config. PBO = fraction of partitions where the
    IS-best config lands at or below the OOS median (logit lambda <= 0).
    """
    R = np.asarray(returns_matrix, dtype=float)
    if R.ndim != 2:
        raise ValueError("returns_matrix must be 2-D (periods x configs)")
    R = np.nan_to_num(R, nan=0.0)
    T, ncols = R.shape
    if T < 4 or ncols < 2:
        return {"pbo": float("nan"), "n_splits": 0, "note": "insufficient data"}
    S = min(n_blocks, T)
    if S % 2 == 1:
        S -= 1
    if S < 2:
        return {"pbo": float("nan"), "n_splits": 0, "note": "too few blocks"}

    dropped_block = None
    if block_labels is None:
        blocks = np.array_split(np.arange(T), S)
    else:
        labels = list(block_labels)
        if len(labels) != T:
            raise ValueError("block_labels must align to returns_matrix rows")
        unique_labels = list(dict.fromkeys(labels))
        if len(unique_labels) < 2:
            return {"pbo": float("nan"), "n_splits": 0, "note": "too few labeled blocks"}
        if len(unique_labels) % 2:
            # CSCV needs an even block count; drop the last label but make it visible --
            # silent data-dropping is this repo's known failure class.
            dropped_block = unique_labels[-1]
            unique_labels = unique_labels[:-1]
        S = len(unique_labels)
        blocks = [
            np.flatnonzero(np.fromiter((candidate == label for candidate in labels), dtype=bool))
            for label in unique_labels
        ]

    def _sharpe(mat: np.ndarray) -> np.ndarray:
        m = mat.mean(axis=0)
        s = mat.std(axis=0, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(s > 0, m / s, np.nan)
        return out

    lambdas: list[float] = []
    below = 0
    for combo in itertools.combinations(range(S), S // 2):
        is_idx = np.concatenate([blocks[i] for i in combo])
        oos_idx = np.concatenate([blocks[i] for i in range(S) if i not in combo])
        sr_is = _sharpe(R[is_idx])
        sr_oos = _sharpe(R[oos_idx])
        if np.all(np.isnan(sr_is)) or np.all(np.isnan(sr_oos)):
            continue
        best = int(np.nanargmax(sr_is))
        # relative OOS rank of the IS-best config in (0,1]; 1 == best OOS
        finite = np.isfinite(sr_oos)
        if not finite.any():
            continue
        rank = (np.sum(sr_oos[finite] <= sr_oos[best]) / finite.sum()) if np.isfinite(sr_oos[best]) else np.nan
        if not np.isfinite(rank):
            continue
        w = min(max(float(rank), 1e-6), 1 - 1e-6)
        lambdas.append(math.log(w / (1 - w)))
        if rank <= 0.5:
            below += 1
    n = len(lambdas)
    result = {
        "pbo": (below / n) if n else float("nan"),
        "n_splits": n,
        "n_blocks": S,
        "median_logit": float(np.median(lambdas)) if lambdas else float("nan"),
    }
    if dropped_block is not None:
        result["dropped_block"] = dropped_block
    return result


def evaluate_pbo(
    returns_matrix,
    *,
    n_blocks: int = 10,
    block_labels=None,
    threshold: float = PBO_THRESHOLD,
) -> GateVerdict:
    """PBO gate over a periods x configs return matrix. Passes iff ``PBO <= threshold``."""
    res = cscv_pbo(returns_matrix, n_blocks=n_blocks, block_labels=block_labels)
    pbo = res.get("pbo", float("nan"))
    passed = bool(np.isfinite(pbo) and pbo <= threshold)
    reason = (
        f"PBO={pbo:.3f} {'<=' if passed else '>'} {threshold} "
        f"({res.get('n_splits', 0)} splits, {res.get('n_blocks', '-')} blocks)"
        if np.isfinite(pbo)
        else f"PBO undefined ({res.get('note', 'n/a')})"
    )
    if "dropped_block" in res:
        reason += f" [dropped odd label {res['dropped_block']!r} for even CSCV split]"
    return GateVerdict("PBO", passed, reason, res)


# --------------------------------------------------------------------- B5 MRP


def evaluate_mrp(per_regime_scores, *, threshold: float = MRP_THRESHOLD, label: str = "Sharpe") -> GateVerdict:
    """MRP gate: gate on the WORST regime's risk-adjusted return, not the average.

    ``per_regime_scores``: iterable of per-regime (e.g. per-year) risk-adjusted returns
    (Sharpe or Calmar). Passes iff ``min(scores) > threshold`` — a strategy must be
    positive in EVERY regime, catching the high-aggregate / negative-worst-regime trap.
    """
    scores = np.asarray([s for s in per_regime_scores if s is not None and np.isfinite(s)], dtype=float)
    if len(scores) == 0:
        return GateVerdict("MRP", False, "no regime scores", {"mrp": float("nan"), "n_regimes": 0})
    mrp = float(np.min(scores))
    passed = bool(mrp > threshold)
    return GateVerdict(
        "MRP",
        passed,
        f"worst-regime {label}={mrp:.3f} {'>' if passed else '<='} {threshold} (over {len(scores)} regimes)",
        {"mrp": mrp, "n_regimes": len(scores), "scores": scores.tolist()},
    )


def score_regime_year_participation(
    cells: Iterable[tuple[Hashable, int]],
    returns: Sequence[float] | np.ndarray,
    exposure: Sequence[float] | np.ndarray,
    *,
    p_min: float = P_MIN,
    exempt: Collection[Hashable] = (),
) -> list[_CellParticipationScore]:
    """Score Calmar and participation for each pre-registered regime-year cell."""
    cell_ids = list(cells)
    return_array = np.asarray(returns, dtype=float)
    exposure_array = np.asarray(exposure, dtype=float)
    if len(cell_ids) != len(return_array) or len(cell_ids) != len(exposure_array):
        message = "cells, returns, and exposure must have equal length"
        raise ValueError(message)

    results: list[_CellParticipationScore] = []
    for cell in dict.fromkeys(cell_ids):
        mask = np.fromiter((candidate == cell for candidate in cell_ids), dtype=bool)
        cell_returns = return_array[mask]
        cell_exposure = exposure_array[mask]
        mean_abs_exposure = float(np.mean(np.abs(cell_exposure)))
        finite = bool(np.all(np.isfinite(cell_returns)) and np.all(np.isfinite(cell_exposure)))
        participating = bool(finite and mean_abs_exposure >= p_min)
        score: float | None = None
        if participating:
            equity = np.concatenate(([1.0], np.cumprod(1.0 + cell_returns)))
            peak = np.maximum.accumulate(equity)
            max_drawdown = float(np.min(equity / peak - 1.0))
            total_return = equity[-1] - 1.0
            calmar = total_return / max(abs(max_drawdown), _DD_FLOOR)
            score = float(calmar)
            if not np.isfinite(score):
                participating = False
                score = None
        exempted = cell[0] in exempt
        results.append(
            {
                "cell": cell,
                "score": score,
                "mean_abs_exposure": mean_abs_exposure,
                "participating": participating,
                "exempt": exempted,
                "participation_failed": not participating and not exempted,
            }
        )
    return results


def evaluate_mrp_participation(
    cell_scores: Iterable[_CellParticipationScore],
    *,
    threshold: float = MRP_THRESHOLD,
    label: str = "Calmar",
) -> GateVerdict:
    """Gate the worst participating score and fail on explicit participation gaps."""
    records = list(cell_scores)
    failures = [
        record["cell"]
        for record in records
        if not record["exempt"]
        and (not record["participating"] or (record["score"] is not None and not np.isfinite(record["score"])))
    ]
    participating_scores = [
        record["score"]
        for record in records
        if record["participating"] and record["score"] is not None and np.isfinite(record["score"])
    ]
    verdict = evaluate_mrp(participating_scores, threshold=threshold, label=label)
    metrics = {
        **verdict.metrics,
        "cells": records,
        "participation_failures": failures,
    }
    if failures:
        return GateVerdict(
            "MRP",
            False,
            f"participation FAIL in {len(failures)} non-exempt regime-year cell(s)",
            metrics,
        )
    return GateVerdict(verdict.name, verdict.passed, verdict.reason, metrics)
