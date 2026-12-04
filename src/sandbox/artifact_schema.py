from __future__ import annotations

from datetime import datetime, timedelta
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator
from pydantic_core import PydanticCustomError

from .artifact_contract import ROUND_TRIP_FEES_PCT
from .strategy_policy import ConfigValue

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
RunId = Annotated[str, Field(pattern=r"^[0-9A-HJKMNP-TV-Z]{26}$")]


class ArtifactModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ServiceFailureReceipt(ArtifactModel):
    schema_version: Literal[1]
    family: str = Field(min_length=1)
    attempt: int = Field(ge=1)
    timestamp: datetime
    endpoint: str = Field(min_length=1)
    error: str = Field(min_length=1)

    @model_validator(mode="after")
    def require_utc_timestamp(self) -> Self:
        if self.timestamp.utcoffset() != timedelta(0):
            raise PydanticCustomError("utc_required", "service failure timestamp must be UTC")
        return self


class ManifestWindow(ArtifactModel):
    start: str
    end: str


class ManifestPins(ArtifactModel):
    fees_pct: FiniteFloat
    slippage_model: Literal["none"]
    include_funding_costs: Literal[False]
    entry_price_mode: Literal["next_open"]
    end_date_seal: str
    metric_engine: Literal["legacy"]


class PortfolioPins(ArtifactModel):
    max_positions: int = Field(gt=0)
    position_size_pct: Annotated[FiniteFloat, Field(ge=0.05, le=0.05)]
    initial_capital: Annotated[FiniteFloat, Field(ge=10000.0, le=10000.0)]
    leverage: Annotated[FiniteFloat, Field(ge=1.0)]
    priority_col: Literal["entry_confidence"]
    booking: Literal["event"]


class BehaviorEvidence(StrEnum):
    """How strongly a run's mechanism identity was established.

    ``PROBE_SIGNALS`` means the rule was replayed over the fixed probe frame and produced
    signals that vary, so the identity keys on observed behavior. ``SOURCE_CONTENT`` means
    the probe was unusable and the identity fell back to strategy bytes plus params - the
    pre-policy grade, which can only over-count trials, never merge unrelated mechanisms.
    """

    PROBE_SIGNALS = "probe_signals"
    SOURCE_CONTENT = "source_content"


class SymbolSignalDigest(ArtifactModel):
    """One symbol's signal frame as it was generated during the sealed run."""

    symbol: str = Field(min_length=1)
    signals_sha256: Sha256


class MechanismIdentity(ArtifactModel):
    """A run's behavior identity under one identity policy.

    Carries no ``bars_version`` and no ``simcore_sha`` by construction: infra version is
    provenance (what produced a result), never a component of what a result *is*. See
    `src.sandbox.mechanism_identity` for the composition rules and
    `docs/design/2026-07-25-sandbox-mechanism-identity.md` for the policy itself.
    """

    policy_version: str = Field(min_length=1)
    evidence: BehaviorEvidence
    # The rule half: a probe-signal digest, or a source+params digest at the weaker grade.
    rule_sha256: Sha256
    # The simulation half: resolved config fields that change how trades are booked.
    execution_sha256: Sha256
    # Symbol-independent. One variant-cap slot per distinct value.
    mechanism_sha256: Sha256
    # ``mechanism_sha256`` bound to this run's symbol set. One DSR trial per distinct value.
    trial_sha256: Sha256
    # Why the probe could not be used, when ``evidence`` is SOURCE_CONTENT.
    probe_detail: str | None = None
    # Corroborating evidence only, never keyed: comparable across runs that share a
    # bars_version, window, and symbol. Lets an audit confirm a merge the key made, or
    # catch two zero-trade runs the sealed output files cannot tell apart.
    executed_signals: tuple[SymbolSignalDigest, ...] = ()


class RunManifest(ArtifactModel):
    schema_version: Literal[1]
    run_id: RunId
    created_utc: datetime
    # A content address over the exact inputs (source, resolved config, bars, engine), not
    # an identity key. Trial and variant accounting key on ``identity`` instead.
    submission_hash: Sha256
    hash_algorithm: Literal["sha256-framed-v1"]
    strategy_name: str = Field(min_length=1)
    strategy_sha256: Sha256
    resolved_config_sha256: Sha256
    family: str = Field(min_length=1)
    symbols: tuple[str, ...] = Field(min_length=1)
    timeframe: str = Field(min_length=1)
    window: ManifestWindow
    sim_strategy: str = Field(min_length=1)
    params: dict[str, ConfigValue]
    pinned: ManifestPins
    portfolio_pinned: PortfolioPins
    # Provenance: what produced this result. Never an identity component (#483).
    bars_version: str = Field(min_length=1)
    simcore_sha: str = Field(min_length=1)
    on_ledger: bool
    graduable: bool
    # Additive, back-compatible (#483). Absent on runs sealed before the identity policy,
    # so it defaults to None and those runs keep falling back to ``submission_hash`` for
    # as-recorded trial and variant accounting. Historical identity maps belong in explicit
    # correction projections, not in these immutable manifests.
    identity: MechanismIdentity | None = None

    @model_validator(mode="after")
    def require_utc_and_consistent_graduation(self) -> Self:
        if self.created_utc.utcoffset() != timedelta(0):
            raise PydanticCustomError("utc_required", "created_utc must be UTC")
        if self.graduable != self.on_ledger:
            raise PydanticCustomError("graduation_mismatch", "only on-ledger runs are graduable")
        return self


class SymbolMetrics(ArtifactModel):
    n_trades: int = Field(ge=0)
    win_rate: FiniteFloat
    sum_pnl_pct: FiniteFloat


class LegacyMetrics(ArtifactModel):
    sharpe: FiniteFloat
    calmar: FiniteFloat
    total_return_pct: FiniteFloat
    annualized_return_pct: FiniteFloat
    max_drawdown_pct: FiniteFloat
    win_rate: FiniteFloat
    n_trades: int = Field(ge=0)
    avg_trade_pnl_pct: FiniteFloat
    avg_hold_bars: FiniteFloat
    per_symbol: dict[str, SymbolMetrics]


class CanonicalMetrics(ArtifactModel):
    sharpe: FiniteFloat | None
    sortino: FiniteFloat | None
    calmar: FiniteFloat | None
    total_return_pct: FiniteFloat | None
    annualized_return_pct: FiniteFloat | None
    max_drawdown_pct: FiniteFloat | None
    win_rate: FiniteFloat
    n_trades: int = Field(ge=0)
    observations: int = Field(ge=0)


class MtmMetrics(ArtifactModel):
    """Path-risk metrics from the NAV-weighted daily mark-to-market book."""

    sharpe: FiniteFloat | None
    calmar: FiniteFloat | None
    max_drawdown_pct: FiniteFloat | None


class MonteCarloStatus(StrEnum):
    OK = "ok"
    UNAVAILABLE = "unavailable"


class MonteCarloQuantile(ArtifactModel):
    """One pinned quantile of one simulated path statistic.

    Drawdown, return, and time-under-water values are percentages. Sharpe is an
    annualized ratio and is deliberately carried without percent conversion.
    """

    statistic: Literal["max_drawdown_pct", "terminal_return_pct", "time_under_water_pct", "sharpe"]
    level: Annotated[FiniteFloat, Field(gt=0.0, lt=1.0)]
    value: FiniteFloat


class MonteCarloCostAssumptions(ArtifactModel):
    """Pinned sandbox source-book costs inherited by every simulated path."""

    fees_pct_per_side: FiniteFloat = ROUND_TRIP_FEES_PCT / 2
    slippage_model: Literal["none"] = "none"
    include_funding_costs: Literal[False] = False


class MonteCarloObserved(ArtifactModel):
    """The sealed run's own path statistics, reported beside the simulated envelope."""

    max_drawdown_pct: FiniteFloat
    terminal_return_pct: FiniteFloat
    time_under_water_pct: FiniteFloat
    # Added by sandbox-mc/v2. None only while reading a sealed v1 envelope.
    sharpe: FiniteFloat | None = None


class MonteCarloBlockSensitivity(ArtifactModel):
    """Key drawdown statistics at one block length of the pinned grid.

    Every block length in the grid is reported, so the block-length dependence of the
    tail stays visible instead of being hidden behind one favorable choice.
    """

    block_length: int = Field(ge=1)
    median_max_drawdown_pct: FiniteFloat
    mddar_95_pct: FiniteFloat


class MonteCarloEnvelope(ArtifactModel):
    """The advisory Monte Carlo path-risk envelope for one sealed sandbox window (#448).

    A **within-window path-risk distribution, not an out-of-sample forecast**: the
    sandbox has no walk-forward folds and no train/test holdout, so there is no fold or
    holdout gate here and none of the fold framing that is correct for ArkBacktest (#447).
    Advisory only - ``selective`` is pinned False, the envelope never enters the DSR
    stamp, graduation eligibility, or any ranking, and it is never projected into
    ``BatchCellMetrics``.

    Every setting is service-pinned; a submission cannot choose the sampler, seed, block
    length, replicate count, or horizon. ``status`` is ``unavailable`` (with a ``reason``
    and no numbers) whenever the mark-to-market series is absent, short, non-dense, or
    degenerate - a thin input never renders a plausible-looking envelope.
    """

    status: MonteCarloStatus
    reason: str = Field(min_length=1)
    # The sole input. The realized-on-exit series is never substituted for it.
    input: Literal["mtm_daily_returns.csv:mtm_daily_return"]
    framing: Literal["single_sealed_window_screen"]
    selective: Literal[False]
    sharpe_framing: Literal[
        "MC Sharpe interval is a cross-check of PSR/DSR; disagreement is a flag, not a competing Sharpe."
    ] = "MC Sharpe interval is a cross-check of PSR/DSR; disagreement is a flag, not a competing Sharpe."
    cost_conditioning: Literal["conditional on source-book cost/funding assumptions (pre-funding)"] = (
        "conditional on source-book cost/funding assumptions (pre-funding)"
    )
    cost_assumptions: MonteCarloCostAssumptions = MonteCarloCostAssumptions()
    algorithm_version: Literal["sandbox-mc/v1", "sandbox-mc/v2"]
    core_algorithm_version: Literal["mc-core/v1"]
    sampler: Literal["stationary"]
    primary_block_length: Literal[7]
    pinned_grid: tuple[Literal[3], Literal[7], Literal[14], Literal[30]]
    n_replicates: Literal[2000]
    quantile_levels: tuple[Literal[0.05], Literal[0.5], Literal[0.95]]
    mddar_levels: tuple[Literal[0.9], Literal[0.95], Literal[0.99]]
    n_dense_days: int = Field(ge=0)
    min_dense_days: Literal[60]
    # The resampled path length; equal to the sealed window's dense-day count by
    # construction, so it is an input property rather than a tunable horizon.
    primary_horizon_days: int | None = None
    input_digest: Sha256 | None = None
    # 128-bit hash-derived master seed as hex, so no JSON reader loses precision.
    seed: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")] | None = None
    result_digest: Sha256 | None = None
    observed: MonteCarloObserved | None = None
    quantiles: tuple[MonteCarloQuantile, ...] = ()
    block_sensitivity: tuple[MonteCarloBlockSensitivity, ...] = ()

    @model_validator(mode="after")
    def require_numbers_only_when_available(self) -> Self:
        result_scalars = (
            self.primary_horizon_days,
            self.input_digest,
            self.seed,
            self.result_digest,
            self.observed,
        )
        if self.status is MonteCarloStatus.UNAVAILABLE:
            if any(value is not None for value in result_scalars) or self.quantiles or self.block_sensitivity:
                raise PydanticCustomError(
                    "mc_status_mismatch",
                    "an available Monte Carlo envelope must carry its full result and an unavailable one none of it",
                )
            return self
        if any(value is None for value in result_scalars):
            raise PydanticCustomError(
                "mc_status_mismatch",
                "an available Monte Carlo envelope must carry its full result and an unavailable one none of it",
            )
        if self.primary_horizon_days != self.n_dense_days:
            raise PydanticCustomError(
                "mc_horizon_mismatch",
                "the Monte Carlo horizon must equal the sealed dense-day count",
            )
        statistics = ["max_drawdown_pct", "terminal_return_pct", "time_under_water_pct"]
        if self.algorithm_version == "sandbox-mc/v2":
            if self.observed is None or self.observed.sharpe is None:
                raise PydanticCustomError(
                    "mc_sharpe_cross_check_missing",
                    "a sandbox-mc/v2 envelope must carry the Sharpe cross-check",
                )
            statistics.append("sharpe")
        expected_quantiles = {(statistic, level) for statistic in statistics for level in self.quantile_levels}
        expected_quantiles.update(("max_drawdown_pct", level) for level in self.mddar_levels)
        actual_quantiles = {(entry.statistic, entry.level) for entry in self.quantiles}
        if len(self.quantiles) != len(expected_quantiles) or actual_quantiles != expected_quantiles:
            raise PydanticCustomError(
                "mc_quantile_shape",
                "an available Monte Carlo envelope must carry every pinned statistic and quantile level exactly once",
            )
        if tuple(entry.block_length for entry in self.block_sensitivity) != self.pinned_grid:
            raise PydanticCustomError(
                "mc_block_sensitivity_shape",
                "an available Monte Carlo envelope must carry every pinned block length exactly once",
            )
        return self


class RegimeCell(ArtifactModel):
    # Canonical Sharpe of the bucket's executed trades; None when the bucket has under
    # two executed trades (a lone trade books a finite but meaningless Sharpe) or the
    # booked observations are degenerate.
    sharpe: FiniteFloat | None
    n: int = Field(ge=0)


class TickerRegimeMatrix(ArtifactModel):
    ticker: str = Field(min_length=1)
    # Index = trend*2 + vol (trend 0=Bull/1=Bear/2=Chop, vol 0=Lo/1=Hi).
    cells: tuple[RegimeCell, ...] = Field(min_length=6, max_length=6)
    # Executed trades whose entry falls in the classifier warmup (no defined regime).
    n_unclassified: int = Field(ge=0)


class RegimeMatrix(ArtifactModel):
    classifier: Literal["six_state_v1"]
    warmup_bars: int = Field(ge=0)
    tickers: tuple[TickerRegimeMatrix, ...]
    # Additive (#405): per-regime cells pooled across every ticker (entry ticker="ALL").
    # Absent on runs sealed before the field; the report then renders per-ticker rows only.
    pooled: TickerRegimeMatrix | None = None


class DeflationStamp(StrEnum):
    GREEN = "GREEN"
    YELLOW = "YELLOW"
    RED = "RED"
    OFF_LEDGER = "OFF_LEDGER"


class MeasurementVersion(ArtifactModel):
    """The bar mirror and simulator that measured one family universe."""

    bars_version: str = Field(min_length=1)
    simcore_sha: str = Field(min_length=1)


class TrialMeasurementProvenance(ArtifactModel):
    """Self-contained provenance for the membership and scoring behind ``family_n``."""

    policy_version: Literal["sandbox-trial-measurement/v1"]
    pinned_measurement_version: MeasurementVersion
    # Completed on-ledger runs considered before behavior-identity collapse.
    behaviors_tested: int = Field(ge=0)
    # Distinct behavior members whose completed measurement had no scoreable series.
    imputed_zeros: int = Field(ge=0)
    # Completed runs removed because their behavior identity was already represented.
    duplicates_collapsed: int = Field(ge=0)
    # Distinct behavior members with no measurement at the pinned version. These are
    # never folded into ``imputed_zeros``: no position is a result; no measurement is not.
    unmeasurable_at_version: int = Field(ge=0)


class DeflationMetrics(ArtifactModel):
    family: str = Field(min_length=1)
    family_n: int = Field(ge=0)
    global_n: int = Field(ge=0)
    family_dsr: FiniteFloat | None
    dsr_threshold: Annotated[FiniteFloat, Field(ge=0.95, le=0.95)]
    dsr_input: Literal["daily_returns.csv:daily_return"]
    dsr_n_observations: int = Field(ge=0)
    family_sharpe_history: tuple[FiniteFloat, ...]
    # Additive, back-compatible: the run's DSR recomputed at each trial count N=1..family_n
    # (last point equals family_dsr). Absent on schema-1 runs sealed before this field, so it
    # defaults to empty and the report simply omits the DSR-vs-N sparkline for those runs.
    family_dsr_history: tuple[FiniteFloat, ...] = ()
    stamp: DeflationStamp
    any_pass: bool
    warnings: tuple[str, ...]


class SignalWeighting(ArtifactModel):
    """Whether the run's emitted trades carried per-signal size weights (#507).

    ``size_weight`` is a strategy-emitted conviction weight that the evaluator carries onto
    every trade row and ``simulate_portfolio`` consumes when sizing positions. It is not part
    of the sealed ``trades.csv`` grammar, so before this block a run that applied per-signal
    weighting sealed nothing a later measurement could key off: eligibility could only be
    guessed at, e.g. by scanning submission source text for the identifier - a scan that
    false-positives on a comment and false-negatives on a constructed name.

    This block is computed inside publication from the same trade frame the artifacts are
    projected from, so it describes exactly the rows that were sealed. ``applied`` is the
    eligibility answer; ``weighted_trades`` says how much of the emitted book deviated from
    unit weight, which separates a single weighted row from a wholly weighted book without
    carrying the per-row values.

    A weight is "unit" only if it is finitely and exactly comparable to 1.0; a non-finite
    weight counts as weighted, so an undefined weight is never reported as an unweighted one.
    """

    applied: bool
    weighted_trades: int = Field(ge=0)
    emitted_trades: int = Field(ge=0)

    @model_validator(mode="after")
    def require_consistent_counts(self) -> Self:
        if self.weighted_trades > self.emitted_trades:
            raise PydanticCustomError(
                "signal_weighting_counts",
                "weighted trades may not exceed emitted trades",
            )
        if self.applied != (self.weighted_trades > 0):
            raise PydanticCustomError(
                "signal_weighting_counts",
                "applied weighting must agree with the weighted-trade count",
            )
        return self


class RunMetrics(ArtifactModel):
    # 1 = pre-#390 runs (fixed-capital daily returns, 10-column trades.csv); 2 = NAV-base
    # daily returns + portfolio_executed in trades.csv; 3 = additive NAV-weighted MTM;
    # 4 = additive trial-membership and measurement provenance; 5 = additive advisory
    # Monte Carlo screen of the MTM input, including an explicit unavailable state when
    # that input is absent; 6 = additive per-signal weighting provenance (#507). Old
    # sealed runs keep validating.
    schema_version: Literal[1, 2, 3, 4, 5, 6]
    headline_engine: Literal["legacy"]
    legacy: LegacyMetrics
    canonical: CanonicalMetrics
    deflation: DeflationMetrics
    # Additive (#415). Schema 4 seals the scoring policy, family measurement pin, and
    # membership decomposition. Earlier schemas default to None unchanged.
    trial_measurement: TrialMeasurementProvenance | None = None
    # Additive, back-compatible (#393): populated only for report.regime_analysis runs.
    # Absent on runs sealed before this field, so it defaults to None and the report
    # keeps the empty-state regime card. Never projected into BatchCellMetrics (#379).
    regime_matrix: RegimeMatrix | None = None
    # Additive Phase-1 MTM surface (#434). Absent on V1/V2 sealed runs, which
    # continue to render byte-identically. Never projected into BatchCellMetrics.
    mtm: MtmMetrics | None = None
    # Additive advisory path-risk envelope (#448) over the MTM series. Absent on
    # V1/V2/V3/V4 sealed runs, whose reports continue to omit this card. Advisory only:
    # it never feeds the DSR stamp or graduation eligibility, and it is never
    # projected into BatchCellMetrics.
    monte_carlo: MonteCarloEnvelope | None = None
    # Additive per-signal weighting provenance (#507). Absent on schema 1-5 sealed runs,
    # which continue to render and hash byte-identically; ``None`` there means *unknown*,
    # not unweighted, and a measurement that must exclude weighted runs has to treat it as
    # ineligible rather than assume unit weights.
    signal_weighting: SignalWeighting | None = None

    @model_validator(mode="after")
    def require_schema_features_and_consistent_trial_accounting(self) -> Self:
        if self.schema_version == 3 and self.mtm is None:
            raise PydanticCustomError("mtm_schema_mismatch", "schema_version 3 requires MTM metrics")
        if self.schema_version in (1, 2) and self.mtm is not None:
            raise PydanticCustomError("mtm_schema_mismatch", "schema versions 1 and 2 must not carry MTM metrics")
        if (self.schema_version in (4, 5, 6)) != (self.trial_measurement is not None):
            raise PydanticCustomError(
                "trial_measurement_schema_mismatch",
                "schema versions 4 and later require trial measurement provenance and earlier ones must not carry it",
            )
        if (self.schema_version in (5, 6)) != (self.monte_carlo is not None):
            raise PydanticCustomError(
                "schema_version_mismatch",
                "schema versions 5 and later require the Monte Carlo envelope and earlier ones must not carry it",
            )
        if (self.schema_version == 6) != (self.signal_weighting is not None):
            raise PydanticCustomError(
                "schema_version_mismatch",
                "schema_version 6 requires signal weighting provenance and earlier versions must not carry it",
            )
        if self.monte_carlo is not None and self.monte_carlo.status is MonteCarloStatus.OK and self.mtm is None:
            raise PydanticCustomError(
                "schema_version_mismatch",
                "available Monte Carlo results require MTM metrics",
            )
        accounting = self.trial_measurement
        if accounting is not None:
            if accounting.behaviors_tested - accounting.duplicates_collapsed != self.deflation.family_n:
                raise PydanticCustomError(
                    "family_n_decomposition",
                    "behaviors tested minus duplicates collapsed must equal family_n",
                )
            missing = accounting.unmeasurable_at_version
            if accounting.imputed_zeros + missing > self.deflation.family_n:
                raise PydanticCustomError(
                    "family_n_decomposition",
                    "imputed zeros and unmeasurable behaviors cannot exceed family_n",
                )
            if len(self.deflation.family_sharpe_history) != self.deflation.family_n - missing:
                raise PydanticCustomError(
                    "family_sharpe_history_mismatch",
                    "family Sharpe history must contain every behavior measured at the pinned version",
                )
            if missing and (self.deflation.family_dsr is not None or self.deflation.family_dsr_history):
                raise PydanticCustomError(
                    "unmeasurable_family_dsr",
                    "family DSR must be unavailable while a behavior is unmeasurable at the pinned version",
                )
        return self


class LedgerHeadline(ArtifactModel):
    total_return_pct: FiniteFloat
    annualized_return_pct: FiniteFloat
    sharpe: FiniteFloat
    calmar: FiniteFloat
    win_rate: FiniteFloat
    max_drawdown_pct: FiniteFloat


class LedgerDailyReturns(ArtifactModel):
    n_observations: int = Field(ge=0)
    sharpe: FiniteFloat | None
    skew: FiniteFloat | None
    kurtosis: FiniteFloat | None
    sha256: Sha256


class LedgerRecord(ArtifactModel):
    schema_version: Literal[1]
    record_type: Literal["run"]
    sequence: int = Field(ge=1)
    previous_record_sha256: Sha256 | None
    run_id: RunId
    submission_hash: Sha256
    family: str = Field(min_length=1)
    created_utc: datetime
    headline_engine: Literal["legacy"]
    headline: LedgerHeadline
    n_trades: int = Field(ge=0)
    stamp: DeflationStamp
    daily_returns: LedgerDailyReturns
    artifact_tree_sha256: Sha256
    record_sha256: Sha256

    @model_validator(mode="after")
    def require_utc_timestamp(self) -> Self:
        if self.created_utc.utcoffset() != timedelta(0):
            raise PydanticCustomError("utc_required", "created_utc must be UTC")
        return self


class ArtifactDigest(ArtifactModel):
    size: int = Field(ge=0)
    sha256: Sha256


class LedgerIntent(ArtifactModel):
    schema_version: Literal[1]
    run_id: RunId
    stage_name: Annotated[str, Field(pattern=r"^\.staging-[0-9A-HJKMNP-TV-Z]{26}-[0-9a-f]+$")]
    final_name: RunId
    ledger_size_before: int = Field(ge=0)
    ledger_line: str = Field(min_length=2)
    ledger_line_sha256: Sha256
    artifacts: dict[str, ArtifactDigest] = Field(min_length=1)
