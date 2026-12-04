from __future__ import annotations

import stat
from datetime import datetime, timedelta
from pathlib import Path
from typing import Final, Literal, Self

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, JsonValue, ValidationError, model_validator

from .causality_binding import SymbolCausalityCuts
from .strategy_policy import ConfigValue

TRADE_COLUMNS: Final = (
    "ticker",
    "direction",
    "entry_price",
    "entry_time",
    "entry_confidence",
    "exit_price",
    "exit_time",
    "exit_reason",
    "pnl_pct",
    "hold_hours",
    "funding_cost_pct",
    "slippage_pct",
    "size_weight",
    "btc_24h_change",
    "atr_14",
    "adx",
    "volume_ratio",
    "bb_width",
    "rsi_14",
    "trend_5",
    "trend_10",
    "trend_20",
    "range_position_20",
    "volatility_change",
    "btc_rsi_14",
    "hmm_regime",
    "trend_vol_regime",
)
DEFAULT_MAX_RESULT_BYTES: Final = 16 * 1024 * 1024
DEFAULT_MAX_TRADES: Final = 100_000
DEFAULT_MAX_REQUEST_BYTES: Final = 4 * 1024 * 1024
# One signal digest per configured symbol; the bound keeps an untrusted worker from
# padding the behavior block, which no other field length would catch.
MAX_SIGNAL_DIGESTS: Final = 64

# The worker dies on a causality refusal, so the refusal crosses the process boundary only
# as text on stderr, which the isolator wraps into one ``SandboxExecutionError`` shared with
# every other way a run can fail. This marker is how a caller tells that one shape apart.
# It lives here, in the module that owns what crosses the boundary, so the site that writes
# it (``worker._simulate``) and the sites that read it cannot drift to different spellings.
CAUSALITY_REFUSAL: Final = "signal causality check failed"
# The exception type the worker dies of when it refuses. A traceback's last line is
# ``<type>: <message>``, and the type is what separates "the guard ran and rejected the rule"
# from "the rule mentioned the guard's words while failing at something else".
CAUSALITY_REFUSAL_TYPE: Final = "WorkerError"


def is_causality_refusal(detail: str) -> bool:
    """Whether a sandbox execution failure is the worker refusing a non-causal rule.

    ``SandboxExecutionError`` is the isolator's single failure type, and most of what it
    carries - a wall-clock timeout, a dirty staging directory, an unparseable result - is an
    event on the machine that says nothing about the submission. Only this shape is a
    statement about the rule itself, so only this shape earns a durable record - and an
    ``INTEGRITY_FAILURE`` row is permanent, so the shape has to be matched and not merely
    looked for.

    The whole stderr contains the marker for reasons that are not a refusal at all. A rule
    holding ``df["signal causality check failed"]`` dies of ``KeyError: 'signal causality
    check failed'`` on its very first full-frame call, before the guard has run once; a rule
    that prints the phrase in a warning drags it in too. Both used to earn a permanent
    accusation. So this reads the traceback's last meaningful line - the exception line, which
    the isolator's tail capture is there to preserve - and asks whether the *type* that ended
    the process was the worker's own and its message opens with the marker. A ``KeyError`` or
    a ``ValueError`` quoting the same words fails on the type, whatever it says afterwards.

    The type is the worker's own class, bare or module-qualified, because the qualified name
    depends on how the sandbox launched it (``WorkerError`` as a script today,
    ``src.sandbox.worker.WorkerError`` were it ever imported as a module) - but only those two
    spellings, so an unrelated class whose name merely ends in the same letters is not it.
    Missing a real refusal is a false negative that only loses the durable row, so the looser
    end of *that* trade-off is the safe one. What must not be loose is the line itself: the
    guard's message is escaped to a single line where it is built (``signal_causality.one_line``)
    precisely so a submission cannot split this line and slip out of the record.
    """
    lines = [line.strip() for line in detail.splitlines() if line.strip()]
    if not lines:
        return False
    kind, separator, message = lines[-1].partition(": ")
    named = kind == CAUSALITY_REFUSAL_TYPE or kind.endswith(f".{CAUSALITY_REFUSAL_TYPE}")
    return bool(separator) and named and message.startswith(CAUSALITY_REFUSAL)


class SandboxResultError(Exception):
    detail: str

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)

    def __str__(self) -> str:
        return self.detail


class SandboxRequestError(Exception):
    detail: str

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)

    def __str__(self) -> str:
        return self.detail


class WorkerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1]
    source: str = Field(min_length=1, max_length=1_048_576)
    params: dict[str, ConfigValue]
    evaluator_config: dict[str, JsonValue]
    symbols: tuple[str, ...] = Field(min_length=1)
    regime_analysis: bool = False
    # The causality cuts this run must replay, when its caller bound them. Absent on the
    # submission path, where each run is its own draw; present on the forward path, where
    # every retry of one owed date replays the points that date was bound to. A request that
    # carries a damaged binding does not parse - ``SymbolCausalityCuts`` refuses an incomplete
    # cut set - so damage cannot quietly reduce K or turn the check off.
    causality_cuts: dict[str, SymbolCausalityCuts] | None = None


class ContainmentProbeResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1]
    input_read: bool
    input_read_only: bool
    artifact_write: bool
    network_namespace: bool
    ipv4_blocked: bool
    ipv6_blocked: bool
    dns_blocked: bool
    host_paths_hidden: bool
    secret_env_absent: bool
    secret_fd_absent: bool
    limits_exact: bool

    @model_validator(mode="after")
    def require_every_containment_check(self) -> Self:
        checks = (
            self.input_read,
            self.input_read_only,
            self.artifact_write,
            self.network_namespace,
            self.ipv4_blocked,
            self.ipv6_blocked,
            self.dns_blocked,
            self.host_paths_hidden,
            self.secret_env_absent,
            self.secret_fd_absent,
            self.limits_exact,
        )
        if not all(checks):
            raise ValueError("one or more containment checks failed")
        return self


class TradeRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    ticker: str = Field(min_length=1)
    direction: Literal["Long", "Short"]
    entry_price: FiniteFloat
    entry_time: datetime
    entry_confidence: FiniteFloat
    exit_price: FiniteFloat
    exit_time: datetime
    exit_reason: str = Field(min_length=1)
    pnl_pct: FiniteFloat
    hold_hours: FiniteFloat
    funding_cost_pct: FiniteFloat
    slippage_pct: FiniteFloat
    size_weight: FiniteFloat
    btc_24h_change: FiniteFloat
    atr_14: FiniteFloat
    adx: FiniteFloat
    volume_ratio: FiniteFloat
    bb_width: FiniteFloat
    rsi_14: FiniteFloat
    trend_5: FiniteFloat
    trend_10: FiniteFloat
    trend_20: FiniteFloat
    range_position_20: FiniteFloat
    volatility_change: FiniteFloat
    btc_rsi_14: FiniteFloat
    hmm_regime: str
    # Six-state trend x vol label at entry (trend*2 + vol); -1 = unclassified/disabled.
    trend_vol_regime: int = Field(ge=-1, le=5)

    @model_validator(mode="after")
    def require_utc_timestamps(self) -> Self:
        timestamps = (self.entry_time, self.exit_time)
        if any(timestamp.utcoffset() != timedelta(0) for timestamp in timestamps):
            raise ValueError("trade timestamps must be UTC")
        return self


class SymbolSignals(BaseModel):
    """One symbol's signal-frame digest, taken as the rule generated it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str = Field(min_length=1)
    signals_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class SubmissionBehavior(BaseModel):
    """What the rule did, measured inside the sandbox boundary (#483).

    The worker is the only place that may execute submitted source, so it is the only
    place these digests can be taken. ``probe_sha256`` is None when the probe could not
    support an identity claim; ``probe_detail`` then says why.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1]
    probe_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    probe_detail: str | None = Field(default=None, max_length=512)
    executed_signals: tuple[SymbolSignals, ...] = Field(default=(), max_length=MAX_SIGNAL_DIGESTS)


class TradeResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1]
    trades: tuple[TradeRecord, ...] = Field(max_length=DEFAULT_MAX_TRADES)
    # Additive: absent on results produced before the identity policy, which then seal no
    # identity block and keep falling back to the content address for accounting.
    behavior: SubmissionBehavior | None = None


def _frame_records(frame: pd.DataFrame) -> list[dict[str, str | float | datetime]]:
    if tuple(frame.columns) != TRADE_COLUMNS:
        raise SandboxResultError("sandbox worker produced an invalid trade schema")
    return frame.to_dict(orient="records")


def encode_trade_result(frame: pd.DataFrame, path: Path, behavior: SubmissionBehavior | None = None) -> None:
    try:
        result = TradeResult.model_validate(
            {
                "version": 1,
                "trades": _frame_records(frame),
                "behavior": None if behavior is None else behavior.model_dump(mode="json"),
            }
        )
    except ValidationError as error:
        raise SandboxResultError(f"sandbox worker produced invalid trade values: {error}") from error
    path.write_text(result.model_dump_json(), encoding="utf-8")


def encode_worker_request(request: WorkerRequest, path: Path) -> None:
    path.write_text(request.model_dump_json(), encoding="utf-8")


def parse_worker_request(path: Path, max_bytes: int = DEFAULT_MAX_REQUEST_BYTES) -> WorkerRequest:
    try:
        payload = _read_bounded_regular_file(path, max_bytes)
        return WorkerRequest.model_validate_json(payload)
    except (SandboxResultError, ValidationError) as error:
        raise SandboxRequestError(f"sandbox request is invalid: {error}") from error


def encode_containment_probe(result: ContainmentProbeResult, path: Path) -> None:
    path.write_text(result.model_dump_json(), encoding="utf-8")


def parse_containment_probe(path: Path) -> ContainmentProbeResult:
    payload = _read_bounded_regular_file(path, 16_384)
    try:
        return ContainmentProbeResult.model_validate_json(payload)
    except ValidationError as error:
        raise SandboxResultError(f"sandbox containment probe failed: {error}") from error


def _read_bounded_regular_file(path: Path, max_bytes: int) -> bytes:
    try:
        metadata = path.lstat()
        if not stat.S_ISREG(metadata.st_mode):
            raise SandboxResultError("sandbox worker output must be a regular file")
        if metadata.st_size > max_bytes:
            raise SandboxResultError("sandbox worker output exceeds the size limit")
        return path.read_bytes()
    except OSError as error:
        raise SandboxResultError("sandbox worker did not produce trade output") from error


def parse_trade_result(
    path: Path,
    *,
    allowed_symbols: frozenset[str],
    max_bytes: int = DEFAULT_MAX_RESULT_BYTES,
) -> tuple[pd.DataFrame, SubmissionBehavior | None]:
    payload = _read_bounded_regular_file(path, max_bytes)
    try:
        result = TradeResult.model_validate_json(payload)
    except ValidationError as error:
        raise SandboxResultError(f"sandbox worker produced invalid JSON trade output: {error}") from error
    if any(trade.ticker not in allowed_symbols for trade in result.trades):
        raise SandboxResultError("sandbox worker produced a trade for an unexpected symbol")
    behavior = result.behavior
    if behavior is not None and any(entry.symbol not in allowed_symbols for entry in behavior.executed_signals):
        raise SandboxResultError("sandbox worker reported signals for an unexpected symbol")
    records = [trade.model_dump(mode="python") for trade in result.trades]
    frame = pd.DataFrame.from_records(records, columns=TRADE_COLUMNS)
    for column in ("entry_time", "exit_time"):
        frame[column] = pd.to_datetime(frame[column], utc=True)
    return frame, behavior
