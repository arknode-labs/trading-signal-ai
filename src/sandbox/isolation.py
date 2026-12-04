from __future__ import annotations

import hashlib
import os
import signal
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Final

import pandas as pd

from src.ark_quant.config.base import DataGenConfig
from src.ark_quant.evaluator_config import build_evaluator_config
from src.research.regime_stability.six_state_regime import CAUSAL_WARMUP_BARS

from .bar_frame import strategy_bar_frame_error
from .causality_binding import CausalityBinder, SymbolCausalityCuts, bound_population
from .linux_isolator import (
    SANDBOX_ARTIFACTS,
    SANDBOX_INPUT,
    LinuxSandboxRuntime,
    SandboxMounts,
    SandboxUnavailableError,
    build_sandbox_command,
    discover_linux_runtime,
)
from .submission import ResolvedSubmission
from .worker_protocol import (
    SandboxResultError,
    SubmissionBehavior,
    WorkerRequest,
    encode_worker_request,
    parse_containment_probe,
    parse_trade_result,
)

PROJECT_ROOT: Final = Path(__file__).resolve().parents[2]
# Bound on the worker stderr carried back with a failure. See ``_captured_stderr`` for why the
# tail is the end that is kept.
MAX_STDERR_BYTES: Final = 65_536


class SandboxExecutionError(Exception):
    detail: str

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)

    def __str__(self) -> str:
        return self.detail


@dataclass(frozen=True, slots=True)
class SandboxLimits:
    """Resource ceilings for one isolated sandbox run."""

    wall_seconds: float = 180.0
    memory_bytes: int = 2_147_483_648
    file_bytes: int = 16_777_216
    file_descriptors: int = 64


@dataclass(frozen=True, slots=True)
class ProcessOutcome:
    returncode: int
    stderr: str
    timed_out: bool


@dataclass(frozen=True, slots=True)
class SandboxExecution:
    """One hermetic run: the trades it booked and the behavior digests it was measured by."""

    trades: pd.DataFrame
    behavior: SubmissionBehavior | None


def _evaluator_config(submission: ResolvedSubmission) -> dict[str, object]:
    config = submission.config
    data_config = DataGenConfig(
        strategy_name="lagged_momentum",
        tickers=list(config.symbols),
        timeframe=config.timeframe,
        entry_price_mode=config.entry_price_mode,
        sub_bar_timeframe=None,
        horizon=config.max_hold_bars,
        barrier_width=config.barrier_width,
        volatility_window=config.volatility_window,
        chandelier_atr_period=config.chandelier_atr_period,
        chandelier_atr_mult=config.chandelier_atr_mult,
        fees_pct=config.fees_pct,
        sim_strategy=config.sim_strategy,
        include_funding_costs=config.include_funding_costs,
        slippage_model=config.slippage_model,
        fixed_slippage_bps=5.0,
        end_date=config.end_date_seal.isoformat(),
    )
    return dict(build_evaluator_config(data_config))


def _validate_and_seal_bars(
    bars_by_symbol: dict[str, pd.DataFrame], submission: ResolvedSubmission
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    expected_symbols = set(submission.config.symbols)
    if set(bars_by_symbol) != expected_symbols:
        raise SandboxExecutionError("bars must be supplied for exactly the configured symbols")
    window_start = pd.Timestamp(submission.config.window.start, tz="UTC")
    window_end_exclusive = pd.Timestamp(submission.config.window.end, tz="UTC") + pd.Timedelta(days=1)
    lookback_bars = CAUSAL_WARMUP_BARS if submission.config.report.regime_analysis else 0
    sealed_bars: dict[str, pd.DataFrame] = {}
    lookback_by_symbol: dict[str, pd.DataFrame] = {}
    for symbol, frame in bars_by_symbol.items():
        if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
            raise SandboxExecutionError(f"bars for {symbol} must use a UTC DatetimeIndex")
        if str(frame.index.tz) not in {"UTC", "Etc/UTC"}:
            raise SandboxExecutionError(f"bars for {symbol} must use a UTC DatetimeIndex")
        if not frame.index.is_monotonic_increasing or not frame.index.is_unique:
            raise SandboxExecutionError(f"bars for {symbol} must use a unique increasing index")
        if frame.empty:
            raise SandboxExecutionError(f"bars for {symbol} have no rows inside the configured window")
        validation_error = strategy_bar_frame_error(frame)
        if validation_error is not None:
            raise SandboxExecutionError(f"bars for {symbol} {validation_error}")
        if str(frame.index[-1])[:10] > submission.config.end_date_seal.isoformat():
            raise SandboxExecutionError(f"bars for {symbol} exceed the end-date seal")
        sealed_frame = frame.loc[(frame.index >= window_start) & (frame.index < window_end_exclusive)].copy()
        if sealed_frame.empty:
            raise SandboxExecutionError(f"bars for {symbol} have no rows inside the configured window")
        sealed_bars[symbol] = sealed_frame
        if lookback_bars > 0:
            # Regime-warmup prefix (#401): label computation only — the strategy simulation
            # never sees these rows. Best-effort: short or absent history degrades to
            # unclassified labels in the worker, never a failure.
            prefix = frame.loc[frame.index < window_start].tail(lookback_bars).copy()
            if not prefix.empty:
                lookback_by_symbol[symbol] = prefix
    return sealed_bars, lookback_by_symbol


def _kill_process_group(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    process.wait()


def _run_command(command: tuple[str, ...], wall_seconds: float) -> ProcessOutcome:
    with tempfile.TemporaryFile(mode="w+b") as stderr_file:
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=stderr_file,
                cwd="/",
                env={},
                start_new_session=True,
                close_fds=True,
            )
        except OSError as error:
            raise SandboxUnavailableError(f"sandbox launcher could not start: {error.strerror}") from error
        timed_out = False
        try:
            process.wait(timeout=wall_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            _kill_process_group(process)
        return ProcessOutcome(returncode=process.returncode, stderr=_captured_stderr(stderr_file), timed_out=timed_out)


def _captured_stderr(stderr_file: IO[bytes]) -> str:
    """The last ``MAX_STDERR_BYTES`` of the worker's stderr, not the first.

    Which end is kept decides whether a failure can be classified at all. The worker dies by
    letting its exception escape, so the line naming *why* - including the marker
    ``forward_daily`` uses to tell a causality refusal from infrastructure noise - is the last
    line, and everything a rule printed on its way there comes before it. Keeping the head
    would drop the diagnosis whenever the noise reaches the cap, and the causality check makes
    that reachable rather than hypothetical: every replay is a fresh module exec with a fresh
    ``__warningregistry__``, so pandas and numpy warnings are re-emitted per replay instead of
    deduplicated. A refusal misread as noise is recorded on the board as nothing, which is the
    silent stall the forward boundary exists to end.
    """
    size = stderr_file.seek(0, os.SEEK_END)
    dropped = max(size - MAX_STDERR_BYTES, 0)
    _ = stderr_file.seek(dropped)
    tail = stderr_file.read(MAX_STDERR_BYTES).decode("utf-8", errors="replace").strip()
    return f"[{dropped} earlier bytes of stderr dropped]\n{tail}" if dropped else tail


def _sandbox_command(
    runtime: LinuxSandboxRuntime,
    mounts: SandboxMounts,
    limits: SandboxLimits,
    arguments: tuple[str, ...],
) -> tuple[str, ...]:
    return build_sandbox_command(
        runtime=runtime,
        mounts=mounts,
        memory_bytes=limits.memory_bytes,
        file_bytes=limits.file_bytes,
        file_descriptors=limits.file_descriptors,
        worker_arguments=arguments,
    )


def _verify_containment(runtime: LinuxSandboxRuntime, mounts: SandboxMounts, limits: SandboxLimits) -> None:
    probe_input = mounts.input_root / "probe.txt"
    probe_result = mounts.artifact_root / "probe.json"
    probe_write = mounts.artifact_root / "probe-write.txt"
    try:
        probe_input.write_text("sealed-input", encoding="utf-8")
        input_hash = hashlib.sha256(probe_input.read_bytes()).digest()
        parent_network_namespace = os.readlink("/proc/self/ns/net")
        with tempfile.NamedTemporaryFile(
            mode="w+b",
            prefix="ark-sandbox-parent-secret-",
            dir=mounts.input_root.parent,
        ) as secret_file:
            secret_file.write(b"must-not-leak")
            secret_file.flush()
            secret_name = Path(secret_file.name).name
            command = _sandbox_command(
                runtime,
                mounts,
                limits,
                (
                    "--probe",
                    str(SANDBOX_INPUT / "probe.txt"),
                    str(SANDBOX_ARTIFACTS / "probe.json"),
                    str(limits.memory_bytes),
                    str(limits.file_bytes),
                    str(limits.file_descriptors),
                    parent_network_namespace,
                    secret_name,
                ),
            )
            outcome = _run_command(command, wall_seconds=10.0)
        if outcome.timed_out:
            raise SandboxUnavailableError("sandbox containment probe timed out")
        if outcome.returncode != 0:
            raise SandboxUnavailableError(f"sandbox containment probe failed: {outcome.stderr}")
        if hashlib.sha256(probe_input.read_bytes()).digest() != input_hash:
            raise SandboxUnavailableError("sandbox containment probe mutated sealed input")
        try:
            parse_containment_probe(probe_result)
        except SandboxResultError as error:
            raise SandboxUnavailableError(error.detail) from error
    finally:
        probe_input.unlink(missing_ok=True)
        probe_result.unlink(missing_ok=True)
        probe_write.unlink(missing_ok=True)


def _bound_cuts(
    binder: CausalityBinder | None,
    sealed_bars: dict[str, pd.DataFrame],
) -> dict[str, SymbolCausalityCuts] | None:
    """The cuts this run must replay, bound to the sealed frames it is about to hand over.

    Bound here rather than by the caller because *here* is where the population becomes final:
    the caller's frames are trimmed to the submission's window a few lines above, and cuts
    bound to an untrimmed frame would name prefixes the rule never sees. A binder that cannot
    establish or recover a binding raises, and the run does not start - the one thing that must
    never happen is a run proceeding on points it drew for itself.
    """
    if binder is None:
        return None
    populations = {symbol: bound_population(frame.index.values) for symbol, frame in sealed_bars.items()}
    return dict(binder.bind(populations))


def _write_inputs(
    input_root: Path,
    submission: ResolvedSubmission,
    bars_by_symbol: dict[str, pd.DataFrame],
    lookback_by_symbol: dict[str, pd.DataFrame] | None = None,
    causality_cuts: dict[str, SymbolCausalityCuts] | None = None,
) -> None:
    bars_root = input_root / "bars"
    bars_root.mkdir()
    for index, symbol in enumerate(submission.config.symbols):
        bars_by_symbol[symbol].to_parquet(bars_root / f"{index}.parquet")
    if lookback_by_symbol:
        lookback_root = input_root / "bars_lookback"
        lookback_root.mkdir()
        for index, symbol in enumerate(submission.config.symbols):
            prefix = lookback_by_symbol.get(symbol)
            if prefix is not None and not prefix.empty:
                prefix.to_parquet(lookback_root / f"{index}.parquet")
    request = WorkerRequest.model_validate(
        {
            "version": 1,
            "source": submission.strategy_source,
            "params": submission.config.params,
            "evaluator_config": _evaluator_config(submission),
            "symbols": submission.config.symbols,
            "regime_analysis": submission.config.report.regime_analysis,
            "causality_cuts": causality_cuts,
        }
    )
    encode_worker_request(request, input_root / "request.json")


def execute_submission(
    submission: ResolvedSubmission,
    bars_by_symbol: dict[str, pd.DataFrame],
    limits: SandboxLimits = SandboxLimits(),
    *,
    artifact_directory: Path | None = None,
    causality_binder: CausalityBinder | None = None,
) -> SandboxExecution:
    sealed_bars, lookback_by_symbol = _validate_and_seal_bars(bars_by_symbol, submission)
    causality_cuts = _bound_cuts(causality_binder, sealed_bars)
    runtime = discover_linux_runtime()
    with tempfile.TemporaryDirectory(prefix="ark-sandbox-input-") as input_directory:
        input_root = Path(input_directory)
        if artifact_directory is None:
            artifact_context = tempfile.TemporaryDirectory(prefix="ark-sandbox-artifact-")
            artifact_root = Path(artifact_context.name)
        else:
            artifact_context = None
            artifact_root = artifact_directory.resolve()
            artifact_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            if any(artifact_root.iterdir()):
                raise SandboxExecutionError("sandbox artifact staging directory must be empty")
            mounts = SandboxMounts(PROJECT_ROOT / "src", input_root, artifact_root)
            _verify_containment(runtime, mounts, limits)
            _write_inputs(input_root, submission, sealed_bars, lookback_by_symbol, causality_cuts)
            result_path = artifact_root / "trades.json"
            command = _sandbox_command(
                runtime,
                mounts,
                limits,
                (str(SANDBOX_INPUT / "request.json"), str(SANDBOX_ARTIFACTS / "trades.json")),
            )
            outcome = _run_command(command, limits.wall_seconds)
            if outcome.timed_out:
                result_path.unlink(missing_ok=True)
                raise SandboxExecutionError("sandbox strategy timed out")
            if outcome.returncode != 0:
                result_path.unlink(missing_ok=True)
                raise SandboxExecutionError(f"sandbox strategy failed: {outcome.stderr}")
            try:
                trades, behavior = parse_trade_result(result_path, allowed_symbols=frozenset(submission.config.symbols))
                return SandboxExecution(trades=trades, behavior=behavior)
            except SandboxResultError as error:
                result_path.unlink(missing_ok=True)
                raise SandboxExecutionError(error.detail) from error
        finally:
            if artifact_context is not None:
                artifact_context.cleanup()
