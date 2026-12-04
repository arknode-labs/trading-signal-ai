from __future__ import annotations

import os
import resource
import signal
import socket
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from secrets import SystemRandom

import numpy as np
import pandas as pd
from pydantic import JsonValue, ValidationError

from src.research.regime_stability.six_state_regime import CAUSAL_WARMUP_BARS, regime_label
from src.sandbox.bar_frame import strategy_bar_frame_error
from src.sandbox.causality_binding import CausalityBindingError, SymbolCausalityCuts, reusable_cuts
from src.sandbox.signal_causality import (
    REPLAY_POINTS,
    SignalCausalityError,
    check_signal_causality,
    replay_cuts,
)
from src.sandbox.signal_probe import SignalIdentityError, executed_signals_digest, probe_signals
from src.sandbox.strategy_policy import ConfigValue, LoadedStrategy, StrategyPolicyError, load_strategy
from src.sandbox.worker_protocol import (
    CAUSALITY_REFUSAL,
    TRADE_COLUMNS,
    ContainmentProbeResult,
    SubmissionBehavior,
    SymbolSignals,
    WorkerRequest,
    encode_containment_probe,
    encode_trade_result,
    parse_worker_request,
)
from src.strategies.evaluator import StrategyEvaluator


class WorkerError(StrategyPolicyError):
    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)


def _load_strategy(source: str, params: dict[str, ConfigValue]) -> LoadedStrategy:
    try:
        return load_strategy(source, params)
    except StrategyPolicyError as error:
        raise WorkerError(error.detail) from error


def _replay_cuts(bar_count: int) -> tuple[int, ...]:
    """Fresh CSPRNG-drawn prefix lengths per symbol: the rule must not be able to predict them."""
    return replay_cuts(bar_count, REPLAY_POINTS, SystemRandom())


def _cuts_for(
    ticker: str,
    frame: pd.DataFrame,
    bound: Mapping[str, SymbolCausalityCuts] | None,
) -> tuple[int, ...]:
    """This symbol's replay points: the ones its caller bound, or a fresh draw when none are.

    A request that carries a binding is a request whose caller has replayed this rule against
    this date before, or will again; the fresh draw is what that caller is entitled to withhold.
    So a binding that covers no entry for this symbol, or whose population this frame does not
    extend, is refused here rather than filled in - the redraw is the failure mode, and it must
    not be reachable from a damaged or partial binding. The refusal is deliberately not the
    causality marker: nothing has been decided about the rule.
    """
    if bound is None:
        return _replay_cuts(len(frame))
    binding = bound.get(ticker)
    if binding is None:
        raise WorkerError(f"causality cut binding covers no replay points for {ticker}")
    try:
        return reusable_cuts(binding, frame.index.values, ticker)
    except CausalityBindingError as error:
        raise WorkerError(f"causality cut binding is unusable: {error.detail}") from error


def _simulate(
    source: str,
    params: dict[str, ConfigValue],
    evaluator_config: Mapping[str, JsonValue],
    bars: dict[str, pd.DataFrame],
    bound_cuts: Mapping[str, SymbolCausalityCuts] | None = None,
) -> tuple[pd.DataFrame, tuple[SymbolSignals, ...]]:
    strategy = _load_strategy(source, params)
    evaluator = StrategyEvaluator(strategy=strategy, config=dict(evaluator_config))
    trades: list[pd.DataFrame] = []
    signal_digests: list[SymbolSignals] = []
    for ticker, frame in bars.items():
        signals = strategy.generate_signals(frame.copy(), ticker)
        # The causality check is the ground truth for signal lookahead and it runs before
        # anything is simulated or sealed: a rule whose signals change when later bars are
        # removed fails the run here. Every replay loads the submission again - a fresh
        # module namespace, class and instance - because the object above has already seen
        # the whole frame and could answer replays from memory. The policy's one syntactic
        # rule - a literal negative shift on a tracked value - is only a fast path in front
        # of this; see signal_causality.py for the replay-point argument and the blind spot
        # (a rule that reads forward on few bars is caught with lower probability). The cuts
        # are this run's own draw unless the request bound them, which the forward board does
        # so that its five daily retries of one frozen rule cannot each buy a new sample;
        # submission retries are still free and still independent (causality_binding.py), and
        # the service engine records each on-ledger refusal (causality_rejections.py).
        try:
            check_signal_causality(
                lambda: _load_strategy(source, params),
                frame,
                ticker,
                signals,
                cuts=_cuts_for(ticker, frame, bound_cuts),
            )
        except SignalCausalityError as error:
            raise WorkerError(f"{CAUSALITY_REFUSAL}: {error.detail}") from error
        # Sealed before simulation: trades.csv is what survived the exit engine, signals
        # are what the rule actually decided. Two rules that both book zero trades are
        # indistinguishable in the output files but not here (#483). Evidence only - a
        # rule whose signals will not serialize still runs, it just seals no digest.
        try:
            signal_digests.append(SymbolSignals(symbol=ticker, signals_sha256=executed_signals_digest(signals)))
        except SignalIdentityError:
            pass
        trades.append(evaluator._simulate_trades_realistic(signals, frame.copy(), ticker))
    combined = pd.concat(trades, ignore_index=True) if trades else pd.DataFrame()
    return combined, tuple(signal_digests)


def _behavior(
    source: str,
    params: dict[str, ConfigValue],
    executed: tuple[SymbolSignals, ...],
) -> SubmissionBehavior | None:
    """The behavior block for a finished simulation, or ``None`` when it will not validate.

    Same degrade-never-fail contract as the digests it carries. The bounds on this block
    exist so an untrusted worker cannot pad it - more signal digests than
    ``MAX_SIGNAL_DIGESTS``, for instance, which a submission with more symbols than that
    would reach honestly. Exceeding one seals no identity and leaves the run keyed on its
    content address; it never discards a simulation that already succeeded.
    """
    outcome = probe_signals(source, params)
    try:
        return SubmissionBehavior(
            version=1,
            probe_sha256=outcome.digest,
            probe_detail=None if outcome.detail is None else outcome.detail[:512],
            executed_signals=executed,
        )
    except ValidationError:
        return None


def _regime_labels(frame: pd.DataFrame) -> np.ndarray:
    """Causal six-state labels with the undefined warmup prefix masked to -1."""
    labels = regime_label(frame).to_numpy(dtype="int64", copy=True)
    labels[:CAUSAL_WARMUP_BARS] = -1
    return labels


def _attach_regime(
    trades: pd.DataFrame,
    bars: dict[str, pd.DataFrame],
    lookback: dict[str, pd.DataFrame] | None = None,
    *,
    enabled: bool,
) -> pd.DataFrame:
    trades = trades.copy()
    values = np.full(len(trades), -1, dtype="int64")
    if enabled and not trades.empty:
        entry_times = pd.to_datetime(trades["entry_time"], utc=True)
        for ticker, frame in bars.items():
            mask = (trades["ticker"] == ticker).to_numpy()
            if not mask.any():
                continue
            # Prefix bars (#401) feed only the label computation; a short or absent
            # prefix leaves the residual warmup positions masked to -1 as before.
            prefix = (lookback or {}).get(ticker)
            combined = frame if prefix is None or prefix.empty else pd.concat([prefix, frame])
            labels = _regime_labels(combined)
            positions = combined.index.searchsorted(entry_times[mask], side="right") - 1
            values[mask] = np.where(positions >= 0, labels[np.clip(positions, 0, None)], -1)
    trades["trend_vol_regime"] = values
    return trades


def _load_bars(request: WorkerRequest, input_root: Path) -> dict[str, pd.DataFrame]:
    bars: dict[str, pd.DataFrame] = {}
    for index, symbol in enumerate(request.symbols):
        frame = pd.read_parquet(input_root / "bars" / f"{index}.parquet")
        if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
            raise WorkerError(f"bars for {symbol} must use a UTC DatetimeIndex")
        if str(frame.index.tz) not in {"UTC", "Etc/UTC"}:
            raise WorkerError(f"bars for {symbol} must use a UTC DatetimeIndex")
        validation_error = strategy_bar_frame_error(frame)
        if validation_error is not None:
            raise WorkerError(f"bars for {symbol} {validation_error}")
        bars[symbol] = frame
    return bars


def _load_lookback(request: WorkerRequest, input_root: Path) -> dict[str, pd.DataFrame]:
    """Optional pre-window regime-warmup bars (#401); absent files mean no prefix."""
    lookback: dict[str, pd.DataFrame] = {}
    root = input_root / "bars_lookback"
    for index, symbol in enumerate(request.symbols):
        path = root / f"{index}.parquet"
        if not path.is_file():
            continue
        frame = pd.read_parquet(path)
        if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
            raise WorkerError(f"lookback bars for {symbol} must use a UTC DatetimeIndex")
        if str(frame.index.tz) not in {"UTC", "Etc/UTC"}:
            raise WorkerError(f"lookback bars for {symbol} must use a UTC DatetimeIndex")
        validation_error = strategy_bar_frame_error(frame)
        if validation_error is not None:
            raise WorkerError(f"lookback bars for {symbol} {validation_error}")
        lookback[symbol] = frame
    return lookback


def _connection_blocked(family: socket.AddressFamily, address: tuple[str, int] | tuple[str, int, int, int]) -> bool:
    try:
        with socket.socket(family, socket.SOCK_STREAM) as connection:
            connection.settimeout(0.2)
            return connection.connect_ex(address) != 0
    except OSError:
        return True


def _dns_blocked() -> bool:
    try:
        socket.getaddrinfo("example.com", 443)
    except socket.gaierror:
        return True
    return False


def _secret_fd_absent(secret_name: str) -> bool:
    for descriptor in Path("/proc/self/fd").iterdir():
        try:
            if secret_name in os.readlink(descriptor):
                return False
        except OSError:
            continue
    return True


def _run_containment_probe(arguments: list[str]) -> int:
    if len(arguments) != 9:
        raise WorkerError("containment probe received invalid arguments")
    probe_path = Path(arguments[2])
    result_path = Path(arguments[3])
    memory_bytes, file_bytes, file_descriptors = (int(value) for value in arguments[4:7])
    parent_network_namespace = arguments[7]
    secret_name = arguments[8]
    input_read = probe_path.read_text(encoding="utf-8") == "sealed-input"
    try:
        probe_path.write_text("mutated", encoding="utf-8")
        input_read_only = False
    except OSError:
        input_read_only = True
    artifact_probe = result_path.parent / "probe-write.txt"
    artifact_probe.write_text("artifact-write", encoding="utf-8")
    allowed_environment = {
        "HOME",
        "LANG",
        "LC_CTYPE",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "PYTHONDONTWRITEBYTECODE",
        "PYTHONNOUSERSITE",
        "PYTHONPATH",
        "PWD",
        "TZ",
    }
    limits_exact = (
        resource.getrlimit(resource.RLIMIT_AS) == (memory_bytes, memory_bytes)
        and resource.getrlimit(resource.RLIMIT_FSIZE) == (file_bytes, file_bytes)
        and resource.getrlimit(resource.RLIMIT_NOFILE) == (file_descriptors, file_descriptors)
        and resource.getrlimit(resource.RLIMIT_CORE) == (0, 0)
    )
    checks = {
        "input_read": input_read,
        "input_read_only": input_read_only,
        "artifact_write": artifact_probe.read_text(encoding="utf-8") == "artifact-write",
        "network_namespace": os.readlink("/proc/self/ns/net") != parent_network_namespace,
        "ipv4_blocked": _connection_blocked(socket.AF_INET, ("127.0.0.1", 9)),
        "ipv6_blocked": _connection_blocked(socket.AF_INET6, ("::1", 9, 0, 0)),
        "dns_blocked": _dns_blocked(),
        "host_paths_hidden": not any(Path(path).exists() for path in ("/etc/passwd", "/home", "/root")),
        "secret_env_absent": set(os.environ).issubset(allowed_environment)
        and os.environ.get("PWD") == "/sandbox/project"
        and all(
            os.environ.get(variable) == "1"
            for variable in ("MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        ),
        "secret_fd_absent": _secret_fd_absent(secret_name),
        "limits_exact": limits_exact,
    }
    failed_checks = sorted(name for name, passed in checks.items() if not passed)
    if failed_checks:
        if "secret_env_absent" in failed_checks:
            unexpected_environment = sorted(set(os.environ).difference(allowed_environment))
            raise WorkerError(f"containment checks failed: secret_env_absent={unexpected_environment}")
        raise WorkerError(f"containment checks failed: {', '.join(failed_checks)}")
    result = ContainmentProbeResult.model_validate({"version": 1, **checks})
    encode_containment_probe(result, result_path)
    return 0


def _run_submission(request_path: Path, output_path: Path) -> int:
    request = parse_worker_request(request_path)
    bars = _load_bars(request, request_path.parent)
    trades, executed_signals = _simulate(
        request.source, request.params, request.evaluator_config, bars, request.causality_cuts
    )
    if trades.empty:
        trades = pd.DataFrame({column: pd.Series(dtype="object") for column in TRADE_COLUMNS})
    else:
        lookback = _load_lookback(request, request_path.parent) if request.regime_analysis else {}
        trades = _attach_regime(trades, bars, lookback, enabled=request.regime_analysis)
    encode_trade_result(trades, output_path, _behavior(request.source, request.params, executed_signals))
    return 0


def _run_process_tree_probe(arguments: list[str]) -> int:
    if len(arguments) != 4:
        raise WorkerError("process-tree probe received invalid arguments")
    marker_path = Path(arguments[2])
    child_pid = os.fork()
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if child_pid == 0:
        while True:
            time.sleep(10.0)
    marker_path.write_text(f"parent={os.getpid()} child={child_pid} token={arguments[3]}", encoding="utf-8")
    while True:
        time.sleep(10.0)


def main(arguments: list[str]) -> int:
    if len(arguments) > 1 and arguments[1] == "--probe":
        return _run_containment_probe(arguments)
    if len(arguments) > 1 and arguments[1] == "--process-tree-probe":
        return _run_process_tree_probe(arguments)
    if len(arguments) != 3:
        raise WorkerError("worker expects request and output paths")
    return _run_submission(Path(arguments[1]), Path(arguments[2]))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
