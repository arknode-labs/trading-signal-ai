"""Deterministic signal digests: hash what a rule *does*, not what its source looks like.

Three digests live here and they answer different questions:

* :func:`signals_digest` is the graduation smoke digest - a rule replayed over the fixed
  :func:`identity_frame`. Its bytes are frozen: graduation bundles reference the value.
* :func:`probe_signals` replays a rule over :func:`mechanism_probe_frame`, a richer fixed
  synthetic frame, under its own bounded deadline. Its value depends on neither the bar
  mirror nor the simulation engine, which is what makes it usable as the behavior half of a
  mechanism identity (:mod:`src.sandbox.mechanism_identity`). It degrades - never fails -
  when a rule raises, returns a non-frame, emits no variation, or does not terminate. The
  deadline is a repeating SIGALRM raised inside the rule's own frame, so it bounds
  interruptible Python-level execution only. A rule blocked inside a single long C-level
  numpy or pandas call, or one absorbing every alarm with a bare ``except:``, is bounded by
  the run-level ``SandboxLimits.wall_seconds`` instead - see the design doc's "Fail-safe
  degradation" section for why closing that needs a separately killable process.
* :func:`executed_signals_digest` hashes the signal frame a rule actually produced on one
  run's sealed bars. It is bars-dependent and therefore never an identity component, but
  it is the only artifact that can tell two zero-trade runs apart after the fact - the gap
  that made byte-identical *output* unusable as proof of behavioral equality.

Everything here **executes submitted strategy source**. Call it only from inside the
hermetic worker boundary (:mod:`src.sandbox.worker`) or an already-isolated CLI path,
never from the service process.
"""

from __future__ import annotations

import hashlib
import json
import logging
import signal
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from types import FrameType
from typing import Final, final

import numpy as np
import pandas as pd  # canonical StrategyBase boundary; # PANDAS_OK
from typing_extensions import override

from .bar_contract import FLOW_FEATURE_COLUMNS
from .strategy_policy import ConfigValue, load_strategy

LOGGER = logging.getLogger(__name__)

# Graduation smoke frame (frozen - changing it changes every graduation identity).
IDENTITY_PERIODS: Final = 512

# Mechanism-probe frame. Independent of IDENTITY_PERIODS on purpose: this frame exists to
# *discriminate* rules, so it is longer and carries deliberate cycles, shocks, and every
# optional flow column. Changing it changes mechanism identities and therefore requires a
# new IDENTITY_POLICY_VERSION.
PROBE_PERIODS: Final = 1_024
# Two probe symbols, so a rule that branches on ticker still hashes differently. A rule
# that branches on a ticker outside this tuple is invisible to the probe - a documented
# limit of policy v1, not a bug.
PROBE_SYMBOLS: Final[tuple[str, ...]] = ("BTC-USD", "ETH-USD")

# The probe is an evidence-gathering measurement, so it may never spend the run's budget.
# Small relative to ``SandboxLimits.wall_seconds``: a rule that needs longer than this on
# 2 x 1024 synthetic bars is not going to yield a usable identity anyway, and the run it
# belongs to has already finished simulating by the time the probe starts.
PROBE_DEADLINE_SECONDS: Final = 10.0
# The deadline alarm is delivered into the rule's *own* frame, so a one-shot alarm that the
# rule swallows is never delivered again. Re-arming at this interval keeps interrupting it.
PROBE_DEADLINE_RETRY_SECONDS: Final = 1.0
# Disarming needs one attempt on a working timer, and one retry per alarm that lands mid
# disarm. Bounded so a timer that never reports itself cleared costs the caller's SIGALRM
# disposition rather than livelocking the worker - the failure this deadline exists to avoid.
PROBE_DISARM_ATTEMPTS: Final = 8


@final
class SignalIdentityError(Exception):
    detail: str

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)

    @override
    def __str__(self) -> str:
        return self.detail


@dataclass(frozen=True, slots=True)
class ProbeOutcome:
    """The result of replaying a rule over the mechanism-probe frame.

    ``digest`` is ``None`` whenever the probe cannot support an identity claim - the rule
    raised, returned a non-frame, produced signals with no variation at all, or ran past
    ``PROBE_DEADLINE_SECONDS`` without finishing. A frame with no variation would merge
    unrelated rules into one mechanism, so it is rejected rather than trusted: the caller
    then falls back to the weaker source-content grade, which can only over-count trials,
    never under-count them.
    """

    digest: str | None
    detail: str | None


def identity_frame() -> pd.DataFrame:
    """The frozen graduation smoke frame. Do not change - graduation digests depend on it."""
    index = pd.date_range("2020-01-01", periods=IDENTITY_PERIODS, freq="h", tz="UTC")
    phase = np.arange(IDENTITY_PERIODS, dtype=float)
    close = 100.0 + phase * 0.02 + np.sin(phase / 9.0) * 2.0
    return pd.DataFrame(
        {
            "open": close - 0.1,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": 1_000.0 + phase,
        },
        index=index,
    )


def mechanism_probe_frame() -> pd.DataFrame:
    """A fixed synthetic frame carrying OHLCV plus every flow-feature column.

    Closed-form rather than seeded-random, so the values are stable across NumPy releases.

    The amplitude is deliberately crypto-like - multiplicative swings of roughly 2.5x with
    periodic crashes - rather than a gentle drift. A quiet frame would leave every
    threshold rule emitting nothing, and "emitted nothing" is the one output that unrelated
    rules share, so a quiet frame degrades the whole policy to the source-content grade.

    The OHLC envelope is valid by construction: the high/low band is at least 0.5% of close
    while open never leaves 0.2% of close, and every price stays positive.
    """
    index = pd.date_range("2021-01-01", periods=PROBE_PERIODS, freq="h", tz="UTC")
    phase = np.arange(PROBE_PERIODS, dtype=float)
    # Drift, three incommensurate cycles, and a periodic crash, so trend-, mean-reversion-,
    # breakout-, and volatility-triggered rules all find something to react to. Built in log
    # space so returns, not absolute prices, carry the structure a rule keys on.
    log_price = (
        0.0004 * phase
        + 0.55 * np.sin(phase / 61.0)
        + 0.22 * np.sin(phase / 13.0 + 1.0)
        + 0.07 * np.sin(phase / 3.0 + 2.0)
        - 0.35 * (phase % 211.0 < 8.0)
    )
    close = 100.0 * np.exp(log_price)
    band = close * (0.005 + 0.008 * np.abs(np.cos(phase / 7.0)))
    frame = pd.DataFrame(
        {
            "open": close * (1.0 - 0.002 * np.sin(phase / 3.0)),
            "high": close + band,
            "low": close - band,
            "close": close,
            "volume": 1_000.0 + (phase % 53.0) * 25.0 + np.abs(np.sin(phase / 17.0)) * 400.0,
            "funding_rate": np.sin(phase / 23.0) * 0.0004,
            "oi_delta": np.cos(phase / 19.0) * 1_500.0,
            "liq_long_usd": np.abs(np.sin(phase / 29.0)) * 50_000.0,
            "liq_short_usd": np.abs(np.cos(phase / 31.0)) * 50_000.0,
            "taker_imbalance": np.sin(phase / 41.0) * 0.6,
        },
        index=index,
    )
    return frame.loc[:, ["open", "high", "low", "close", "volume", *FLOW_FEATURE_COLUMNS]]


def _serialize_signals(signals: object) -> str:
    if not isinstance(signals, pd.DataFrame):
        raise SignalIdentityError(detail="strategy identity smoke must return a pandas DataFrame")
    signals_json = signals.to_json(orient="split", date_format="iso", date_unit="ns", double_precision=15)
    if not isinstance(signals_json, str):
        raise SignalIdentityError(detail="strategy identity smoke did not serialize signals")
    return signals_json


def signals_digest(
    source: str,
    params: Mapping[str, ConfigValue],
    symbols: Sequence[str],
    *,
    frame: Callable[[], pd.DataFrame] = identity_frame,
) -> str:
    """Replay ``source`` over ``frame`` for each symbol and hash the serialized signals."""
    strategy = load_strategy(source, dict(params))
    hashed: list[dict[str, str]] = [
        {"symbol": symbol, "signals": _serialize_signals(strategy.generate_signals(frame(), symbol))}
        for symbol in symbols
    ]
    payload = json.dumps(hashed, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def executed_signals_digest(signals: pd.DataFrame) -> str:
    """Hash one symbol's signal frame exactly as it was generated during a sealed run."""
    return hashlib.sha256(_serialize_signals(signals).encode("utf-8")).hexdigest()


def _varies(frame: pd.DataFrame) -> bool:
    if frame.empty or frame.shape[1] == 0:
        return False
    for column in frame.columns:
        try:
            if frame[column].nunique(dropna=True) >= 2:
                return True
        except TypeError:
            # Unhashable cell values cannot be counted, but they are variation by nature.
            return True
    return False


@final
class _ProbeDeadlineExceeded(BaseException):
    """Raised on the probe's own SIGALRM. Private: it never leaves :func:`probe_signals`.

    Derived from ``BaseException`` for the same reason ``KeyboardInterrupt`` is: it is
    raised inside the untrusted rule's own frame, and a rule must not be able to catch the
    deadline that bounds it. Defence in depth rather than a live hole - the policy's
    ``SAFE_BUILTINS`` exposes no exception name to catch by - but the deadline should not
    depend on the builtin allowlist to keep holding.
    """


_SignalHandler = Callable[[int, FrameType | None], object] | int | None


def _raise_probe_deadline(_signal_number: int, _frame: FrameType | None) -> None:
    raise _ProbeDeadlineExceeded


@contextmanager
def _probe_deadline(seconds: float) -> Iterator[None]:
    """Bound the probe's wall clock, and always disarm the alarm on the way out.

    The worker is single-threaded, so SIGALRM is the whole mechanism. Off the main thread
    the alarm cannot be installed at all; the probe then runs unbounded, which is the
    pre-deadline behavior and still cannot fail a run.

    The timer is armed to *repeat*, not to fire once, so an alarm the rule manages to
    swallow is delivered again rather than lost. Cleanup first installs ``SIG_IGN``, retrying
    if a pending deadline interrupts that installation, then clears and confirms both the
    delay and repeat interval - whether or not that installation succeeded - before restoring
    the previous handler. The previous handler must never be restored while the interval timer
    is armed: a leaked repeat alarm landing during trade encoding would be worse than the hang
    this bounds. When the timer cannot be confirmed cleared within ``PROBE_DISARM_ATTEMPTS``,
    the caller's handler is deliberately left unrestored - see :func:`_disarm_probe_deadline`.
    """
    try:
        previous = signal.signal(signal.SIGALRM, _raise_probe_deadline)
    except ValueError:
        yield
        return
    signal.setitimer(signal.ITIMER_REAL, seconds, PROBE_DEADLINE_RETRY_SECONDS)
    try:
        yield
    finally:
        _disarm_probe_deadline(previous)


def _bounded_cleanup_step(step: Callable[[], bool], description: str) -> bool:
    """Run one cleanup step until it reports success, within a fixed attempt budget.

    Cleanup runs inside a ``finally`` that must always terminate, so a step that will not
    succeed gives up and says so rather than being retried until it does - a livelock there
    would relocate the very hang this deadline exists to prevent. A pending deadline landing
    while the handler that raises it is still installed costs one attempt instead of escaping,
    and a timer API that raises ends the step immediately.
    """
    for _ in range(PROBE_DISARM_ATTEMPTS):
        try:
            if step():
                return True
        except _ProbeDeadlineExceeded:
            continue
        except (OSError, ValueError):
            LOGGER.warning("probe deadline cleanup could not %s", description, exc_info=True)
            return False
    LOGGER.warning("probe deadline cleanup could not %s within %d attempts", description, PROBE_DISARM_ATTEMPTS)
    return False


def _ignore_probe_alarm() -> bool:
    signal.signal(signal.SIGALRM, signal.SIG_IGN)
    return True


def _clear_probe_timer() -> bool:
    signal.setitimer(signal.ITIMER_REAL, 0.0, 0.0)
    return signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)


def _disarm_probe_deadline(previous: _SignalHandler) -> None:
    """Ignore, clear, confirm, and only then hand the caller's handler back.

    The three steps are independent and separately bounded. Ignoring the alarm is best effort
    and never a precondition: it only makes clearing quieter, so the clear runs from a
    ``finally`` even when ``SIG_IGN`` cannot be installed or the alarm keeps interrupting its
    own installation. Skipping the clear on those paths would leave the interval timer armed,
    which is exactly the #491 failure.

    Restoring is conditional on ``getitimer`` confirming ``(0.0, 0.0)``. An armed repeating
    timer plus a handler that raises is what kills the worker and discards a simulation that
    already succeeded; an unrestored handler only costs the caller its own SIGALRM
    disposition, which is why that is the side this errs on.
    """
    try:
        _bounded_cleanup_step(_ignore_probe_alarm, "ignore the probe alarm")
    finally:
        if _bounded_cleanup_step(_clear_probe_timer, "clear the probe interval timer"):
            _bounded_cleanup_step(lambda: _restore_probe_handler(previous), "restore the caller's SIGALRM handler")


def _restore_probe_handler(previous: _SignalHandler) -> bool:
    signal.signal(signal.SIGALRM, previous)
    return True


def probe_signals(source: str, params: Mapping[str, ConfigValue]) -> ProbeOutcome:
    """Digest a rule's behavior on the fixed probe frame, or explain why it cannot be used.

    Never raises: a rule that fails the probe - by raising, by returning a non-frame, by
    emitting no variation, or by not terminating - still runs and still seals artifacts, it
    just carries the weaker source-content identity grade.

    The deadline bounds *interruptible* Python-level execution, and is not a hard wall-clock
    guarantee. A rule looping in bytecode is interrupted within ``PROBE_DEADLINE_SECONDS``.
    Two cases are not, and stay bounded by the run-level ``SandboxLimits.wall_seconds``: a
    rule blocked inside a single long C-level numpy or pandas call, because CPython runs
    signal handlers only between bytecodes; and a rule that absorbs every alarm with a bare
    ``except:``, which catches ``BaseException`` and so cannot be defeated by anything raised
    in-process.
    """
    try:
        # The whole measurement sits under one deadline, including serialization. The disarm
        # absorbs an alarm racing it - the measurement is already complete by then, so the
        # digest stands - and the context manager's exit still sits inside this ``try``, so a
        # deadline the disarm cannot absorb degrades the probe rather than escaping.
        with _probe_deadline(PROBE_DEADLINE_SECONDS):
            strategy = load_strategy(source, dict(params))
            frames = [strategy.generate_signals(mechanism_probe_frame(), symbol) for symbol in PROBE_SYMBOLS]
            serialized = [_serialize_signals(frame) for frame in frames]
            varies = any(_varies(frame) for frame in frames if isinstance(frame, pd.DataFrame))
    except _ProbeDeadlineExceeded:
        return ProbeOutcome(digest=None, detail=f"probe exceeded its {PROBE_DEADLINE_SECONDS:g}s deadline")
    except SignalIdentityError as error:
        return ProbeOutcome(digest=None, detail=error.detail)
    # Deliberately broad: any rule failure degrades the identity grade, never the run.
    except Exception as error:
        return ProbeOutcome(digest=None, detail=f"probe raised {type(error).__name__}: {error}")
    if not varies:
        return ProbeOutcome(digest=None, detail="probe signals carry no variation to identify the rule by")
    payload = json.dumps(
        [{"symbol": symbol, "signals": rendered} for symbol, rendered in zip(PROBE_SYMBOLS, serialized, strict=True)],
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    return ProbeOutcome(digest=hashlib.sha256(payload).hexdigest(), detail=None)


__all__ = (
    "IDENTITY_PERIODS",
    "PROBE_DEADLINE_SECONDS",
    "PROBE_PERIODS",
    "PROBE_SYMBOLS",
    "ProbeOutcome",
    "SignalIdentityError",
    "executed_signals_digest",
    "identity_frame",
    "mechanism_probe_frame",
    "probe_signals",
    "signals_digest",
)
