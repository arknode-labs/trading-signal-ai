"""Truncation-invariance check: the executable counterpart of "a sealed stamp measures edge".

A causal rule's signal at bar T depends only on bars at or before T. Equivalently, the
signals it emits on any *prefix* of its bars equal the signals it emits on the full frame,
restricted to that prefix. A rule that reads forward - ``close.shift(-1)``, ``iloc[i + 1]``,
a full-sample mean used as a threshold, a signal suppressed on the frame's last bar - is not
invariant under truncation, and this module is what turns that definition into a run
failure. Before it existed, ``close.shift(-1) > close`` passed the policy, ran, and sealed
GREEN at Sharpe 5.27 (lane A1 audit, 2026-09-05, target 1); nothing downstream - identity,
DSR, the stamp, the forward board, the family verifier - looks at causality, so this is the
one place it is checked.

**Mechanism.** After the worker has the rule's signals on the sealed frame, it replays the
rule on ``REPLAY_POINTS`` prefixes of that frame and compares each replay against the sealed
signals at or before the prefix's last bar. Any disagreement fails the run: the simulation
never starts, nothing seals, nothing reaches the ledger. Failing rather than degrading the
stamp is deliberate. The ledger is append-only and every sealed run is a family trial, so a
sealed cheat would sit on the record forever, counted in the family's deflation and carrying
a mechanism identity; the pinned fail-closed precedents (a policy violation, a containment
failure, a timed-out rule) all refuse to seal, and this is the same class of defect.

**Every replay is a fresh rule.** ``fresh_rule`` must rebuild the submission from its source
- a new module namespace, a new class object, a new instance - and this module never reuses
the object that produced the sealed signals. Reusing it would leave the check open to the
mechanism it exists to catch: the policy tracks dataframe and array values, not plain
floats, so a rule may memorise the whole frame into a list on a class attribute, a module
global or an instance attribute on its first call and answer every replay out of that memo.
Such a rule emits exactly ``close[T + 1] > close[T]`` and is invariant on every cut, because
the memo, not the prefix, is what it reads. A fresh instance alone does not close this - the
class object and the module namespace outlive it - which is why the unit of freshness is the
module exec.

**What it catches, precisely.** Any rule whose signals, computed by a fresh module exec over
a prefix of the sealed frame, differ from the sealed signals restricted to that prefix. That
is broader than any syntactic rule - it sees ``shift(-n)``, positional indexing, a
full-sample statistic used as a threshold, an end-relative signal, and a forward read
assembled out of allowed frame properties alike - but it is not "every lookahead mechanism":
what it catches is that one definition, with the blind spots below.

**Invariance is not dependence: a rule need not read the frame at all.** The definition asks
whether the signals on a prefix match the sealed signals restricted to it, never whether the
frame is what produced them. A submission carrying frozen literal timestamps and returning
``out.loc[out["timestamp"] <= df.index[-1]]`` is invariant on every cut by construction -
each replay returns the same table truncated to the prefix - so this check passes it while it
is pure hindsight. That is not a sampling gap that a higher ``REPLAY_POINTS`` would narrow:
under this definition a lookup table is causal. Nothing here enforces against it, by
decision; the guard's claim is truncation invariance and this is one of the things that
claim does not cover.

**Replay points.** ``REPLAY_POINTS`` prefix lengths are drawn uniformly without replacement
from ``[1, bars - 1]`` by a system CSPRNG, per symbol, per run. They must be unpredictable:
the rule sees ``len(df)`` and its index, and the submitter knows the sealed window, so a
rule that knew the cut positions could be causal on exactly the bars before each cut and
read forward everywhere else. Deterministic or evenly spaced cuts would be a guard with a
published bypass. Because the cuts are random, a check that a rule cannot game is also a
check whose outcome is probabilistic for a rule that only reads forward *sometimes*: a
forward read that changes the emitted signal on a fraction ``p`` of bars is missed with
probability about ``(1 - p) ** REPLAY_POINTS``. For the audited cheat ``p`` measured 0.503
over every one of 2,162 possible cuts on BTC-USD 1d, so sixteen points miss it about 1.4
times in 100,000 runs. A rule that reads forward on one bar in ten is missed about 19% of
the time per run, and one that reads forward on a single bar is almost never caught - and
also almost never profits. That is the stated blind spot, and it is why ``REPLAY_POINTS`` is
a fixed count rather than a deadline: a rule that is deliberately slow must not be able to
shrink the sample. A rule too slow to finish its replays inside the run's wall clock fails
the run, which is fail-closed.

**The per-run rate is not the rate that matters: retries are free, but no longer invisible.**
Failing closed means failing *before anything seals* - no artifacts, no ledger row, no family
trial, no deflation budget spent - so a rejected attempt costs the submitter only the run.
Retries stay free and independent: nothing here counts a rejection against a retry budget or
binds a submission's cuts. What changed is that they are no longer invisible. The service
engine records every on-ledger refusal in the causality rejection book beside the trial ledger,
keyed by family and submission hash, and counts each repeat
(:mod:`src.sandbox.causality_rejections`), so a sealed run that followed refusals of the same
submission shows them. The arithmetic below is what that record is there to expose. A sparse
forward reader with ``p = 0.1`` seals on any one attempt with probability ``0.9 ** 16 ~ 0.19``
and is caught with probability ``0.81``. Repeat that at no cost and the probability it has sealed within ``N``
attempts is ``1 - 0.81 ** N`` - 19% at one, 65% at five, 88% at ten - and the expected number
of attempts before one seals is about ``1 / 0.19 ~ 5``. So 19% is the rate for an
*accidental* leak, which is submitted once; for a submitter who resubmits, the effective rate
approaches certainty. Raising ``REPLAY_POINTS`` moves the per-attempt number, not this one.

**That arithmetic is about a submitter choosing to submit again, and it does not extend to
the forward board's retries.** A registration's rule is frozen and its date is owed until a
DAY row records it, so the board replays the same rule against the same date at each of the
five in-window firings - five attempts nobody asked for. Those replays are *not* independent
draws: the cuts are bound to the registration, the owed date and the symbol before that
symbol's first evaluation of the date and recorded in the forward ledger, and every retry of
that date replays those same points (``causality_binding``). A frozen rule's per-date rate is
therefore the per-attempt rate above, not ``1 - 0.81 ** 5``. A symbol that becomes evaluable
part-way through the date is bound then rather than costing the date, which is a first draw
for that symbol and not a second one for any other. The distinction is the whole point: a
retry may recover a transient store or worker failure, and it may not buy a different sample.

**Cost.** Each replay loads the rule and evaluates a prefix of the input.

**Tolerance.** Timestamps, tickers and directions must match exactly. Numeric columns
(confidence, entry price) are compared with ``numpy.isclose`` at ``NUMERIC_RTOL`` and
``NUMERIC_ATOL``. A causal rule's arithmetic on a prefix repeats the same left-to-right
operations as on the full frame, so its values are ordinarily bit-identical; the tolerance
exists only to absorb platform-level reordering inside vectorised kernels and is orders of
magnitude below any economically meaningful difference. It does not admit any lookahead:
a forward read changes *which* signals exist, not the last digits of a confidence.

**What a rule must accept.** Any prefix of its bars, including one shorter than its warm-up,
and a rebuild from source between calls. A rule that raises on a short prefix is reported as
a causality failure, not skipped: skipping would let a rule opt out of the check by raising
whenever ``len(df)`` is not the length it expects. Warm-up belongs in NaN-aware arithmetic
(``rolling``, ``pct_change``), not in positional indexing that assumes a minimum length, and
nothing a rule remembers between calls may change what it emits.

**The remaining state channels.** A fresh module exec resets everything the submission's
namespace owns; it does not reset objects handed *into* that namespace or state outside the
process. Three such objects existed, all found by review and all reproduced end to end
before they were closed, and none was a hypothetical: each one sealed the audited
``close[T + 1] > close[T]`` cheat through the real worker.

* The ``params`` dict. ``StrategyBase`` keeps the dict it is given and the worker passed one
  dict to the sealed load and to every replay, so ``self.params["memo"] = ...`` survived the
  rebuild. Closed by deep-copying ``params`` in ``load_strategy``.
* The ``StrategyBase`` class object itself. The submission imports it, and one process-wide
  class was bound into every namespace, so ``StrategyBase.memo = ...`` outlived the exec and
  answered all sixteen replays (caught by 0 of 239 possible cuts). Closed at the same seam:
  ``load_strategy`` imports a per-load throwaway subclass, so the write dies with the load.
* The imported ``math``, ``numpy`` and ``pandas`` modules. The importer hands every exec the
  real, ``sys.modules``-cached module, and the policy admitted a handful of names on them as
  scalar constants without looking at whether the access was a read or a write, so
  ``np.inf = memo`` parked the frame on a process-wide object (again caught by 0 of 239
  cuts). This one the seam cannot close - those modules are shared *by construction*, and
  rebuilding numpy per load is not a thing to do - so it is closed in the policy instead:
  ``_validate_attribute_target`` refuses an attribute store or delete whose receiver is an
  imported module, whatever name is being written. Reads are untouched.

The first two were the same shape - a shared object reached through the load seam - so the
rule now stated is that seam's contract, not a list: **no object a submission can name may
outlive its module exec.** For those, the seam is what enforces it and the policy's refusal
is defence in depth plus a clear load-time error. For the third the order is reversed: the
policy's refusal is the enforcement, because the seam has nothing to rebuild. Three
syntactic refusals in total, and only three, because a rule that refuses what this check
accepts is the wrong shape: an attribute store or delete on the imported ``StrategyBase``
(following ``Base = StrategyBase``, or the refusal would be one rename wide), the same on an
imported module, and ``mro``, the one non-dunder route from a class back to the real base
behind the per-load one. Objects a submission builds in its own namespace are not policed -
they are rebuilt by every exec, so a rule using one is causal and passes.

What the policy and the isolator leave is genuinely narrow rather than provably empty: the
restricted builtins carry no ``open``, no ``eval``/``exec``/``compile``, no
``getattr``/``setattr``/``globals``, imports are limited to ``math``, ``numpy`` and
``pandas``, a module attribute may only be read as one of a few named constants or called
as an allowed capability and may never be written, and the Bubblewrap mount gives the worker
no writable path but its artifact directory, which the rule cannot name. That is a property
of the policy, the load seam and the isolator, not of this module, and it is an argument
rather than a proof - three rounds of review found one shared object each. Any future object
shared between loads, and any relaxation that hands submissions a writable channel, reopens
exactly the memo bypass. Non-determinism is not a way out - a rule whose output varies
between calls disagrees with its own sealed signals and fails the check.

This module executes submitted strategy code. Call it only from inside the hermetic worker
boundary (:mod:`src.sandbox.worker`), never from the service process.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from typing import Final, Protocol, final

import numpy as np
import pandas as pd  # canonical StrategyBase boundary; # PANDAS_OK
from typing_extensions import override

REPLAY_POINTS: Final = 16
NUMERIC_RTOL: Final = 1e-9
NUMERIC_ATOL: Final = 1e-12
_TIMESTAMP: Final = "timestamp"


class _SignalRule(Protocol):
    def generate_signals(self, df: pd.DataFrame, ticker: str) -> object: ...


MAX_DETAIL_BYTES: Final = 8 * 1024
"""How much of a refusal message survives, in UTF-8 bytes.

Deliberately a small fraction of the isolator's stderr tail (``isolation.MAX_STDERR_BYTES``,
64 KiB) rather than equal to it: the tail has to hold the traceback frames above the exception
line as well, and the whole point is that the *last* line is complete. Not imported from there,
because the guard runs inside the sandbox and does not depend on the isolator - the relationship
is pinned by an end-to-end regression instead.
"""

_TRUNCATION_MARK: Final = " ... (truncated)"


def one_line(detail: str) -> str:
    """``detail`` with anything that would break it across lines escaped instead.

    Parts of these messages come from the submission: a column label lands in them verbatim.
    A label carrying a newline splits the worker's final exception line in two, and the forward
    board reads that line's *shape* to decide whether a failure is the guard refusing the rule
    (``worker_protocol.is_causality_refusal``). A rule could therefore choose to be refused
    without earning the permanent ``INTEGRITY_FAILURE`` row that says so, and read healthy on
    the board while never accruing - so the break is removed where the message is built, not
    guessed at where it is read. Escaped rather than collapsed, so the label is still legible
    for what it was.

    Length is the same lever with a different handle. The isolator carries back only the
    *tail* of the worker's stderr, so a message longer than that tail starts inside it and the
    last line is again a fragment - a 70,000-character column label bought the same escape a
    newline did. Bounded here in UTF-8 bytes, which is what the tail is measured in, and far
    enough under it that the traceback above the exception line fits too.
    """
    escaped = "".join(
        character if character.isprintable() or character == " " else character.encode("unicode_escape").decode("ascii")
        for character in detail
    )
    encoded = escaped.encode("utf-8")
    if len(encoded) <= MAX_DETAIL_BYTES:
        return escaped
    kept = encoded[: MAX_DETAIL_BYTES - len(_TRUNCATION_MARK)].decode("utf-8", errors="ignore")
    return f"{kept}{_TRUNCATION_MARK}"


@final
class SignalCausalityError(Exception):
    """The rule's signals depend on bars after the signal bar, or cannot be checked."""

    detail: str

    def __init__(self, detail: str) -> None:
        self.detail = one_line(detail)
        super().__init__(self.detail)

    @override
    def __str__(self) -> str:
        return self.detail


def replay_cuts(bar_count: int, count: int, rng: random.Random) -> tuple[int, ...]:
    """``count`` distinct prefix lengths in ``[1, bar_count - 1]``, uniform without replacement.

    Fewer when the frame is too short to supply them; empty for a frame of fewer than two
    bars, which has no proper prefix to replay.
    """
    if bar_count < 2:
        return ()
    population = range(1, bar_count)
    return tuple(sorted(rng.sample(population, min(count, len(population)))))


def check_signal_causality(
    fresh_rule: Callable[[], _SignalRule],
    frame: pd.DataFrame,
    symbol: str,
    signals: object,
    *,
    cuts: Sequence[int],
) -> None:
    """Fail unless ``signals`` (the rule's output on ``frame``) is invariant under truncation.

    ``fresh_rule`` must rebuild the submission from its source on every call - a new module
    namespace, a new class object, a new instance - so that nothing the rule remembered while
    producing ``signals`` can answer a replay; see the module docstring. ``cuts`` are prefix
    lengths; each replays a fresh rule on ``frame.iloc[:cut]`` and compares against the sealed
    ``signals`` at or before that prefix's last bar. Raises :class:`SignalCausalityError` on
    the first disagreement, on a replay that raises or cannot be rebuilt, or on signals that
    cannot be canonicalised for comparison.
    """
    sealed = _canonical(signals, symbol, "the sealed frame")
    for cut in cuts:
        prefix = frame.iloc[:cut].copy()
        boundary = prefix.index[-1]
        try:
            rule = fresh_rule()
        except Exception as error:
            raise SignalCausalityError(
                f"{symbol}: the rule could not be rebuilt for a {cut}-bar replay "
                f"({type(error).__name__}); a rule must load the same way every time"
            ) from error
        try:
            replayed = rule.generate_signals(prefix, symbol)
        except Exception as error:
            raise SignalCausalityError(
                f"{symbol}: generate_signals raised {type(error).__name__} on a {cut}-bar prefix ending "
                f"{boundary.isoformat()}; a causal rule must accept any prefix of its bars"
            ) from error
        actual = _canonical(replayed, symbol, f"a {cut}-bar prefix")
        expected = sealed.loc[sealed[_TIMESTAMP] <= boundary].reset_index(drop=True)
        reason = _difference(expected, actual)
        if reason is not None:
            raise SignalCausalityError(
                f"{symbol}: signals are not causal - on a {cut}-bar prefix ending {boundary.isoformat()} the rule "
                f"emitted {len(actual)} signals where the sealed run had {len(expected)} at or before that bar "
                f"({reason}); a signal at bar T may depend only on bars at or before T"
            )


def _canonical(signals: object, symbol: str, origin: str) -> pd.DataFrame:
    if not isinstance(signals, pd.DataFrame):
        raise SignalCausalityError(f"{symbol}: generate_signals must return a DataFrame, got {type(signals).__name__}")
    if signals.empty:
        return pd.DataFrame({_TIMESTAMP: pd.Series(dtype="datetime64[ns, UTC]")})
    if _TIMESTAMP not in signals.columns:
        raise SignalCausalityError(f"{symbol}: signals from {origin} carry no timestamp column")
    frame = signals.reset_index(drop=True)
    try:
        timestamps = pd.to_datetime(frame[_TIMESTAMP], utc=True)
    except (TypeError, ValueError) as error:
        raise SignalCausalityError(f"{symbol}: signals from {origin} have non-datetime timestamps") from error
    try:
        frame = frame.assign(**{_TIMESTAMP: timestamps})
        # Ordered by the label's text but indexed by the label itself: a submission may hand
        # back a frame whose columns are not all strings, and str() names would not select.
        ordered = [_TIMESTAMP, *sorted((column for column in frame.columns if column != _TIMESTAMP), key=str)]
        frame = frame.loc[:, ordered]
        sort_keys = [column for column in ordered if not pd.api.types.is_numeric_dtype(frame[column])]
        return frame.sort_values(sort_keys, kind="mergesort").reset_index(drop=True)
    except Exception as error:
        # The frame's shape is the submission's to choose, and any shape this cannot compare
        # is a causality failure with the module's own message rather than a raw traceback
        # out of the worker: unorderable object cells, duplicate labels, a column that will
        # not select. Still fail-closed either way; this is the typed contract.
        raise SignalCausalityError(
            f"{symbol}: signals from {origin} could not be compared ({type(error).__name__})"
        ) from error


def _difference(expected: pd.DataFrame, actual: pd.DataFrame) -> str | None:
    if len(expected) != len(actual):
        return "signal count differs"
    if expected.empty:
        # No signals is no signals: an empty frame's columns (or lack of them) carry nothing.
        return None
    if list(expected.columns) != list(actual.columns):
        return f"signal columns differ: {list(expected.columns)} versus {list(actual.columns)}"
    for column in expected.columns:
        left = expected[column]
        right = actual[column]
        if column == _TIMESTAMP:
            if not left.equals(right):
                return "signal timestamps differ"
            continue
        if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
            close = np.isclose(
                left.to_numpy(dtype="float64"),
                right.to_numpy(dtype="float64"),
                rtol=NUMERIC_RTOL,
                atol=NUMERIC_ATOL,
                equal_nan=True,
            )
            if not bool(np.all(close)):
                return f"column {column} differs"
            continue
        same = (left.to_numpy(dtype="object") == right.to_numpy(dtype="object")) | (
            left.isna().to_numpy() & right.isna().to_numpy()
        )
        if not bool(np.all(same)):
            return f"column {column} differs"
    return None


__all__ = (
    "NUMERIC_ATOL",
    "NUMERIC_RTOL",
    "REPLAY_POINTS",
    "SignalCausalityError",
    "check_signal_causality",
    "one_line",
    "replay_cuts",
)
