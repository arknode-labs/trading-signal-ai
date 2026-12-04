"""The concrete replay cuts bound to one frozen registration and one owed date.

A submission is checked once: it either seals or it does not, and a submitter who wants
another verdict submits again, which is a new run against a new draw. A *forward* registration
is different. Its rule is frozen, its date is owed until a ``DAY`` row records it, and the
board replays it at each of the five in-window firings - so with a fresh draw per firing the
same unchanged rule would get five independent chances at a probabilistic guard. The published
per-run miss rate for a sparse forward reader (``0.9 ** 16 ~ 19%`` at ``p = 0.1``) would become
``1 - 0.81 ** 5 ~ 65%`` per date, bought by nobody submitting anything.

**So the cuts are drawn once per registration, owed date and symbol, and every retry replays
those same points.** The first firing that reaches the sandbox draws them from the sealed frame
it is about to hand over and records them in the forward ledger, which is append-only and
hash-chained; a later firing reads that row and reuses it. A retry can still recover a
transient store or worker failure - what it cannot do is buy a different sample.

**The symbol is the unit because the evaluated set moves inside a date.** A feed leaves
quarantine at 08:00, a window gap heals, and a symbol the 07:30 firing never looked at becomes
evaluable with no draw to reuse. Refusing the date over that would spend a research day on an
ordinary feed event, so the newcomer gets its own first draw, appended in its own row naming
only the symbols that were unbound. That is not a redraw: a symbol already on the record is
never proposed again, not even to the same points, and the ledger reads an overlapping row as
corruption. When the set shrinks again the rows stay, so a symbol that comes back replays what
it was bound to rather than drawing a second time.

**A binding is concrete points, not a seed.** A seed reinterpreted against a different bar
population produces different cut points, which is a redraw wearing a hat: within one date the
mirror gains bars as periods close, so the population the guard sees at 09:30 is not the one it
saw at 07:30. The row therefore carries the points themselves, the size of the population they
were drawn from, and a digest of that population's index. Reuse on a *larger* frame whose first
``bar_count`` bars are the bound ones is the ordinary case and is allowed; anything else -
a shorter frame, a different index, a damaged row that would reduce K - is refused. Refusing
costs the date, which the next day's sweep re-owes; redrawing would cost the guard.

**The row carries the policy it was drawn under, so the setting is not retroactive.** How many
cuts a complete draw has is a configured maximum (``REPLAY_POINTS``, sixteen today), and the
count is a documented knob: raising it costs linear compute and buys detection rate. But the
ledger is append-only and hash-chained, and a row is *read* back long after it was written - so
validating an old row against the live setting would mean turning that knob makes every
existing row incomplete and the whole board unreadable, with no repair short of rewriting
recorded history. Each row therefore records its own maximum, the date's first binding freezes
it for that date, and every later symbol addition to that date recovers it. A new value reaches
dates that have no binding yet, and nothing else.

**What the binding does not do.** It fixes the sample, not the sample's power: cuts are drawn
from the population at first use, so bars that close later in the same window carry no cut of
their own. That is a small, stated consequence of immutability - two hours of bars against a
sealed window measured in months - and the alternative is exactly the redraw this exists to
prevent. It also says nothing about *submission* retries, which remain free and independent draws;
they are recorded and counted instead, in the causality rejection book
(``causality_rejections``). See ``signal_causality`` for that arithmetic.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Mapping
from datetime import date
from typing import Annotated, Any, Final, Protocol, Self, final

import numpy as np
from pydantic import Field, model_validator
from pydantic_core import PydanticCustomError

from .immutable_records import Frozen, SealedModel
from .signal_causality import replay_cuts

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


@final
class CausalityBindingError(Exception):
    """An established binding cannot be reused, and a fresh draw is not the answer."""

    detail: str

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)

    def __str__(self) -> str:
        return self.detail


LEGACY_BINDING_REPLAY_POINTS: Final = 16
"""The replay-point maximum every binding row written before the row recorded one was drawn under.

A fixed literal, deliberately not ``REPLAY_POINTS``. Rows that predate the recorded policy are
hash-chained history, and what makes them valid must not be a setting a later maintainer can
turn: aliasing this to the live constant is exactly the coupling that made raising the count
unreadable-history. Sixteen is what those rows were written under, and sixteen is what they
mean forever.
"""


def bound_cut_count(bar_count: int, replay_points: int) -> int:
    """How many cuts a population of ``bar_count`` bars must carry: K, or every proper prefix.

    ``replay_points`` is the policy the cuts were *drawn* under, read off the row, never the
    live setting. A row is complete or damaged by its own terms; a configuration change is not
    retroactive damage.
    """
    return min(replay_points, max(bar_count - 1, 0))


def population_digest(timestamps: Any) -> str:
    """Identify a bar population by its index, little-endian nanoseconds since the epoch.

    The digest is what makes "the same population, plus later bars" checkable at reuse: it is
    taken over the bound prefix alone, so a frame that grew at the tail still matches while one
    whose earlier bars were revised or re-based does not.
    """
    values = np.asarray(timestamps, dtype="datetime64[ns]").astype("<i8", copy=False)
    return hashlib.sha256(values.tobytes()).hexdigest()


class SymbolCausalityCuts(SealedModel):
    """One symbol's bound cuts, the population they were drawn from, and the policy they mean.

    ``replay_points`` is that policy: the replay-point maximum this draw was taken under, which
    is what "complete" is measured against. It is absent on rows written before the policy was
    recorded, and those rows mean ``LEGACY_BINDING_REPLAY_POINTS`` - a fixed literal, so that
    already-chained history stays readable no matter what the live setting becomes.
    """

    bar_count: int = Field(ge=0)
    index_sha256: Sha256
    cuts: tuple[int, ...]
    replay_points: int | None = Field(default=None, ge=1)

    @property
    def policy_replay_points(self) -> int:
        return LEGACY_BINDING_REPLAY_POINTS if self.replay_points is None else self.replay_points

    @model_validator(mode="after")
    def _complete_inside_the_bound_population(self) -> Self:
        """K is a property of the bound population, so a damaged row cannot quietly shrink it.

        The count, the range and the ordering are all checked here rather than at the sites
        that read the row, because this model is what a hand-edited ledger line and a worker
        request both have to get past. A row that has lost cuts is a weaker guard that still
        looks like a guard; there is no repair for it that is not a redraw, so it is refused.
        """
        if len(self.cuts) != bound_cut_count(self.bar_count, self.policy_replay_points):
            raise PydanticCustomError(
                "incomplete_cuts",
                "bound cuts must carry every replay point its population supports",
            )
        if any(cut < 1 or cut >= self.bar_count for cut in self.cuts):
            raise PydanticCustomError("cut_range", "a bound cut must be a proper prefix of its population")
        if any(later <= earlier for earlier, later in zip(self.cuts, self.cuts[1:], strict=False)):
            raise PydanticCustomError("cut_order", "bound cuts must be distinct and ascending")
        return self


class CausalityCutBinding(SealedModel):
    """Every symbol's cuts for one registration and one owed UTC date, under one policy."""

    day: date
    symbols: Frozen[str, SymbolCausalityCuts] = Field(min_length=1)

    @property
    def replay_points(self) -> int:
        return next(iter(self.symbols.values())).policy_replay_points

    @model_validator(mode="after")
    def _one_policy_for_the_date(self) -> Self:
        """A date is bound under one policy, so the symbols of one row cannot disagree about it.

        The date-wide half of that is a ledger question - a later row adding a symbol has to
        recover the policy the date was frozen at, and ``validate_transitions`` refuses a row
        that does not. This is the half a single row can answer for itself, which is also the
        half a worker request has to get past.
        """
        policies = {cuts.policy_replay_points for cuts in self.symbols.values()}
        if len(policies) > 1:
            raise PydanticCustomError(
                "binding_policy",
                "one date's bound cuts must all be drawn under one replay-point policy",
            )
        return self


class BarPopulation(SealedModel):
    """The sealed frame a symbol's cuts are about to be drawn from, or checked against."""

    bar_count: int = Field(ge=0)
    index_sha256: Sha256


class CausalityBinder(Protocol):
    """Establishes, or recovers, the cuts for the run a caller is about to execute."""

    def bind(self, populations: Mapping[str, BarPopulation]) -> Mapping[str, SymbolCausalityCuts]: ...


def draw_cuts(population: BarPopulation, rng: random.Random, replay_points: int) -> SymbolCausalityCuts:
    """The first, unpredictable draw for a population - the only draw it will ever get.

    ``replay_points`` is the date's policy, which the ledger resolves before this is called: a
    date already holding a binding keeps the maximum it was frozen at, so raising the live
    setting reaches new dates and never re-reads an established one.
    """
    return SymbolCausalityCuts(
        bar_count=population.bar_count,
        index_sha256=population.index_sha256,
        cuts=replay_cuts(population.bar_count, replay_points, rng),
        replay_points=replay_points,
    )


def bound_population(timestamps: Any) -> BarPopulation:
    """Describe the frame a symbol's cuts are drawn from: how many bars, and which ones."""
    values = np.asarray(timestamps, dtype="datetime64[ns]")
    return BarPopulation(bar_count=len(values), index_sha256=population_digest(values))


def reusable_cuts(binding: SymbolCausalityCuts, timestamps: Any, symbol: str) -> tuple[int, ...]:
    """The bound cuts, once this frame is shown to extend the population they were drawn from.

    Takes the whole frame's index rather than a caller-computed population, because the two
    questions - is this frame long enough, and are its first bars the bound ones - have to be
    asked of the same bytes. Raises rather than resampling: a frame that is not an extension of
    the bound population is an incompatibility nobody can resolve by drawing new points,
    because new points are exactly what the binding exists to withhold.
    """
    values = np.asarray(timestamps, dtype="datetime64[ns]")
    if len(values) < binding.bar_count:
        raise CausalityBindingError(
            f"{symbol}: bound causality cuts were drawn from {binding.bar_count} bars, and this frame has {len(values)}"
        )
    if population_digest(values[: binding.bar_count]) != binding.index_sha256:
        raise CausalityBindingError(
            f"{symbol}: this frame's first {binding.bar_count} bars are not the population "
            "the causality cuts were bound to"
        )
    return binding.cuts


__all__ = (
    "LEGACY_BINDING_REPLAY_POINTS",
    "BarPopulation",
    "CausalityBinder",
    "CausalityBindingError",
    "CausalityCutBinding",
    "SymbolCausalityCuts",
    "bound_cut_count",
    "bound_population",
    "draw_cuts",
    "population_digest",
    "reusable_cuts",
)
