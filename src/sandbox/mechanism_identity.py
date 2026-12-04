"""What "the same mechanism" means, and what produced a verdict.

Two accounting questions used to key on the wrong thing (#483):

* the **variant cap** asked "how many distinct mechanisms has this family tried?" but
  compared ``(strategy_sha256, bars_version, simcore_sha, resolved_config)``;
* the **DSR deflation universe** asked "how many distinct trials has this family burned?"
  but compared ``submission_hash``, which also folds in ``bars_version`` and ``simcore_sha``.

Both compared *source and infrastructure bytes*. A no-op edit to an unused default, or a
config key the run never binds, minted a fresh identity and deflated the family; so did an
engine upgrade that changed nothing about the strategy.

This module is the single definition of the replacement. It is pure: it composes digests
and never executes strategy source. The behavior digest it consumes comes from
:mod:`src.sandbox.signal_probe`, which runs inside the hermetic worker boundary.

Composition under ``IDENTITY_POLICY_VERSION``::

    rule_sha256       probe grade:  probe-signal digest (behavior on a fixed frame)
                                    + canonical params
                      source grade: sha256(strategy bytes) + canonical params
    execution_sha256  resolved-config fields that change how trades are booked
    mechanism_sha256  H(policy, evidence, rule_sha256, execution_sha256)   <- variant cap
    trial_sha256      H(policy, mechanism_sha256, *sorted(symbols))        <- DSR universe

Neither ``bars_version`` nor ``simcore_sha`` appears anywhere above. They are recorded as
provenance on the run manifest and on every terminal verdict stamp.

The full policy, including what each grade of evidence can and cannot establish, is in
``docs/design/2026-07-25-sandbox-mechanism-identity.md``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timedelta
from typing import Final, Literal, Self

from pydantic import Field, model_validator
from pydantic_core import PydanticCustomError

from .artifact_schema import (
    ArtifactModel,
    BehaviorEvidence,
    MechanismIdentity,
    RunId,
    RunManifest,
    Sha256,
    SymbolSignalDigest,
)
from .ledger_integrity import canonical_json
from .strategy_policy import ConfigValue
from .submission import ResolvedSubmissionConfig

# Bump on any change to what is hashed, to how it is hashed, or to the probe frame. A
# reader comparing two accounting decisions must be able to tell whether the rules differ.
IDENTITY_POLICY_VERSION: Final = "sandbox-mechanism-identity/v1"

# Resolved-config fields the mechanism identity deliberately ignores.
#
# ``symbols``  - a mechanism is the rule, not the tickers it was pointed at; the symbol set
#                re-enters at ``trial_sha256``, which is what the DSR universe keys on.
# ``family``   - the accounting bucket a submission was filed under, not what it does.
# ``params``   - reaches only the strategy, never the exit engine, so it is not an
#                execution semantic. It is folded into ``rule_sha256`` at *both* grades
#                instead, so two configs differing only in params never merge.
# ``report``   - selects report sections; it books no trades.
_EXCLUDED_FROM_EXECUTION_DIGEST: Final = frozenset({"symbols", "family", "params", "report"})

# The projection identifier for verdicts computed against the live chain exactly as
# recorded. Callers constructing corrected sidecar verdicts pass their versioned
# projection id instead.
AS_RECORDED_PROJECTION: Final = "as-recorded"


def _framed(*values: str) -> str:
    digest = hashlib.sha256()
    for value in values:
        encoded = value.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, byteorder="big"))
        digest.update(encoded)
    return digest.hexdigest()


def execution_semantics_digest(config: ResolvedSubmissionConfig) -> str:
    """Hash the resolved-config fields that change how a rule's signals become trades."""
    payload = config.model_dump(mode="json", exclude=set(_EXCLUDED_FROM_EXECUTION_DIGEST))
    return hashlib.sha256(canonical_json(payload)).hexdigest()


def source_content_digest(strategy_bytes: bytes, params: Mapping[str, ConfigValue]) -> str:
    """The fallback rule digest: strategy bytes plus params, with no behavior evidence.

    Used when the probe cannot support an identity claim. It is exactly as coarse as the
    pre-policy key, so it can split one mechanism into several - never merge several into
    one. Splitting over-counts trials, which is the conservative direction for both a
    deflation universe and a variant cap.
    """
    return _framed(
        "source-content",
        hashlib.sha256(strategy_bytes).hexdigest(),
        hashlib.sha256(canonical_json(dict(params))).hexdigest(),
    )


def probe_rule_digest(probe_sha256: str, params: Mapping[str, ConfigValue]) -> str:
    """The probe-grade rule digest: measured behavior plus the params that shaped it.

    The probe frame is fixed, and therefore bounded in scale: a parameter expressed in
    absolute units - a USD notional floor, a price level, a liquidation threshold - can
    bind on real bars while never binding on the probe. Keying on the probe digest alone
    would collapse such a sweep into one trial, and a merge is the one direction this
    policy must never take. Sweeping a parameter *is* selection pressure, so params are
    folded in here, exactly as :func:`source_content_digest` folds them in at the weaker
    grade. Both grades therefore cover the same ground and can only split.
    """
    return _framed(
        "probe-signals",
        probe_sha256,
        hashlib.sha256(canonical_json(dict(params))).hexdigest(),
    )


def mechanism_sha256(*, evidence: BehaviorEvidence, rule_sha256: str, execution_sha256: str) -> str:
    """The symbol-independent behavior key. One variant-cap slot per distinct value.

    ``evidence`` is hashed in so a probe-graded identity can never collide with a
    source-graded one: they are claims of different strength about different things, and
    silently unifying them would let a weak claim inherit a strong one's merge.
    """
    return _framed(IDENTITY_POLICY_VERSION, evidence.value, rule_sha256, execution_sha256)


def trial_sha256(*, mechanism: str, symbols: Iterable[str]) -> str:
    """The DSR trial key: one mechanism measured on one symbol set is one trial."""
    return _framed(IDENTITY_POLICY_VERSION, mechanism, *sorted(symbols))


def build_mechanism_identity(
    *,
    strategy_bytes: bytes,
    config: ResolvedSubmissionConfig,
    probe_sha256: str | None,
    probe_detail: str | None = None,
    executed_signals: Sequence[SymbolSignalDigest] = (),
) -> MechanismIdentity:
    """Compose a run's behavior identity from its sealed source, config, and probe result."""
    if probe_sha256 is None:
        evidence = BehaviorEvidence.SOURCE_CONTENT
        rule = source_content_digest(strategy_bytes, config.params)
        detail = probe_detail or "probe result unavailable"
    else:
        evidence = BehaviorEvidence.PROBE_SIGNALS
        rule = probe_rule_digest(probe_sha256, config.params)
        detail = None
    execution = execution_semantics_digest(config)
    mechanism = mechanism_sha256(evidence=evidence, rule_sha256=rule, execution_sha256=execution)
    return MechanismIdentity(
        policy_version=IDENTITY_POLICY_VERSION,
        evidence=evidence,
        rule_sha256=rule,
        execution_sha256=execution,
        mechanism_sha256=mechanism,
        trial_sha256=trial_sha256(mechanism=mechanism, symbols=config.symbols),
        probe_detail=detail,
        executed_signals=tuple(executed_signals),
    )


def trial_key(manifest: RunManifest | None, submission_hash: str) -> str:
    """The DSR trial key for a run, falling back to its content address when unstamped.

    Runs sealed before the identity policy carry no ``identity`` block, and reconstructing
    one needs deterministic replay in an explicit correction audit, not a read-path guess.
    The immutable as-recorded path therefore always keys those rows on ``submission_hash```;
    corrected projections carry reviewed historical identities separately. The two key spaces
    cannot collide, so the mix is safe: a pre-policy row never merges with a stamped one, it
    only fails to merge, which over-counts trials.
    """
    if manifest is None or manifest.identity is None:
        return submission_hash
    return manifest.identity.trial_sha256


def mechanism_key(manifest: RunManifest, resolved_config_identity: str) -> str:
    """The variant-cap key for a run, falling back to source+config when unstamped.

    The fallback drops ``bars_version`` and ``simcore_sha``, which the pre-policy variant
    key hashed in: re-running an unchanged strategy after an engine bump was counted as a
    fresh variant. ``resolved_config_identity`` is the canonical resolved config with
    ``symbols`` removed, as the verifier already computes it from the sealed artifact.
    """
    if manifest.identity is not None:
        return manifest.identity.mechanism_sha256
    return _framed("pre-policy-mechanism", manifest.strategy_sha256, resolved_config_identity)


# --------------------------------------------------------------------------------------
# Verdict-level provenance.
#
# The trial ledger stores run rows and per-run GREEN/YELLOW/RED stamps. It stores no
# terminal PASS/KILLED/BLOCKED record. These types supply that answer, and define the
# interface the append-only correction sidecar (#484) persists rather than re-derives.
# --------------------------------------------------------------------------------------


class VerdictProvenance(ArtifactModel):
    """What produced a terminal verdict. Provenance only - never an identity component."""

    identity_policy_version: str = Field(min_length=1)
    # Every distinct engine and bar-mirror version among the runs the verdict rests on.
    # Plural because a family's trials can legitimately span an upgrade; that is provenance
    # to record, not a reason to re-count them as fresh trials. Both are empty exactly when
    # a verdict rests on no run at all - a BLOCKED verdict, which records that the service
    # was unreachable and so has no engine or bar mirror to attribute.
    simcore_shas: tuple[str, ...] = ()
    bars_versions: tuple[str, ...] = ()
    # The "as recorded" anchor: the chain head the verdict was computed against.
    ledger_head_sha256: Sha256 | None = None
    # AS_RECORDED_PROJECTION for the live chain; a versioned correction-projection id when
    # a sidecar recomputed the verdict over superseded trial identities.
    projection: str = Field(min_length=1)


class TerminalVerdictStamp(ArtifactModel):
    """One durable terminal verdict, reproducible from committed artifacts.

    The sidecar chains these beside ``ledger.jsonl``; it never mutates the ledger. A
    retraction is a new stamp whose ``supersedes`` points at the stamp it voids, so both
    views survive: what was concluded then, and what is concluded now.
    """

    schema_version: Literal[1]
    family: str = Field(min_length=1)
    outcome: Literal["PASS", "KILLED", "BLOCKED", "RETRACTED"]
    decided_utc: datetime
    reasons: tuple[str, ...] = ()
    # The runs the verdict rests on, and the semantic trial set they collapse to.
    run_ids: tuple[RunId, ...] = ()
    mechanism_sha256s: tuple[Sha256, ...] = ()
    provenance: VerdictProvenance
    supersedes: Sha256 | None = None

    @model_validator(mode="after")
    def require_utc_and_retraction_target(self) -> Self:
        if self.decided_utc.utcoffset() != timedelta(0):
            raise PydanticCustomError("utc_required", "decided_utc must be UTC")
        if (self.outcome == "RETRACTED") != (self.supersedes is not None):
            raise PydanticCustomError(
                "retraction_target",
                "a RETRACTED stamp must name the stamp it supersedes, and only a RETRACTED stamp may",
            )
        return self


def verdict_provenance(
    manifests: Sequence[RunManifest],
    *,
    ledger_head_sha256: str | None,
    projection: str = AS_RECORDED_PROJECTION,
) -> VerdictProvenance:
    """Derive the provenance stamp for a verdict resting on ``manifests``.

    The single place the ``(simcore_sha, bars_version, identity policy)`` triple is read
    off sealed runs. Callers constructing either recorded or corrected verdict stamps pass
    their own ``projection`` and chain anchor rather than reimplementing this. An empty
    ``manifests`` is legitimate for a verdict that rests on no run (BLOCKED).
    """
    return VerdictProvenance(
        identity_policy_version=IDENTITY_POLICY_VERSION,
        simcore_shas=tuple(sorted({manifest.simcore_sha for manifest in manifests})),
        bars_versions=tuple(sorted({manifest.bars_version for manifest in manifests})),
        ledger_head_sha256=ledger_head_sha256,
        projection=projection,
    )


def stamp_sha256(stamp: TerminalVerdictStamp) -> str:
    """Content address of a verdict stamp; what a later retraction points at."""
    return hashlib.sha256(canonical_json(stamp.model_dump(mode="json"))).hexdigest()


__all__ = (
    "AS_RECORDED_PROJECTION",
    "IDENTITY_POLICY_VERSION",
    "TerminalVerdictStamp",
    "VerdictProvenance",
    "build_mechanism_identity",
    "execution_semantics_digest",
    "mechanism_key",
    "mechanism_sha256",
    "probe_rule_digest",
    "source_content_digest",
    "stamp_sha256",
    "trial_key",
    "trial_sha256",
    "verdict_provenance",
)
