from collections.abc import Iterable
from typing import Final

# Sealed runs published before the #389 fix carry the 10-column header; readers must
# accept both, and the forward board keeps writing V1 (an executed flag on forward OOS
# rows would be misleading — the forward book re-simulates its own portfolio).
TRADES_COLUMNS_V1: Final = (
    "entry_time",
    "exit_time",
    "ticker",
    "direction",
    "pnl_pct",
    "entry_price",
    "exit_price",
    "exit_reason",
    "bars_held",
    "confidence",
)
# portfolio_executed marks the capacity-limited confidence-priority book's executed subset (#389);
# rows with False were emitted by the strategy but skipped by the position cap.
TRADES_COLUMNS: Final = (*TRADES_COLUMNS_V1, "portfolio_executed")
RAW_TRADE_COLUMNS: Final = frozenset(
    {
        "entry_time",
        "exit_time",
        "ticker",
        "direction",
        "pnl_pct",
        "entry_price",
        "exit_price",
        "exit_reason",
        "hold_hours",
        "entry_confidence",
    }
)
EQUITY_COLUMNS: Final = ("time", "equity")
DAILY_RETURN_COLUMNS: Final = ("date", "daily_return")
MTM_DAILY_RETURN_COLUMNS: Final = ("date", "mtm_daily_return")
# The original 8-file artifact set. Every run sealed to date carries exactly these
# files, and its `artifact_tree_sha256` was computed over them.
ARTIFACT_NAMES_V1: Final = frozenset(
    {
        "submission.py",
        "run.resolved.yaml",
        "manifest.json",
        "trades.csv",
        "equity.csv",
        "daily_returns.csv",
        "metrics.json",
        "run.log",
    }
)
ARTIFACT_NAMES_V2: Final = ARTIFACT_NAMES_V1 | {"mtm_daily_returns.csv"}
# Versioned artifact-file grammar (#434 chunk A). A sealed run is admitted iff the
# set of files actually present in its directory equals one of these versions
# exactly; readers then recompute `artifact_tree_sha256` over the files actually
# present - which, on a match, equals the matched version - so each run's original
# seal is reproduced from its own file set. Adding a future N-file artifact set is
# a matter of appending a new frozenset here: pre-existing runs keep matching V1,
# so their seals stay reproducible and they remain readable/servable/exportable on
# the live hash-chained ledger. The seal primitive (`ledger_integrity`) already
# enumerates actual files, so only these readers needed generalizing.
ARTIFACT_GRAMMARS: Final[tuple[frozenset[str], ...]] = (ARTIFACT_NAMES_V1, ARTIFACT_NAMES_V2)
# Candidate surface for by-name artifact lookups. Readers still match the exact
# per-run grammar before returning a payload, so a V1 run never exposes the
# V2-only MTM file.
ARTIFACT_NAMES: Final = frozenset().union(*ARTIFACT_GRAMMARS)


class ArtifactGrammarError(Exception):
    """The set of present artifact files matches no known grammar version."""

    def __init__(self, present: Iterable[str]) -> None:
        self.present = frozenset(present)
        super().__init__(f"artifact file set {sorted(self.present)} matches no known grammar version")


def match_grammar(names: Iterable[str]) -> frozenset[str]:
    """Return the grammar version whose file set equals ``names`` exactly.

    Reads the live ``ARTIFACT_GRAMMARS`` so a version added to the registry (in
    production or by a test) is honoured immediately. Raises ``ArtifactGrammarError``
    when the present file set matches no known version.
    """
    present = frozenset(names)
    for grammar in ARTIFACT_GRAMMARS:
        if present == grammar:
            return grammar
    raise ArtifactGrammarError(present)


def max_artifact_count() -> int:
    """Largest admissible file count across all known grammar versions.

    Bounds directory scans before a set can be matched against a version.
    """
    return max(len(grammar) for grammar in ARTIFACT_GRAMMARS)


MAX_POSITIONS: Final = 4
POSITION_SIZE_PCT: Final = 0.05
INITIAL_CAPITAL: Final = 10_000.0
LEVERAGE: Final = 1.0
PRIORITY_COLUMN: Final = "entry_confidence"

ROUND_TRIP_FEES_PCT: Final = 0.12
