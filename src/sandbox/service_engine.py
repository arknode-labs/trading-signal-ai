"""Load sealed local bars, run one submission and publish its report."""

from pathlib import Path

from .artifacts import PublishedRun, publish_run
from .bar_store import BarCache
from .report_publication import publish_report
from .runner import execute_resolved_submission
from .submission import resolve_submission


def run_local(
    strategy: Path,
    config: Path,
    store_root: Path,
    *,
    end_date_seal: str,
    simcore_sha: str,
) -> PublishedRun:
    cache = BarCache(store_root / "bars")
    submission = resolve_submission(
        strategy,
        config,
        bars_version=cache.manifest().bars_version,
        simcore_sha=simcore_sha,
        end_date_seal=end_date_seal,
    )
    cached = cache.load_submission_at(submission.config, submission.bars_version)
    bars = dict(cached.bars_by_symbol)
    result = execute_resolved_submission(submission, bars)
    published = publish_run(result, artifacts_root=store_root / "artifacts", bars_by_symbol=bars)
    publish_report(published.run_directory, reports_root=store_root / "reports")
    return published
