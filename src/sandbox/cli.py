"""Run a strategy in the local Linux sandbox."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from .artifact_io import ArtifactPublicationError
from .bar_contract import BarReadError
from .isolation import SandboxExecutionError
from .linux_isolator import SandboxUnavailableError
from .report_data import ReportArtifactError
from .service_engine import run_local
from .strategy_policy import SubmissionConfigError


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    run = subcommands.add_parser("run")
    run.add_argument("submission", type=Path)
    run.add_argument("run_config", type=Path)
    run.add_argument("--local", required=True, action="store_true")
    run.add_argument("--store-root", type=Path, required=True)
    run.add_argument("--end-date-seal", required=True)
    run.add_argument("--simcore-sha", required=True)
    args = parser.parse_args(argv)
    try:
        result = run_local(
            args.submission, args.run_config, args.store_root,
            end_date_seal=args.end_date_seal, simcore_sha=args.simcore_sha,
        )
    except (ArtifactPublicationError, BarReadError, OSError, ReportArtifactError,
            SandboxExecutionError, SandboxUnavailableError, SubmissionConfigError, ValidationError) as error:
        print(f"ark-sandbox: {error}", file=sys.stderr)
        return 2
    print(json.dumps({
        "run_id": result.run_id,
        "artifact_dir": str(result.run_directory.relative_to(args.store_root.resolve())),
        "on_ledger": result.on_ledger,
        "closed_trades": result.metrics.legacy.n_trades,
        "stamp": result.metrics.deflation.stamp.value,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
