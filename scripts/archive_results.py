"""Archive or verify experiment outputs with an embedded SHA-256 manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from code_watermarking.utils.artifacts import archive_experiment, verify_experiment_archive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path, help="Experiment directory to archive")
    mode.add_argument("--verify", type=Path, help="Existing archive to verify")
    parser.add_argument("--output", type=Path, help="New .zip path; required with --source")
    args = parser.parse_args()

    if args.source is not None:
        if args.output is None:
            parser.error("--output is required with --source")
        manifest = archive_experiment(args.source, args.output)
        print("Archive:", args.output.resolve())
    else:
        if args.output is not None:
            parser.error("--output cannot be used with --verify")
        manifest = verify_experiment_archive(args.verify)
        print("Verified:", args.verify.resolve())
    print(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
