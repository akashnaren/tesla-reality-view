"""Storage CLI: export a final render and verify Drive proof metadata.

    python -m pipeline.storage export --run-id NAME --final PATH
    python -m pipeline.storage prove --run-id NAME --metadata fake-drive.json
"""

import argparse
import json
import sys
from pathlib import Path

from pipeline.storage.drive_proof import DriveProofError, prove_run
from pipeline.storage.export import ExportError, export_run
from pipeline.storage.paths import PathEscape


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    export = sub.add_parser("export")
    export.add_argument("--run-id", required=True)
    export.add_argument("--final", required=True)
    export.add_argument("--filename")
    export.add_argument("--replace", action="store_true")
    export.add_argument("--work-root")
    prove = sub.add_parser("prove")
    prove.add_argument("--run-id", required=True)
    prove.add_argument("--metadata", required=True)
    prove.add_argument("--work-root")
    args = parser.parse_args(argv)
    root = Path(args.work_root) if args.work_root else None
    try:
        if args.action == "export":
            record = export_run(
                args.run_id,
                args.final,
                root=root,
                filename=args.filename,
                replace=args.replace,
            )
            print(json.dumps(record, indent=1))
            return 0
        if args.action == "prove":
            metadata = json.loads(Path(args.metadata).read_text())
            record = prove_run(args.run_id, metadata, root=root)
            print(json.dumps(record, indent=1))
            return 0
        raise SystemExit(f"unknown action {args.action}")
    except (ExportError, DriveProofError, PathEscape, OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
