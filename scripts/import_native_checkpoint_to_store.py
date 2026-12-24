"""Import an existing ADGI native checkpoint into a durable CheckpointStore."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Direct ``python scripts/...`` execution places scripts/, not the project root,
# on sys.path. Keep the CLI usable from a clean source checkout without requiring
# an editable install; installed-package invocation continues to work unchanged.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from adgi.checkpoint_store import CheckpointStore
from adgi.native_checkpoint_import import import_native_checkpoint_file_to_store


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="existing ADGI native .pt checkpoint")
    parser.add_argument("--store", required=True, help="CheckpointStore root directory")
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--lease-seconds", type=float, default=300.0)
    parser.add_argument("--idempotency-key", default="legacy-checkpoint-import-v1")
    args = parser.parse_args(argv)
    result = import_native_checkpoint_file_to_store(
        CheckpointStore(args.store), args.session_id, args.owner, args.checkpoint,
        lease_seconds=args.lease_seconds, idempotency_key=args.idempotency_key,
    )
    print(json.dumps(result, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
