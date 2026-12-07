"""Snapshot a Hugging Face Hub model into a Unity Catalog Volume, once.

Usage:
    python jobs/download_model.py --repo_id facebook/detr-resnet-50 \
        --target_dir /Volumes/main/cv/models/detr-resnet-50 \
        --token_secret hf/token

Then point ``model.model_name`` at the target directory.  Training reads the
weights from the Volume: no download per run and per node, no Hub token at
training time, and a pinned copy that cannot change underneath a retrain.
Re-running is a no-op once a snapshot has completed; an interrupted one is
redone.  Needs no GPU: run it on serverless CPU or from a notebook.

Use ``--revision`` to pin a commit or tag.  Gated or private models need a
token whose account has access: store it as a Databricks secret and pass its
``scope/key``.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Support running this file straight from a checkout (see jobs/train.py).
try:
    _this_file = Path(__file__).resolve()
except NameError:  # Databricks spark_python_task exec() context
    _this_file = Path(sys.argv[0]).resolve() if sys.argv else Path(os.getcwd())

_PROJECT_ROOT = _this_file.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Snapshot a Hub model into a UC Volume")
    parser.add_argument("--repo_id", required=True, help="Hub repo, org/name")
    parser.add_argument("--target_dir", required=True,
                        help="Destination, e.g. /Volumes/<catalog>/<schema>/<volume>/models/<name>")
    parser.add_argument("--revision", default=None, help="Commit, branch or tag to pin (default: main)")
    parser.add_argument("--token_secret", default=None,
                        help="Databricks secret holding a Hub token, as scope/key (gated or private repos)")
    args = parser.parse_args(argv)

    from src.utils.hub import configure_hub_access, is_hub_repo_id, snapshot_to_volume

    if not is_hub_repo_id(args.repo_id):
        parser.error(f"--repo_id must be a Hub id like org/name, got {args.repo_id!r}")

    configure_hub_access(argparse.Namespace(token_secret=args.token_secret))
    path = snapshot_to_volume(args.repo_id, args.target_dir, revision=args.revision)
    print(f"Set model.model_name: {path}")
    return 0


if __name__ == "__main__":
    # Exit only on failure. A bare sys.exit(0) is reported as a failed task
    # when this file is exec'd as a Databricks Python task.
    _status = main()
    if _status:
        sys.exit(_status)
