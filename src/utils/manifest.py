"""The hand-off from training to the evaluate and deploy steps.

AI Runtime tasks cannot pass job task values, so the training run's identity
is written to a small JSON file in ``output.results_dir``.  When that
directory is a UC Volume, a downstream task in the same job — or a later
manual run — can find the model without being told a run ID.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

MANIFEST_NAME = "run_manifest.json"


def manifest_path(results_dir: str) -> str:
    return os.path.join(results_dir, MANIFEST_NAME)


def write_run_manifest(results_dir: str, **fields: Any) -> str:
    """Atomically write *fields* as the run manifest and return its path."""
    os.makedirs(results_dir, exist_ok=True)
    path = manifest_path(results_dir)
    partial = f"{path}.partial"
    with open(partial, "w") as f:
        json.dump(fields, f, indent=2, sort_keys=True)
    os.replace(partial, path)
    return path


def read_run_manifest(results_dir: str) -> Dict[str, Any]:
    """Read the manifest written by the last training run into *results_dir*."""
    path = manifest_path(results_dir)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"No run manifest at {path}. Train first, or pass --run_id / "
            f"--model_uri explicitly. For a multi-task job, output.results_dir "
            f"must be a UC Volume path so every task sees the same file."
        )
    with open(path) as f:
        return json.load(f)


class ManifestMismatch(RuntimeError):
    """The manifest was written by a different training run than expected."""


def check_manifest_run(manifest: Dict[str, Any], expected_run_name: Optional[str]) -> None:
    """Refuse a manifest written by some other pipeline's training run.

    ``output.results_dir`` comes from the config, and every bundle target uses
    the same config unless told otherwise, so dev and prod write their
    manifests to the same file.  Without this check a prod deploy that started
    after a dev training run finished would register and deploy dev's model.
    Failing is the safe outcome: the fix is to give each target its own
    ``results_dir``, or to pass ``--run_id`` explicitly.
    """
    if not expected_run_name:
        return

    actual = manifest.get("run_name")
    if actual != expected_run_name:
        raise ManifestMismatch(
            f"The run manifest was written by training run "
            f"{actual!r} (run_id {manifest.get('run_id')}), but this step expects "
            f"{expected_run_name!r}. Another pipeline shares this "
            f"output.results_dir. Give each target its own results_dir, or pass "
            f"--run_id explicitly."
        )
