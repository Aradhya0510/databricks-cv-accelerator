"""Repo-wide invariants that nothing else checks.

Notebooks and Streamlit pages are never imported by the rest of the suite, so
a syntax error in them ships silently. These are cheap and catch that.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


def _repo_python_files():
    """Python files that are part of the repo: tracked, or new but not ignored.

    Globbing the directory instead also picked up generated trees inside the
    checkout -- MLflow's ``mlruns/``, virtualenvs, build output -- whose
    contents are not the repo's code.
    """
    import subprocess

    try:
        out = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", "*.py"],
            cwd=REPO, capture_output=True, text=True, check=True,
        ).stdout
        paths = [REPO / line for line in out.splitlines() if line]
    except (OSError, subprocess.CalledProcessError):
        skip = {".git", ".github", "build", "dist", "mlruns", ".venv", "venv"}
        paths = [p for p in REPO.rglob("*.py") if not skip & set(p.relative_to(REPO).parts)]

    return sorted(
        p for p in paths
        if p.is_file() and ".github" not in p.relative_to(REPO).parts
    )


PYTHON_FILES = _repo_python_files()


def test_there_are_python_files_to_check():
    assert len(PYTHON_FILES) > 10


@pytest.mark.parametrize(
    "path", PYTHON_FILES, ids=lambda p: str(p.relative_to(REPO)),
)
def test_file_parses(path):
    """Every Python file in the repo must be syntactically valid."""
    ast.parse(path.read_text(), filename=str(path))


JOB_FILES = sorted((REPO / "jobs").glob("*.py"))


@pytest.mark.parametrize("path", JOB_FILES, ids=lambda p: p.name)
def test_job_entry_points_have_no_import_side_effects(path):
    """Importing a job module must not spawn processes or hit the network.

    The entry points used to shell out to pip at module scope, before
    argparse and once per process under any multi-process launch.
    """
    tree = ast.parse(path.read_text(), filename=str(path))

    for node in tree.body:
        # Skip definitions: what happens inside main() runs on invocation,
        # not on import, and calling the installer from there is the fix.
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue

        dumped = ast.dump(node)
        for call in ("check_call", "run_torchrun", "subprocess"):
            assert call not in dumped, (
                f"{path.name} runs a subprocess at import time"
            )


@pytest.mark.parametrize("path", JOB_FILES, ids=lambda p: p.name)
def test_job_entry_points_do_not_add_src_to_the_path(path):
    """Adding both the root and src/ makes one module importable under two names.

    ``import config`` and ``import src.config`` would then resolve to two
    different module objects, each with its own registry state.
    """
    source = path.read_text()
    assert '"src"' not in source and "'src'" not in source, (
        f"{path.name} appears to add src/ to sys.path"
    )
