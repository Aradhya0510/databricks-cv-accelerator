"""Access to the Hugging Face Hub from Databricks.

Three things the Hub needs that the rest of the code should not have to know
about:

**Authentication.**  Gated models (Llama, Gemma, Mistral and many more) and
private repos need a token.  ``hub.token_secret`` names a Databricks secret as
``scope/key``; :func:`configure_hub_access` reads it once through the
Databricks SDK -- which authenticates the same way in a notebook, an AI Runtime
task and a serverless job -- and exports it as ``HF_TOKEN``, where
``transformers``, ``datasets`` and ``huggingface_hub`` all pick it up.  A token
already in the environment is left alone, so local runs keep working.

**Legible failures.**  A gated or missing repo surfaces from
``from_pretrained`` as an ``OSError`` deep inside transformers.
:func:`explain_hub_errors` turns that into a message naming the fix.

**Snapshots and publishing.**  :func:`snapshot_to_volume` copies a model into
a UC Volume once, so training reads it from there instead of downloading it on
every run and every node; :func:`push_folder_to_hub` optionally publishes a
trained model back.
"""

from __future__ import annotations

import base64
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

# Where transformers, datasets and huggingface_hub look for a token.
TOKEN_ENV_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")


def hub_token() -> Optional[str]:
    """The Hub token in the environment, if any."""
    for var in TOKEN_ENV_VARS:
        if os.environ.get(var):
            return os.environ[var]
    return None


def parse_secret_ref(ref: str) -> tuple[str, str]:
    """Split a ``scope/key`` secret reference."""
    scope, sep, key = ref.partition("/")
    if not sep or not scope or not key or "/" in key:
        raise ValueError(
            f"hub.token_secret must be 'scope/key', got {ref!r}. Create it with "
            f"`databricks secrets put-secret <scope> <key>`."
        )
    return scope, key


def read_databricks_secret(ref: str) -> str:
    """Read a ``scope/key`` Databricks secret through the SDK."""
    scope, key = parse_secret_ref(ref)
    try:
        from databricks.sdk import WorkspaceClient
    except ImportError as exc:
        raise RuntimeError(
            f"Reading the Hub token from secret {ref!r} needs databricks-sdk, "
            f"which is not installed. Install it, or set HF_TOKEN directly."
        ) from exc

    try:
        response = WorkspaceClient().secrets.get_secret(scope=scope, key=key)
    except Exception as exc:  # noqa: BLE001 - re-raised with the fix spelled out
        raise RuntimeError(
            f"Could not read the Hub token from Databricks secret {ref!r}: {exc}. "
            f"Check the scope and key exist and that this job's identity can "
            f"READ the scope."
        ) from exc

    # The API returns the value base64-encoded.
    return base64.b64decode(response.value).decode().strip()


def configure_hub_access(hub_config) -> bool:
    """Export a Hub token for this process, if one is configured.

    Call before anything touches the Hub.  Child processes started afterwards
    -- torchrun workers, @distributed ranks -- inherit it, so the secret is
    read once per node rather than once per GPU.

    Args:
        hub_config: The pipeline config's ``hub`` section, or ``None``.

    Returns:
        True when a token is available afterwards.
    """
    if hub_token():
        return True

    ref = getattr(hub_config, "token_secret", None) if hub_config is not None else None
    if not ref:
        return False

    os.environ["HF_TOKEN"] = read_databricks_secret(ref)
    print(f"Hugging Face Hub token loaded from Databricks secret {ref!r}")
    return True


def _is_access_error(exc: BaseException) -> bool:
    try:
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

        if isinstance(exc, (GatedRepoError, RepositoryNotFoundError)):
            return True
    except ImportError:
        pass

    message = str(exc).lower()
    return any(marker in message for marker in (
        "gated repo",
        "is not a valid model identifier",
        "401 client error",
        "403 client error",
        "repository not found",
    ))


@contextmanager
def explain_hub_errors(repo_id: str) -> Iterator[None]:
    """Re-raise Hub access failures with the fix in the message."""
    try:
        yield
    except OSError as exc:
        if not _is_access_error(exc):
            raise
        has_token = hub_token() is not None
        hint = (
            "A token is set, so it may lack access: accept the model's licence "
            "on its Hugging Face page with the account the token belongs to."
            if has_token else
            "No Hugging Face token is set. Gated and private repos need one: "
            "store it as a Databricks secret and set hub.token_secret: "
            "<scope>/<key> in the config (or export HF_TOKEN)."
        )
        raise RuntimeError(f"Could not load {repo_id!r} from the Hugging Face Hub. {hint}") from exc


def is_hub_repo_id(name: str) -> bool:
    """True for ``org/name`` Hub ids, False for local or Volume paths."""
    if not name or name.startswith(("/", ".", "~")) or os.path.exists(name):
        return False
    return name.count("/") == 1


# ---------------------------------------------------------------------------
# Snapshots and publishing
# ---------------------------------------------------------------------------

_SNAPSHOT_MARKER = ".hub_snapshot_complete"


def snapshot_to_volume(
    repo_id: str,
    target_dir: str,
    *,
    revision: Optional[str] = None,
    repo_type: str = "model",
) -> str:
    """Download *repo_id* into *target_dir* once, and return the directory.

    Point ``model.model_name`` at the result and training reads the weights
    from the Volume: no download per run and per node, no Hub token needed at
    training time, and a pinned copy that cannot change underneath a retrain.
    A completion marker makes an interrupted download redo rather than look
    finished.
    """
    target = Path(target_dir)
    if (target / _SNAPSHOT_MARKER).is_file():
        print(f"{repo_id} is already snapshotted at {target}")
        return str(target)

    from huggingface_hub import snapshot_download

    with explain_hub_errors(repo_id):
        snapshot_download(
            repo_id=repo_id,
            repo_type=repo_type,
            revision=revision,
            local_dir=str(target),
            token=hub_token(),
        )
    (target / _SNAPSHOT_MARKER).write_text(f"{repo_id}@{revision or 'main'}\n")
    print(f"Snapshotted {repo_id} to {target}")
    return str(target)


def push_folder_to_hub(folder: str, repo_id: str, *, private: bool = True) -> str:
    """Publish a saved model directory to the Hub, creating the repo if needed.

    Opt-in through ``hub.push_to_hub``.  The directory is the artifact the run
    logged -- model weights plus processor or tokenizer -- so the Hub copy is
    exactly what MLflow recorded.  The repo is private unless
    ``hub.push_private`` is false.  Returns the repo URL.
    """
    token = hub_token()
    if not token:
        raise RuntimeError(
            f"Pushing to {repo_id!r} needs a Hugging Face token with write "
            f"access: set hub.token_secret or HF_TOKEN."
        )

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id, private=private, exist_ok=True)
    api.upload_folder(
        folder_path=folder,
        repo_id=repo_id,
        commit_message="Upload fine-tuned model from Databricks",
        ignore_patterns=[_SNAPSHOT_MARKER, "*.partial"],
    )
    url = f"https://huggingface.co/{repo_id}"
    print(f"Pushed the trained model to {url}")
    return url
