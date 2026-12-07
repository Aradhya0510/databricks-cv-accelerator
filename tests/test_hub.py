"""Hugging Face Hub access: tokens from Databricks secrets, error messages,
snapshots and publishing.  The SDK and Hub clients are stubbed."""

from __future__ import annotations

import base64
from types import SimpleNamespace

import pytest

from src.utils import hub


@pytest.fixture(autouse=True)
def no_ambient_token(monkeypatch):
    for var in hub.TOKEN_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def secret_store(monkeypatch):
    """A fake databricks.sdk WorkspaceClient serving secrets from a dict."""
    pytest.importorskip("databricks.sdk")
    store, reads = {}, []

    class Secrets:
        def get_secret(self, scope, key):
            reads.append((scope, key))
            if (scope, key) not in store:
                raise PermissionError(f"secret {scope}/{key} not found or not readable")
            return SimpleNamespace(value=base64.b64encode(store[(scope, key)].encode()).decode())

    monkeypatch.setattr("databricks.sdk.WorkspaceClient", lambda: SimpleNamespace(secrets=Secrets()))
    return store, reads


# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------

def test_secret_refs_are_scope_slash_key():
    assert hub.parse_secret_ref("hf/token") == ("hf", "token")
    for bad in ("token", "/token", "hf/", "a/b/c"):
        with pytest.raises(ValueError, match="scope/key"):
            hub.parse_secret_ref(bad)


def test_token_is_read_from_the_configured_secret(secret_store, monkeypatch):
    store, reads = secret_store
    store[("hf", "token")] = "hf_abc123\n"

    assert hub.configure_hub_access(SimpleNamespace(token_secret="hf/token")) is True
    import os
    # Decoded from base64 and stripped, as transformers expects it.
    assert os.environ["HF_TOKEN"] == "hf_abc123"
    assert reads == [("hf", "token")]


def test_an_existing_token_wins_and_the_secret_is_not_read(secret_store, monkeypatch):
    store, reads = secret_store
    monkeypatch.setenv("HF_TOKEN", "from-env")

    assert hub.configure_hub_access(SimpleNamespace(token_secret="hf/token")) is True
    assert reads == []


def test_no_secret_configured_means_anonymous_access():
    assert hub.configure_hub_access(SimpleNamespace(token_secret=None)) is False
    assert hub.configure_hub_access(None) is False
    assert hub.hub_token() is None


def test_an_unreadable_secret_says_what_to_check(secret_store):
    with pytest.raises(RuntimeError, match="READ the scope"):
        hub.configure_hub_access(SimpleNamespace(token_secret="hf/missing"))


# ---------------------------------------------------------------------------
# Error messages
# ---------------------------------------------------------------------------

def test_gated_repo_errors_name_the_fix():
    with pytest.raises(RuntimeError, match="hub.token_secret") as info:
        with hub.explain_hub_errors("meta-llama/Llama-3.2-3B-Instruct"):
            raise OSError("You are trying to access a gated repo. Make sure to have access to it.")
    assert "meta-llama/Llama-3.2-3B-Instruct" in str(info.value)
    assert isinstance(info.value.__cause__, OSError)


def test_with_a_token_the_hint_is_about_the_licence(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    with pytest.raises(RuntimeError, match="licence"):
        with hub.explain_hub_errors("google/gemma-2-9b"):
            raise OSError("google/gemma-2-9b is not a local folder and is not a valid model identifier")


def test_hub_error_classes_are_recognised():
    pytest.importorskip("huggingface_hub")
    from huggingface_hub.errors import GatedRepoError

    err = GatedRepoError.__new__(GatedRepoError)
    OSError.__init__(err, "403 for url")
    with pytest.raises(RuntimeError, match="Hugging Face Hub"):
        with hub.explain_hub_errors("org/model"):
            raise err


def test_unrelated_os_errors_pass_through_unchanged():
    with pytest.raises(OSError, match="No space left"):
        with hub.explain_hub_errors("org/model"):
            raise OSError("No space left on device")


@pytest.mark.parametrize("name, expected", [
    ("meta-llama/Llama-3.2-3B-Instruct", True),
    ("facebook/detr-resnet-50", True),
    ("/Volumes/main/models/llama", False),
    ("./local/model", False),
    ("gpt2", False),
])
def test_hub_repo_ids_are_told_apart_from_paths(name, expected):
    assert hub.is_hub_repo_id(name) is expected


# ---------------------------------------------------------------------------
# Snapshots and publishing
# ---------------------------------------------------------------------------

@pytest.fixture
def fake_snapshot(monkeypatch):
    pytest.importorskip("huggingface_hub")
    calls = []

    def snapshot_download(repo_id, repo_type, revision, local_dir, token):
        calls.append({"repo_id": repo_id, "revision": revision, "token": token})
        from pathlib import Path

        Path(local_dir).mkdir(parents=True, exist_ok=True)
        (Path(local_dir) / "config.json").write_text("{}")

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
    return calls


def test_snapshot_downloads_once_then_reuses(tmp_path, fake_snapshot, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    target = tmp_path / "models" / "llama"

    assert hub.snapshot_to_volume("meta-llama/Llama-3.2-3B", str(target), revision="abc") == str(target)
    assert hub.snapshot_to_volume("meta-llama/Llama-3.2-3B", str(target)) == str(target)

    assert fake_snapshot == [{"repo_id": "meta-llama/Llama-3.2-3B", "revision": "abc", "token": "hf_x"}]
    assert (target / "config.json").is_file()


def test_an_interrupted_snapshot_is_redone(tmp_path, fake_snapshot):
    target = tmp_path / "partial"
    target.mkdir()
    (target / "config.json").write_text("{}")  # files, but no completion marker

    hub.snapshot_to_volume("org/model", str(target))
    assert len(fake_snapshot) == 1


def test_push_needs_a_token(tmp_path):
    with pytest.raises(RuntimeError, match="write"):
        hub.push_folder_to_hub(str(tmp_path), "me/my-model")


def test_push_uploads_the_folder_to_a_private_repo(tmp_path, monkeypatch):
    pytest.importorskip("huggingface_hub")
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    calls = {}

    class FakeApi:
        def __init__(self, token):
            calls["token"] = token

        def create_repo(self, repo_id, private, exist_ok):
            calls["create"] = (repo_id, private, exist_ok)

        def upload_folder(self, folder_path, repo_id, commit_message, ignore_patterns):
            calls["upload"] = (folder_path, repo_id)

    monkeypatch.setattr("huggingface_hub.HfApi", FakeApi)

    url = hub.push_folder_to_hub(str(tmp_path), "me/my-model")
    assert url == "https://huggingface.co/me/my-model"
    assert calls["create"] == ("me/my-model", True, True)
    assert calls["upload"] == (str(tmp_path), "me/my-model")
    assert calls["token"] == "hf_x"


# ---------------------------------------------------------------------------
# jobs/download_model.py
# ---------------------------------------------------------------------------

def _download_job():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "jobs" / "download_model.py"
    spec = importlib.util.spec_from_file_location("download_model_job", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_download_job_snapshots_into_the_target(tmp_path, fake_snapshot, capsys):
    target = tmp_path / "models" / "base"
    assert _download_job().main(["--repo_id", "org/model", "--target_dir", str(target),
                                 "--revision", "v1"]) == 0
    assert fake_snapshot[0]["revision"] == "v1"
    assert (target / ".hub_snapshot_complete").is_file()
    assert f"model.model_name: {target}" in capsys.readouterr().out


def test_download_job_reads_the_token_secret(tmp_path, fake_snapshot, secret_store):
    store, reads = secret_store
    store[("hf", "token")] = "hf_secret"
    _download_job().main(["--repo_id", "org/gated", "--target_dir", str(tmp_path / "m"),
                          "--token_secret", "hf/token"])
    assert reads == [("hf", "token")] and fake_snapshot[0]["token"] == "hf_secret"


def test_download_job_rejects_a_path_as_repo_id(tmp_path):
    with pytest.raises(SystemExit):
        _download_job().main(["--repo_id", "/Volumes/x/model", "--target_dir", str(tmp_path)])
