"""The AI Runtime integration: launching, run hand-off, and job definitions.

The job definitions are YAML the test suite never executes, so the invariants
that would otherwise surface only as a failed remote run are checked here.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pytest
import yaml

from src.engine.launch import build_torchrun_argv
from src.utils.manifest import read_run_manifest, write_run_manifest

REPO = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# torchrun relaunch
# ---------------------------------------------------------------------------

def test_single_node_runs_standalone():
    argv = build_torchrun_argv("jobs/train.py", ["--config_path", "c.yaml"], 8, env={})

    assert argv[:4] == [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=8"]
    assert "--standalone" in argv
    assert not any(a.startswith("--rdzv") for a in argv)
    assert argv[-3:] == ["jobs/train.py", "--config_path", "c.yaml"]


def test_multi_node_uses_a_static_rendezvous_on_the_ai_runtime_master():
    # c10d rendezvous hangs on AI Runtime: it gives the workers the rank-0
    # node's hostname, and every node is called main.host.local.
    env = {"NUM_NODES": "2", "NODE_RANK": "1", "MASTER_ADDR": "10.0.0.5", "MASTER_PORT": "7501"}
    argv = build_torchrun_argv("jobs/train.py", [], 8, env=env)

    assert "--nnodes=2" in argv
    assert "--node_rank=1" in argv
    assert "--master_addr=10.0.0.5" in argv
    assert "--master_port=7501" in argv
    assert not any(a.startswith("--rdzv") for a in argv)
    assert "--standalone" not in argv


def test_multi_node_without_a_node_rank_falls_back_to_c10d():
    env = {"NUM_NODES": "2", "MASTER_ADDR": "10.0.0.5", "MASTER_PORT": "29400"}
    argv = build_torchrun_argv("jobs/train.py", [], 8, env=env)

    assert "--nnodes=2" in argv
    assert "--rdzv_backend=c10d" in argv
    assert "--rdzv_endpoint=10.0.0.5:29400" in argv
    assert not any(a.startswith("--node_rank") for a in argv)


def test_multi_node_without_a_master_fails_clearly():
    with pytest.raises(RuntimeError, match="MASTER_ADDR"):
        build_torchrun_argv("jobs/train.py", [], 8, env={"NUM_NODES": "2"})


# ---------------------------------------------------------------------------
# Run manifest
# ---------------------------------------------------------------------------

def test_manifest_round_trips(tmp_path):
    results = tmp_path / "results"
    write_run_manifest(str(results), run_id="abc", model_uri="models:/m-1", task_type="detection")

    manifest = read_run_manifest(str(results))
    assert manifest == {"run_id": "abc", "model_uri": "models:/m-1", "task_type": "detection"}
    assert not list(results.glob("*.partial"))


def test_missing_manifest_says_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError, match="--run_id"):
        read_run_manifest(str(tmp_path))


# ---------------------------------------------------------------------------
# Job definitions
# ---------------------------------------------------------------------------

def _requirement_lines(path: Path) -> list[str]:
    return [
        line.split("#", 1)[0].strip()
        for line in path.read_text().splitlines()
        if line.split("#", 1)[0].strip()
    ]


RUNTIME_REQUIREMENTS = _requirement_lines(REPO / "requirements_runtime.txt")
BUNDLE = yaml.safe_load((REPO / "databricks.yml").read_text())
AIR_WORKLOADS = sorted((REPO / "air").glob("*.yaml"))


def _bundle_environment(job: str, key: str) -> dict:
    envs = BUNDLE["resources"]["jobs"][job]["environments"]
    return next(e["spec"] for e in envs if e["environment_key"] == key)


def test_bundle_gpu_environment_matches_requirements_runtime():
    spec = _bundle_environment("cv_training_pipeline", "gpu")
    assert spec["base_environment"] == "databricks_ai_v6"
    assert spec["dependencies"] == RUNTIME_REQUIREMENTS


@pytest.mark.parametrize("path", AIR_WORKLOADS, ids=lambda p: p.name)
def test_air_workload_environment_matches_requirements_runtime(path):
    workload = yaml.safe_load(path.read_text())
    assert workload["environment"]["version"] == "databricks_ai_v6"
    assert workload["environment"]["dependencies"] == RUNTIME_REQUIREMENTS


@pytest.mark.parametrize("path", AIR_WORKLOADS, ids=lambda p: p.name)
def test_air_workload_runs_a_script_that_ships_in_the_snapshot(path):
    workload = yaml.safe_load(path.read_text())
    snapshot = workload["code_source"]["snapshot"]
    root = (path.parent / snapshot["root_path"]).resolve()
    assert root == REPO

    script = re.search(r"\$CODE_SOURCE_PATH/(\S+)", workload["command"]).group(1)
    assert (root / script).is_file()
    assert script.split("/", 1)[0] in snapshot["include_paths"]
    assert re.fullmatch(r"[A-Za-z0-9_-]{1,100}", workload["experiment_name"])


def test_bundle_has_no_classic_compute():
    """Everything runs on AI Runtime or serverless; a cluster spec is a regression."""
    text = (REPO / "databricks.yml").read_text()
    for key in ("job_clusters", "new_cluster", "existing_cluster_id", "spark_version", "node_type_id"):
        assert key not in text


def _ai_runtime_tasks():
    for job in BUNDLE["resources"]["jobs"].values():
        for task in job["tasks"]:
            if "ai_runtime_task" in task:
                yield task


def test_ai_runtime_tasks_run_executable_scripts_from_the_code_artifact():
    artifact = BUNDLE["artifacts"]["code"]
    tasks = list(_ai_runtime_tasks())
    assert tasks

    for task in tasks:
        spec = task["ai_runtime_task"]
        assert spec["code_source_path"] == artifact["files"][0]["source"]
        (deployment,) = spec["deployments"]
        script = REPO / deployment["command_path"]
        assert script.is_file() and os.access(script, os.X_OK), script
        assert task["environment_key"] == "gpu"

    for included in artifact["include"]:
        assert (REPO / included).is_dir()


def test_pipeline_config_has_one_source():
    """The serverless stages must not take a config the GPU stages don't see.

    A separate bundle variable drifted the moment anyone deployed with
    ``--var config_path=...``: training ran one config, deploy packaged another.
    """
    assert "config_path" not in BUNDLE["variables"]
    for job in BUNDLE["resources"]["jobs"].values():
        for task in job["tasks"]:
            params = task.get("spark_python_task", {}).get("parameters", [])
            assert "--config_path" not in params, task["task_key"]


def test_pipeline_config_resolves_from_pipeline_env(monkeypatch):
    from src.utils.pipeline_env import pipeline_config_path

    monkeypatch.delenv("CV_CONFIG_PATH", raising=False)
    env = (REPO / "jobs/air/pipeline.env").read_text()
    default = re.search(r"CV_CONFIG_PATH:-([^}]+)}", env).group(1)

    resolved = pipeline_config_path(REPO)
    assert resolved == REPO / default
    assert resolved.is_file()


def test_environment_overrides_pipeline_env_like_the_shell_does(monkeypatch):
    from src.utils.pipeline_env import pipeline_config_path

    monkeypatch.setenv("CV_CONFIG_PATH", "configs/detection_rtdetr_config.yaml")
    assert pipeline_config_path(REPO) == REPO / "configs/detection_rtdetr_config.yaml"


# ---------------------------------------------------------------------------
# Target isolation
# ---------------------------------------------------------------------------
#
# When dev and prod resolved to the same UC model and endpoint, running the dev
# pipeline moved prod's "champion" alias and redeployed prod's endpoint.

TARGETS = sorted(BUNDLE["targets"])


def _resolved(target: str) -> dict:
    values = {k: v.get("default") for k, v in BUNDLE["variables"].items()}
    values.update(BUNDLE["targets"][target].get("variables") or {})
    return values


@pytest.mark.parametrize("key", ["experiment_name", "endpoint_name"])
def test_every_target_has_its_own(key):
    resolved = {t: _resolved(t)[key] for t in TARGETS}
    assert len(set(resolved.values())) == len(TARGETS), resolved


def test_every_target_registers_its_own_model():
    models = {t: "{catalog}.{schema}.{model_name}".format(**_resolved(t)) for t in TARGETS}
    assert len(set(models.values())) == len(TARGETS), models


def test_unqualified_defaults_point_at_dev_not_prod():
    defaults = {k: v.get("default") for k, v in BUNDLE["variables"].items()}
    prod = _resolved("prod")
    for key in ("experiment_name", "schema", "endpoint_name"):
        assert defaults[key] != prod[key], f"default {key} is prod's"


def test_deploy_only_accepts_its_own_targets_training_run():
    """Deploy's expected run name must be the name train's run is given."""
    tasks = {t["task_key"]: t for t in BUNDLE["resources"]["jobs"]["cv_training_pipeline"]["tasks"]}
    params = tasks["register_and_deploy"]["spark_python_task"]["parameters"]
    expected = params[params.index("--expected_run_name") + 1]
    assert expected == tasks["train"]["ai_runtime_task"]["mlflow_run"]


def test_the_pipeline_never_runs_concurrently_with_itself():
    assert BUNDLE["resources"]["jobs"]["cv_training_pipeline"]["max_concurrent_runs"] == 1


# ---------------------------------------------------------------------------
# Manifest ownership
# ---------------------------------------------------------------------------

def test_manifest_from_another_target_is_refused():
    from src.utils.manifest import ManifestMismatch, check_manifest_run

    manifest = {"run_id": "abc", "run_name": "dev-train"}
    with pytest.raises(ManifestMismatch, match="dev-train"):
        check_manifest_run(manifest, "prod-train")


def test_manifest_from_this_target_is_accepted():
    from src.utils.manifest import check_manifest_run

    check_manifest_run({"run_id": "abc", "run_name": "prod-train"}, "prod-train")


def test_manifest_check_is_skipped_when_no_name_is_expected():
    """Manual runs pass no expectation and keep working."""
    from src.utils.manifest import check_manifest_run

    check_manifest_run({"run_id": "abc"}, None)


# ---------------------------------------------------------------------------
# Resume and MLflow run ownership (need the training stack)
# ---------------------------------------------------------------------------

def test_latest_checkpoint_skips_partial_and_incomplete(tmp_path):
    pytest.importorskip("transformers")
    from src.engine.callbacks import find_latest_checkpoint

    for step in (100, 200):
        (tmp_path / f"checkpoint-{step}").mkdir()
        (tmp_path / f"checkpoint-{step}" / "trainer_state.json").write_text("{}")
    # Newer, but interrupted mid-copy or missing trainer state.
    (tmp_path / "checkpoint-300.partial").mkdir()
    (tmp_path / "checkpoint-400").mkdir()

    assert find_latest_checkpoint(str(tmp_path)) == str(tmp_path / "checkpoint-200")
    assert find_latest_checkpoint(str(tmp_path / "missing")) is None
    assert find_latest_checkpoint(None) is None


def _engine(tmp_path, **training):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from src.config.schema import PipelineConfig
    from src.engine.engine import TrainingEngine

    config = PipelineConfig(
        model={"model_name": "google/vit-base-patch16-224", "task_type": "classification"},
        data={"train_data_path": str(tmp_path), "val_data_path": str(tmp_path)},
        training=training,
        mlflow={"experiment_name": "/Users/me/exp", "run_name": "mine"},
    )
    return TrainingEngine(config)


def test_the_ai_runtime_mlflow_run_is_reused(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    import mlflow

    calls = {}
    monkeypatch.setattr(mlflow, "set_experiment", lambda name: calls.setdefault("experiment", name))
    monkeypatch.setattr(mlflow, "start_run", lambda **kw: calls.setdefault("start", kw))

    monkeypatch.setenv("MLFLOW_RUN_ID", "platform-run")
    engine._start_mlflow_run()
    assert calls == {"start": {"run_id": "platform-run"}}
    # Left set, HF Trainer's MLflowCallback would try to start it a second time.
    assert "MLFLOW_RUN_ID" not in os.environ

    calls.clear()
    engine._start_mlflow_run()
    assert calls == {"experiment": "/Users/me/exp", "start": {"run_name": "mine"}}


def test_only_distributed_runs_take_the_config_run_name(tmp_path, monkeypatch):
    """@distributed names its run randomly; CLI and bundle runs keep their name."""
    engine = _engine(tmp_path)
    import mlflow

    tags = {}
    monkeypatch.setattr(mlflow, "start_run", lambda **kw: kw)
    monkeypatch.setattr(mlflow, "set_tag", lambda k, v: tags.__setitem__(k, v))

    monkeypatch.setenv("MLFLOW_RUN_ID", "platform-run")
    engine._start_mlflow_run()
    assert tags == {}

    monkeypatch.setenv("MLFLOW_RUN_ID", "platform-run")
    engine._start_mlflow_run(name_platform_run=True)
    assert tags == {"mlflow.runName": "mine"}


def test_resume_latest_starts_fresh_then_resumes(tmp_path):
    ckpts = tmp_path / "ckpts"
    engine = _engine(
        tmp_path, volume_checkpoint_dir=str(ckpts), resume_from_checkpoint="latest",
    )
    assert engine._resolve_resume_checkpoint() is None

    (ckpts / "checkpoint-50").mkdir(parents=True)
    (ckpts / "checkpoint-50" / "trainer_state.json").write_text("{}")
    assert engine._resolve_resume_checkpoint() == str(ckpts / "checkpoint-50")


def test_multi_gpu_script_relaunches_under_torchrun(tmp_path, monkeypatch):
    """jobs/train.py stages once, then hands workers a config on local paths."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import importlib.util

    volumes = tmp_path / "Volumes"
    (volumes / "main/cv/train").mkdir(parents=True)
    (volumes / "main/cv/train/x.jpg").write_text("x")
    (volumes / "main/cv/val").mkdir(parents=True)
    monkeypatch.setattr("src.utils.environment._VOLUMES_ROOT", str(volumes))

    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({
        "model": {"model_name": "google/vit-base-patch16-224", "task_type": "classification"},
        "data": {
            "train_data_path": "/Volumes/main/cv/train/",
            "val_data_path": "/Volumes/main/cv/val/",
            "local_cache_dir": str(tmp_path / "cache"),
        },
    }))

    spec = importlib.util.spec_from_file_location("train_job", REPO / "jobs/train.py")
    train_job = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_job)

    launched = {}

    def fake_run_torchrun(script, args, nproc):
        launched.update(script=script, args=args, nproc=nproc)
        return 0

    monkeypatch.setattr("src.engine.launch.run_torchrun", fake_run_torchrun)
    monkeypatch.setattr("src.utils.environment.gpus_per_node", lambda: 8)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.delenv("NUM_NODES", raising=False)
    monkeypatch.setattr(sys, "argv", ["train.py", "--config_path", str(config_path)])

    assert train_job.main() == 0
    assert launched["nproc"] == 8

    from src.config.schema import load_config

    resolved = load_config(launched["args"][1])
    assert resolved.data.train_data_path == str(tmp_path / "cache/main/cv/train")
    assert (tmp_path / "cache/main/cv/train/x.jpg").exists()
