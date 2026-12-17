"""The pipeline end to end, on CPU: train -> evaluate -> register -> serve.

Every bug found on a workspace in the AI Runtime migration lived in code no
unit test reached: the training engine, evaluation's model loading, and
registration.  This runs those stages for real, on a ViT small enough to train
in seconds, built in code so nothing is downloaded.  The registry is a local
sqlite store standing in for Unity Catalog.
"""

from __future__ import annotations

import base64
import io
import os
import sys
from pathlib import Path

import pytest
import yaml

pytest.importorskip("accelerate")
torch = pytest.importorskip("torch")
mlflow = pytest.importorskip("mlflow")
from PIL import Image  # noqa: E402

REPO = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.slow


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """A tiny local model, an ImageFolder dataset, and a sqlite tracking store."""
    from transformers import ViTConfig, ViTForImageClassification, ViTImageProcessor

    db = f"sqlite:///{tmp_path}/mlflow.db"
    mlflow.set_tracking_uri(db)
    mlflow.set_registry_uri(db)
    monkeypatch.delenv("MLFLOW_RUN_ID", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)

    model_dir = tmp_path / "tiny-vit"
    ViTForImageClassification(ViTConfig(
        image_size=32, patch_size=16, num_hidden_layers=1, num_attention_heads=2,
        hidden_size=32, intermediate_size=64, num_labels=2,
    )).save_pretrained(model_dir)
    ViTImageProcessor(size={"height": 32, "width": 32}).save_pretrained(model_dir)

    for split in ("train", "val"):
        for cls, colour in (("cat", (200, 40, 40)), ("dog", (40, 40, 200))):
            d = tmp_path / split / cls
            d.mkdir(parents=True)
            for i in range(4):
                Image.new("RGB", (40, 40), colour).save(d / f"{i}.png")

    config = {
        "model": {
            "model_name": str(model_dir), "task_type": "classification",
            "num_classes": 2, "class_names": ["cat", "dog"], "image_size": 32,
        },
        "data": {
            "train_data_path": str(tmp_path / "train"),
            "val_data_path": str(tmp_path / "val"),
            "batch_size": 4, "num_workers": 0,
        },
        "training": {
            "max_epochs": 1, "monitor_metric": "val_accuracy", "monitor_mode": "max",
            "checkpoint_dir": str(tmp_path / "ckpt"),
            "volume_checkpoint_dir": str(tmp_path / "volume_ckpt"),
            "early_stopping_patience": 2,
        },
        "mlflow": {"experiment_name": "e2e", "run_name": "e2e-train"},
        "output": {"results_dir": str(tmp_path / "results")},
        "serving": {"registered_model_name": "tiny_vit", "endpoint_name": None},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))

    probe = tmp_path / "probe.png"
    Image.new("RGB", (40, 40), (200, 40, 40)).save(probe)
    return {"root": tmp_path, "config_path": config_path, "probe": probe}


def _train(config_path):
    from src.config.schema import load_config
    from src.engine import TrainingEngine
    from src.utils.manifest import read_run_manifest

    config = load_config(config_path)
    metrics = TrainingEngine(config).train(num_gpus=1)
    return config, metrics, read_run_manifest(config.output.results_dir)


def test_train_evaluate_register_serve(workspace, monkeypatch):
    config, metrics, manifest = _train(workspace["config_path"])

    # Training: metrics, a mirrored checkpoint, and a manifest naming its run.
    assert "eval_accuracy" in metrics
    assert os.listdir(workspace["root"] / "volume_ckpt") == ["checkpoint-2"]
    assert manifest["run_name"] == "e2e-train"
    assert manifest["task_type"] == "classification"

    # Evaluation reloads the logged model and reproduces training's eval.
    from src.evaluation import EvaluationEngine

    evaluated = EvaluationEngine(config).evaluate(
        run_id=manifest["run_id"], model_uri=manifest["model_uri"],
    )
    assert evaluated["eval_accuracy"] == pytest.approx(metrics["eval_accuracy"])
    assert evaluated["eval_loss"] == pytest.approx(metrics["eval_loss"], rel=1e-4)

    # The other two evaluation modes run off the same logged model.
    engine = EvaluationEngine(config)
    errors = engine.error_analysis(run_id=manifest["run_id"], model_uri=manifest["model_uri"], max_batches=2)
    assert errors["summary"]["total_samples"] == 8
    bench = engine.benchmark(run_id=manifest["run_id"], model_uri=manifest["model_uri"], num_warmup=1, num_batches=2)
    assert bench["fps"] > 0
    assert (workspace["root"] / "results" / "benchmark.json").is_file()

    # Registration validates with a real image, then registers.
    from src.serving import registration

    monkeypatch.setattr(registration, "_set_uc_registry", lambda: None)
    result = registration.register_model(
        manifest["run_id"], "tiny_vit", task_type="classification",
        model_uri=manifest["model_uri"], test_image_path=str(workspace["probe"]),
    )

    client = mlflow.MlflowClient()
    version = client.get_model_version("tiny_vit", result["model_version"])
    assert version.run_id == manifest["run_id"], "no lineage to the training run"
    assert client.get_model_version_by_alias("tiny_vit", "champion").version == version.version

    # Serving: the registered PyFunc answers with a class *name*, not LABEL_0.
    served = mlflow.pyfunc.load_model(f"models:/tiny_vit/{version.version}")
    b64 = base64.b64encode(workspace["probe"].read_bytes()).decode()
    prediction = served.predict([{"image": b64}])[0]["predictions"]
    assert prediction["status"] == "success"
    assert prediction["label_name"] in {"cat", "dog"}

    # The signature declares the PyFunc's params, so a request can set them;
    # without that, Model Serving dropped them and the defaults always applied.
    assert served.metadata.get_params_schema() is not None
    top1 = served.predict([{"image": b64}], params={"top_k": 1})[0]["predictions"]
    assert len(top1["top_k"]) == 1


def test_resume_continues_from_the_volume_checkpoint(workspace):
    _train(workspace["config_path"])

    cfg = yaml.safe_load(workspace["config_path"].read_text())
    cfg["training"].update(max_epochs=2, resume_from_checkpoint="latest")
    workspace["config_path"].write_text(yaml.safe_dump(cfg))

    _, metrics, manifest = _train(workspace["config_path"])

    assert metrics["epoch"] == pytest.approx(2.0)
    assert sorted(os.listdir(workspace["root"] / "volume_ckpt")) == ["checkpoint-2", "checkpoint-4"]
    run = mlflow.MlflowClient().get_run(manifest["run_id"])
    assert run.data.tags["resumed_from_checkpoint"].endswith("checkpoint-2")


# ---------------------------------------------------------------------------
# jobs/deploy.py's hand-off logic, with registration and serving stubbed
# ---------------------------------------------------------------------------

def _load_job(name):
    import importlib.util

    spec = importlib.util.spec_from_file_location(f"job_{name}", REPO / "jobs" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def deploy_job(workspace, monkeypatch):
    """jobs/deploy.py with register_model recorded rather than run."""
    from src.utils.manifest import write_run_manifest

    write_run_manifest(
        str(workspace["root"] / "results"),
        run_id="r1", run_name="prod-train", model_uri="models:/m-1",
        task_type="segmentation", experiment_id="1",
    )
    calls = {}

    def fake_register(**kwargs):
        calls.update(kwargs)
        return {"model_uri": "models:/m-2", "model_version": 1,
                "registered_model_name": kwargs["registered_model_name"]}

    monkeypatch.setattr("src.serving.registration.register_model", fake_register)
    job = _load_job("deploy")

    def run(*extra):
        monkeypatch.setattr(sys, "argv", [
            "deploy.py", "--config_path", str(workspace["config_path"]),
            "--model_name", "main.cv.tiny", *extra,
        ])
        job.main()
        return calls

    return run


def test_deploy_packages_the_task_the_run_actually_trained(deploy_job):
    """The config says classification; the manifest says segmentation wins."""
    calls = deploy_job("--expected_run_name", "prod-train")
    assert calls["run_id"] == "r1"
    assert calls["task_type"] == "segmentation"


def test_deploy_refuses_another_targets_manifest(deploy_job):
    from src.utils.manifest import ManifestMismatch

    with pytest.raises(ManifestMismatch, match="prod-train"):
        deploy_job("--expected_run_name", "dev-train")


# ---------------------------------------------------------------------------
# jobs/monitor.py exit status
# ---------------------------------------------------------------------------

def test_healthy_monitoring_run_does_not_exit(monkeypatch):
    """sys.exit(0) is reported as a failed Databricks Python task."""
    import runpy

    class Monitor:
        def __init__(self, *a, **kw): pass
        def get_health(self): return {"endpoint_name": "ep", "ready": "READY", "served_models": []}
        def get_request_metrics(self, hours): return {"total_requests": 0}
        def get_prediction_distribution(self, hours): return {"num_responses_sampled": 0}
        def generate_report(self, output_path): return {"threshold_breaches": []}

    monkeypatch.setattr("src.monitoring.EndpointMonitor", Monitor)
    monkeypatch.setattr(sys, "argv", ["monitor.py", "--endpoint_name", "ep", "--fail_on_breach"])
    exits = []
    monkeypatch.setattr(sys, "exit", lambda code=0: exits.append(code))

    runpy.run_path(str(REPO / "jobs" / "monitor.py"), run_name="__main__")
    assert exits == []
