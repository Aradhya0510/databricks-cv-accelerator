"""Segmentation through the evaluate stage.

jobs/evaluate.py prints ``error_analysis()["summary"]`` for every task.
Segmentation's error analysis used to return evaluate()'s flat metrics dict,
so every segmentation run failed there with ``KeyError: 'summary'`` -- and,
as a side effect, overwrote the full-set evaluation_metrics.json with the
batch-limited numbers.  The model is faked: only the bookkeeping is tested.
"""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

import pytest
import yaml

pytest.importorskip("torch")

from src.config.schema import load_config  # noqa: E402
from src.evaluation import EvaluationEngine  # noqa: E402

REPO = Path(__file__).resolve().parent.parent

FAKE_METRICS = {
    "eval_loss": 1.8,
    "eval_miou": 0.4,
    "eval_pixel_accuracy": 0.7,
    "eval_iou_class_0": 0.9,
    "eval_iou_class_1": 0.0,
    "eval_iou_class_2": 0.3,
}


@pytest.fixture
def seg_config_path(tmp_path):
    raw = yaml.safe_load((REPO / "configs" / "segmentation_segformer_config.yaml").read_text())
    raw["output"]["results_dir"] = str(tmp_path / "results")
    raw["training"]["volume_checkpoint_dir"] = None
    path = tmp_path / "seg.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def _fake_evaluate(calls):
    def evaluate(self, model_path=None, run_id=None, model_uri=None, max_batches=None,
                 save_as="evaluation_metrics.json"):
        calls.append({"max_batches": max_batches, "save_as": save_as})
        if save_as:
            self._save_results(dict(FAKE_METRICS), save_as)
        return dict(FAKE_METRICS)
    return evaluate


def test_segmentation_error_analysis_has_a_summary(seg_config_path, monkeypatch):
    calls = []
    monkeypatch.setattr(EvaluationEngine, "evaluate", _fake_evaluate(calls))
    config = load_config(seg_config_path)

    errors = EvaluationEngine(config).error_analysis(run_id="r", max_batches=5)

    assert errors["summary"] == {
        "miou": 0.4, "pixel_accuracy": 0.7, "classes_scored": 3, "classes_with_zero_iou": 1,
    }
    assert errors["worst_classes"][0] == {"class": 1, "iou": 0.0}
    assert errors["best_classes"][0] == {"class": 0, "iou": 0.9}
    assert errors["per_class_iou"] == {"0": 0.9, "1": 0.0, "2": 0.3}
    results = Path(config.output.results_dir)
    assert json.loads((results / "error_analysis.json").read_text())["summary"]["miou"] == 0.4
    # The batch-limited pass must not overwrite the full-set metrics file.
    assert calls == [{"max_batches": 5, "save_as": None}]
    assert not (results / "evaluation_metrics.json").exists()


def test_evaluate_job_runs_through_for_segmentation(seg_config_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(EvaluationEngine, "evaluate", _fake_evaluate(calls))
    monkeypatch.setattr(EvaluationEngine, "benchmark", lambda self, **kw: {
        "fps": 10.0, "latency_per_batch_ms": {"p50": 1.0, "p95": 2.0, "p99": 3.0},
    })
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--config_path", str(seg_config_path), "--run_id", "r"])

    runpy.run_path(str(REPO / "jobs" / "evaluate.py"), run_name="__main__")

    out = capsys.readouterr().out
    assert "ERROR ANALYSIS" in out and "miou: 0.4" in out and "FPS:" in out
    # The full evaluation keeps its file; error analysis writes its own.
    results = Path(load_config(seg_config_path).output.results_dir)
    assert json.loads((results / "evaluation_metrics.json").read_text()) == FAKE_METRICS
    assert (results / "error_analysis.json").is_file()
    assert calls[0]["save_as"] == "evaluation_metrics.json" and calls[1]["save_as"] is None
