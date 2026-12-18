"""EvaluationEngine — wraps task eval_fn, adds error analysis + benchmarking."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from torch.utils.data import DataLoader

from ..config.schema import PipelineConfig
from ..registry import TaskRegistry
from .matching import box_iou as _box_iou, match_predictions


class EvaluationEngine:
    """Standalone evaluation: mAP metrics, error analysis, and latency benchmarks."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        # The validation set's processor -- and a Hub dataset -- may be gated.
        from ..utils.hub import configure_hub_access

        configure_hub_access(config.hub)
        # Ensure tasks are registered
        import src.tasks.detection  # noqa: F401
        import src.tasks.classification  # noqa: F401
        import src.tasks.segmentation  # noqa: F401

        self.task = TaskRegistry.get(config.model.task_type)

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------
    def _load_model(
        self,
        model_path: Optional[str] = None,
        run_id: Optional[str] = None,
        model_uri: Optional[str] = None,
    ) -> torch.nn.Module:
        """Load a model from a local path, model URI, or MLflow run.

        Preferred resolution order: *model_uri* → *run_id* → *model_path*.
        MLflow sources resolve to a flat directory the same way registration
        does, rather than through ``mlflow.transformers.load_model``, which
        returns a pipeline instead of the model.
        """
        if model_uri is not None or run_id is not None:
            from ..serving.artifacts import resolve_model_dir

            model_path = resolve_model_dir(run_id=run_id, model_uri=model_uri)

        if model_path is not None:
            from src.utils.hf import MODEL_DTYPE

            task_type = self.config.model.task_type
            if task_type == "detection":
                from transformers import AutoModelForObjectDetection

                model = AutoModelForObjectDetection.from_pretrained(
                    model_path, dtype=MODEL_DTYPE,
                )
                model.config.confidence_threshold = self.config.model.confidence_threshold
                model.config.iou_threshold = self.config.model.iou_threshold
                model.config.max_detections = self.config.model.max_detections
            elif task_type == "classification":
                from transformers import AutoModelForImageClassification

                model = AutoModelForImageClassification.from_pretrained(
                    model_path, dtype=MODEL_DTYPE,
                )
            elif task_type == "segmentation":
                from src.tasks.segmentation.adapters import detect_segmentation_family

                _, family_cfg = detect_segmentation_family(self.config.model.model_name)
                if family_cfg.model_type == "universal":
                    from transformers import AutoModelForUniversalSegmentation
                    model = AutoModelForUniversalSegmentation.from_pretrained(
                        model_path, dtype=MODEL_DTYPE,
                    )
                else:
                    from transformers import AutoModelForSemanticSegmentation
                    model = AutoModelForSemanticSegmentation.from_pretrained(
                        model_path, dtype=MODEL_DTYPE,
                    )
            else:
                model = self.task.get_model(self.config.model)
            return model

        # Fall back to creating a fresh model from config (useful for checkpoint dirs)
        return self.task.get_model(self.config.model)

    def _get_val_dataloader(self) -> DataLoader:
        val_ds = self.task.get_val_dataset(self.config)
        return DataLoader(
            val_ds,
            batch_size=self.config.data.batch_size,
            shuffle=False,
            num_workers=self.config.data.num_workers,
            collate_fn=self.task.get_collate_fn(),
            pin_memory=True,
        )

    # ------------------------------------------------------------------
    # evaluate()
    # ------------------------------------------------------------------
    def evaluate(
        self,
        model_path: Optional[str] = None,
        run_id: Optional[str] = None,
        model_uri: Optional[str] = None,
        max_batches: Optional[int] = None,
        save_as: Optional[str] = "evaluation_metrics.json",
    ) -> dict:
        """Compute the task's metrics on the validation set.

        Reuses the task's ``get_eval_fn()`` for metric computation.  The
        metrics are written to ``save_as`` in ``results_dir``; pass ``None``
        to compute them without overwriting that file.
        """
        model = self._load_model(model_path, run_id, model_uri=model_uri)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device).eval()

        dataloader = self._get_val_dataloader()
        if max_batches is not None:
            dataloader = _limit_dataloader(dataloader, max_batches)

        # Build a lightweight args namespace for the eval_fn
        args = _SimpleNamespace(device=device)
        eval_fn = self.task.get_eval_fn(self.config.model)

        output = eval_fn(
            model=model,
            dataloader=dataloader,
            args=args,
            metric_key_prefix="eval",
        )

        metrics = output.metrics
        if save_as:
            self._save_results(metrics, save_as)
        return metrics

    # ------------------------------------------------------------------
    # error_analysis()
    # ------------------------------------------------------------------
    def error_analysis(
        self,
        model_path: Optional[str] = None,
        run_id: Optional[str] = None,
        model_uri: Optional[str] = None,
        max_batches: int = 100,
    ) -> dict:
        """Categorise predictions into error types.

        For detection: TP, FP (background / confusion / localisation), FN.
        For classification: correct, misclassified (with confusion matrix).
        For segmentation: mIoU and pixel accuracy, plus per-class IoU with the
        best and worst classes.

        Every task returns a ``summary`` dict, which jobs/evaluate.py prints.
        """
        task_type = self.config.model.task_type
        if task_type == "classification":
            return self._error_analysis_classification(model_path, run_id, max_batches, model_uri=model_uri)
        if task_type == "segmentation":
            return self._error_analysis_segmentation(model_path, run_id, max_batches, model_uri=model_uri)
        return self._error_analysis_detection(model_path, run_id, max_batches, model_uri=model_uri)

    def _error_analysis_classification(
        self,
        model_path: Optional[str],
        run_id: Optional[str],
        max_batches: int,
        model_uri: Optional[str] = None,
    ) -> dict:
        """Classification error analysis: confusion matrix + per-class accuracy."""
        model = self._load_model(model_path, run_id, model_uri=model_uri)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device).eval()

        dataloader = self._get_val_dataloader()
        num_classes = self.config.model.num_classes

        all_preds = []
        all_labels = []

        for step, inputs in enumerate(dataloader):
            if step >= max_batches:
                break

            pixel_values = inputs["pixel_values"].to(device)
            labels = inputs["labels"].to(device)

            with torch.no_grad():
                outputs = model(pixel_values=pixel_values)

            preds = outputs.logits.argmax(dim=-1).cpu()
            all_preds.append(preds)
            all_labels.append(labels.cpu())

        all_preds = torch.cat(all_preds)
        all_labels = torch.cat(all_labels)
        total = len(all_preds)

        correct = (all_preds == all_labels).sum().item()
        misclassified = total - correct

        # Confusion matrix
        confusion: Dict[str, Dict[str, int]] = {}
        for pred, gt in zip(all_preds.tolist(), all_labels.tolist()):
            gt_key = str(gt)
            pred_key = str(pred)
            if gt_key not in confusion:
                confusion[gt_key] = {}
            confusion[gt_key][pred_key] = confusion[gt_key].get(pred_key, 0) + 1

        # Most confused pairs
        confused_pairs = []
        for gt_class, pred_counts in confusion.items():
            for pred_class, count in pred_counts.items():
                if gt_class != pred_class and count > 0:
                    confused_pairs.append({
                        "true_class": int(gt_class),
                        "predicted_class": int(pred_class),
                        "count": count,
                    })
        confused_pairs.sort(key=lambda x: x["count"], reverse=True)

        result = {
            "summary": {
                "total_samples": total,
                "correct": correct,
                "misclassified": misclassified,
                "accuracy": correct / max(total, 1),
            },
            "confusion_matrix": confusion,
            "most_confused_pairs": confused_pairs[:20],
        }
        self._save_results(result, "error_analysis.json")
        return result

    def _error_analysis_segmentation(
        self,
        model_path: Optional[str],
        run_id: Optional[str],
        max_batches: int,
        model_uri: Optional[str] = None,
    ) -> dict:
        """Segmentation error analysis: per-class IoU, with the best and worst classes.

        Reuses evaluate() for the metrics, without overwriting the full-set
        evaluation_metrics.json with these (possibly batch-limited) numbers.
        """
        metrics = self.evaluate(
            model_path, run_id, model_uri=model_uri, max_batches=max_batches, save_as=None,
        )
        prefix = "eval_iou_class_"
        per_class = {
            int(k[len(prefix):]): float(v) for k, v in metrics.items() if k.startswith(prefix)
        }
        ranked = sorted(per_class.items(), key=lambda kv: kv[1])
        result = {
            "summary": {
                "miou": float(metrics.get("eval_miou", 0.0)),
                "pixel_accuracy": float(metrics.get("eval_pixel_accuracy", 0.0)),
                "classes_scored": len(per_class),
                "classes_with_zero_iou": sum(1 for v in per_class.values() if v == 0.0),
            },
            "per_class_iou": {str(c): v for c, v in sorted(per_class.items())},
            "worst_classes": [{"class": c, "iou": v} for c, v in ranked[:10]],
            "best_classes": [{"class": c, "iou": v} for c, v in reversed(ranked[-10:])],
        }
        self._save_results(result, "error_analysis.json")
        return result

    def _error_analysis_detection(
        self,
        model_path: Optional[str],
        run_id: Optional[str],
        max_batches: int,
        model_uri: Optional[str] = None,
    ) -> dict:
        """Detection error analysis: TP, FP (background/confusion/localisation), FN."""
        model = self._load_model(model_path, run_id, model_uri=model_uri)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device).eval()

        dataloader = self._get_val_dataloader()
        output_adapter = self.task.get_output_adapter(
            self.config.model,
            score_threshold=self.config.model.confidence_threshold,
        )

        iou_threshold = self.config.model.iou_threshold
        stats: Dict[str, int] = {
            "true_positives": 0,
            "false_positives_background": 0,
            "false_positives_confusion": 0,
            "false_positives_localisation": 0,
            "false_negatives": 0,
            "total_predictions": 0,
            "total_ground_truths": 0,
        }
        per_class_errors: Dict[int, Dict[str, int]] = {}

        for step, inputs in enumerate(dataloader):
            if step >= max_batches:
                break

            pixel_values = inputs["pixel_values"].to(device)
            labels_on_device = [
                {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in lbl.items()}
                for lbl in inputs["labels"]
            ]

            with torch.no_grad():
                outputs = model(pixel_values=pixel_values, labels=labels_on_device)

            adapted = output_adapter.adapt_output(outputs)
            batch_dict = {"pixel_values": pixel_values, "labels": labels_on_device}
            preds = output_adapter.format_predictions(adapted, batch_dict)
            targets = output_adapter.format_targets(labels_on_device)

            for pred, target in zip(preds, targets):
                pred_boxes = pred["boxes"].cpu()
                pred_labels = pred["labels"].cpu()
                pred_scores = pred.get("scores")
                if pred_scores is not None:
                    pred_scores = pred_scores.cpu()
                gt_boxes = target["boxes"].cpu()
                gt_labels = target["labels"].cpu()

                stats["total_predictions"] += len(pred_boxes)
                stats["total_ground_truths"] += len(gt_boxes)

                counts, confusions = match_predictions(
                    pred_boxes, pred_labels, pred_scores,
                    gt_boxes, gt_labels,
                    iou_threshold=iou_threshold,
                )
                for key, value in counts.items():
                    stats[key] += value
                for class_id, error_type in confusions:
                    _inc(per_class_errors, class_id, error_type)

        result = {
            "summary": stats,
            "per_class_errors": per_class_errors,
        }
        self._save_results(result, "error_analysis.json")
        return result

    # ------------------------------------------------------------------
    # benchmark()
    # ------------------------------------------------------------------
    def benchmark(
        self,
        model_path: Optional[str] = None,
        run_id: Optional[str] = None,
        model_uri: Optional[str] = None,
        num_warmup: int = 10,
        num_batches: int = 100,
    ) -> dict:
        """Measure inference throughput and latency."""
        model = self._load_model(model_path, run_id, model_uri=model_uri)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device).eval()

        dataloader = self._get_val_dataloader()
        batch_iter = iter(dataloader)

        # Warm up
        for _ in range(num_warmup):
            try:
                inputs = next(batch_iter)
            except StopIteration:
                batch_iter = iter(dataloader)
                inputs = next(batch_iter)

            pixel_values = inputs["pixel_values"].to(device)
            with torch.no_grad():
                model(pixel_values=pixel_values)

        if device.type == "cuda":
            torch.cuda.synchronize()

        # Timed run
        latencies = []
        total_images = 0

        for _ in range(num_batches):
            try:
                inputs = next(batch_iter)
            except StopIteration:
                batch_iter = iter(dataloader)
                inputs = next(batch_iter)

            pixel_values = inputs["pixel_values"].to(device)
            batch_size = pixel_values.shape[0]

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            with torch.no_grad():
                model(pixel_values=pixel_values)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            latencies.append(t1 - t0)
            total_images += batch_size

        latencies_sorted = sorted(latencies)
        total_time = sum(latencies)

        result = {
            "fps": total_images / total_time if total_time > 0 else 0,
            "total_images": total_images,
            "total_time_s": total_time,
            "latency_per_batch_ms": {
                "mean": (total_time / len(latencies)) * 1000,
                "p50": latencies_sorted[len(latencies) // 2] * 1000,
                "p95": latencies_sorted[int(len(latencies) * 0.95)] * 1000,
                "p99": latencies_sorted[int(len(latencies) * 0.99)] * 1000,
            },
            "device": str(device),
        }

        if device.type == "cuda":
            result["gpu_memory_mb"] = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

        self._save_results(result, "benchmark.json")
        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _save_results(self, data: dict, filename: str) -> None:
        results_dir = self.config.output.results_dir
        os.makedirs(results_dir, exist_ok=True)
        path = os.path.join(results_dir, filename)
        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        print(f"Results saved to {path}")


class _SimpleNamespace:
    """Lightweight stand-in for HF TrainingArguments — only carries ``device``."""

    def __init__(self, device: torch.device):
        self.device = device


def _limit_dataloader(dataloader: DataLoader, max_batches: int):
    """Yield at most *max_batches* from *dataloader*."""

    class _Limited:
        def __init__(self, dl, n):
            self._dl = dl
            self._n = n
            self.batch_size = dl.batch_size

        def __iter__(self):
            for i, batch in enumerate(self._dl):
                if i >= self._n:
                    break
                yield batch

    return _Limited(dataloader, max_batches)


def _inc(d: dict, class_id: int, error_type: str) -> None:
    if class_id not in d:
        d[class_id] = {}
    d[class_id][error_type] = d[class_id].get(error_type, 0) + 1
