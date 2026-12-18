"""Model registration: save artifacts, log PyFunc, validate, register to UC."""

from __future__ import annotations

import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import mlflow
from mlflow.models import infer_signature

from .artifacts import resolve_model_dir

# The PyFunc wrappers are classes defined in this repo, and cloudpickle stores
# them by reference rather than by value.  Model Serving therefore has to import
# ``src.serving.pyfunc`` just to unpickle the model, and ``load_context`` then
# imports ``src.utils.hf`` for the pinned dtype and processor backend.  Neither
# is installable from PyPI, so the package has to be logged alongside the model;
# ``pip_requirements`` cannot express it.  Resolved from ``__file__`` because job
# entry points do not run from the repo root.
_SRC_ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def _training_run(run_id: str) -> Iterator[None]:
    """Make *run_id* the active run while the PyFunc is logged.

    A LoggedModel records the run that is active when it is logged, and the
    registered UC version takes its lineage from that.  Logged outside the
    training run, the served model had no link back to the run that trained
    it.

    MLflow refuses to resume a run while a different experiment is active, and
    AI Runtime puts training runs in its own experiment, so this switches the
    active experiment to the training run's.
    """
    active = mlflow.active_run()
    if active is not None and active.info.run_id == run_id:
        yield
        return
    experiment_id = mlflow.MlflowClient().get_run(run_id).info.experiment_id
    mlflow.set_experiment(experiment_id=experiment_id)
    with mlflow.start_run(run_id=run_id, nested=active is not None):
        yield


def _set_uc_registry() -> None:
    """Point the MLflow registry at Unity Catalog.

    Three-level ``catalog.schema.model`` names are only valid against the UC
    registry.  Relying on the workspace default meant registration failed with
    an opaque name-format error anywhere that default was not already UC.
    """
    try:
        if mlflow.get_registry_uri() != "databricks-uc":
            mlflow.set_registry_uri("databricks-uc")
    except Exception as exc:  # noqa: BLE001 - non-Databricks tracking backends
        print(f"Note: could not set the Unity Catalog registry URI ({exc}).")


_PROCESSOR_FILES = (
    "preprocessor_config.json",
    "image_processor_config.json",
    "processor_config.json",
)


def _assert_processor_present(model_dir: str) -> None:
    """Fail loudly when the artifact has no preprocessing config.

    Serving an image model without the processor it was trained with silently
    changes resize and normalisation, so this is worth catching at
    registration rather than discovering from degraded predictions.
    """
    if any(os.path.isfile(os.path.join(model_dir, f)) for f in _PROCESSOR_FILES):
        return
    raise RuntimeError(
        f"No image processor config found in {model_dir}. The training run did "
        f"not log the processor alongside the model, so the served model would "
        f"preprocess differently than it was trained. Contents: "
        f"{sorted(os.listdir(model_dir))}"
    )


def serving_params(task_type: str) -> Optional[Dict[str, Any]]:
    """The request ``params`` a task's PyFunc reads, with their defaults.

    Model Serving only passes on ``params`` the logged signature declares and
    drops any others, so without this a request's ``confidence_threshold`` or
    ``top_k`` never reached the model.
    """
    from .pyfunc import ClassificationPyFuncModel, DetectionPyFuncModel, SegmentationPyFuncModel

    if task_type == "segmentation":
        return {
            "max_size": int(SegmentationPyFuncModel.DEFAULT_MAX_SIZE),
            "output_format": str(SegmentationPyFuncModel.DEFAULT_OUTPUT_FORMAT),
            "confidence_threshold": float(SegmentationPyFuncModel.DEFAULT_CONFIDENCE_THRESHOLD),
            "uncertain_label": int(SegmentationPyFuncModel.DEFAULT_UNCERTAIN_LABEL),
        }
    if task_type == "detection":
        return {
            "confidence_threshold": float(DetectionPyFuncModel.DEFAULT_CONFIDENCE_THRESHOLD),
            "max_detections": int(DetectionPyFuncModel.DEFAULT_MAX_DETECTIONS),
        }
    if task_type == "classification":
        return {"top_k": int(ClassificationPyFuncModel.DEFAULT_TOP_K)}
    return None


def register_model(
    run_id: str,
    registered_model_name: str,
    *,
    task_type: str = "detection",
    model_uri: Optional[str] = None,
    aliases: Optional[List[str]] = None,
    tags: Optional[Dict[str, str]] = None,
    validate: bool = True,
    test_image_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Log a PyFunc model to MLflow and register it to Unity Catalog.

    Args:
        run_id: MLflow run ID whose model artifact to wrap.
        registered_model_name: Three-level UC name (catalog.schema.model).
        task_type: "detection" or "classification" — selects PyFunc wrapper.
        model_uri: Direct model URI from log_model (preferred in MLflow 3).
                   When omitted, resolved automatically from the run.
        aliases: Aliases to set on the new version (e.g. ["champion"]). Unity
                 Catalog reserves "latest", so it cannot be used here.
        tags: Tags to attach to the model version.
        validate: If True, run a local prediction test before registering.
        test_image_path: Optional path to a real image for validation.

    Returns:
        Dict with model_uri, model_version, and registered_model_name.
    """
    # Not "latest": Unity Catalog reserves that alias, and asking for it fails
    # after the model version already exists.
    aliases = aliases or ["champion"]
    tags = tags or {}

    _set_uc_registry()

    # 1. Resolve a flat local directory holding both the model and its
    #    processor.  The artifact contract guarantees both are present, so
    #    there is no need to reload and re-save them here.
    artifact_path = resolve_model_dir(run_id=run_id, model_uri=model_uri)
    _assert_processor_present(artifact_path)

    # 2. Copy into a clean directory that becomes the PyFunc's artifact.
    tmpdir = tempfile.mkdtemp(prefix="cv_pyfunc_")
    model_dir = os.path.join(tmpdir, "model_artifacts")
    shutil.copytree(artifact_path, model_dir)

    # 3. Build input/output signature (task-specific)
    import pandas as pd

    input_example = pd.DataFrame(
        [{"image": "base64_encoded_image_string"}]
    )

    if task_type == "classification":
        output_example = [
            {
                "predictions": {
                    "label": 0,
                    "label_name": "class_0",
                    "confidence": 0.95,
                    "top_k": [{"label": 0, "label_name": "class_0", "confidence": 0.95}],
                    "status": "success",
                }
            }
        ]
    elif task_type == "segmentation":
        output_example = [
            {
                "predictions": {
                    "segmentation_map": [[0, 1], [1, 0]],
                    "unique_classes": [0, 1],
                    "num_classes": 2,
                    "height": 2,
                    "width": 2,
                    "status": "success",
                }
            }
        ]
    else:
        output_example = [
            {
                "predictions": {
                    "boxes": [[0.0, 0.0, 100.0, 100.0]],
                    "scores": [0.95],
                    "labels": [1],
                    "num_detections": 1,
                    "status": "success",
                }
            }
        ]

    signature = infer_signature(input_example, output_example, params=serving_params(task_type))

    # 4. Log the PyFunc model
    if task_type == "classification":
        from .pyfunc import ClassificationPyFuncModel

        pyfunc_model = ClassificationPyFuncModel()
        artifact_name = "classification_pyfunc"
    elif task_type == "segmentation":
        from .pyfunc import SegmentationPyFuncModel

        pyfunc_model = SegmentationPyFuncModel()
        artifact_name = "segmentation_pyfunc"
    else:
        from .pyfunc import DetectionPyFuncModel

        pyfunc_model = DetectionPyFuncModel()
        artifact_name = "detection_pyfunc"

    # The PyFunc wrappers call v5-only APIs (the ``backend`` argument to
    # AutoImageProcessor), and a v5-written processor config is laid out
    # differently from a v4 one, so the endpoint has to resolve v5 as well.
    # torchvision is explicit because the pinned processor backend needs it;
    # without it transformers silently falls back to PIL, which would preprocess
    # differently at serving time than during training.
    pip_requirements = [
        "mlflow>=3.1",
        "torch>=2.0",
        "torchvision>=0.15",
        "transformers>=5.0",
        "Pillow>=9.0",
        "numpy>=1.24",
    ]

    with _training_run(run_id):
        model_info = mlflow.pyfunc.log_model(
            name=artifact_name,
            python_model=pyfunc_model,
            artifacts={"model_dir": model_dir},
            pip_requirements=pip_requirements,
            code_paths=[str(_SRC_ROOT)],
            signature=signature,
            input_example=input_example,
        )

    pyfunc_model_uri = model_info.model_uri

    # 5. Validate with a real prediction (optional)
    if validate and test_image_path:
        print("Validating model with test image...")
        import base64

        with open(test_image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()

        test_input = pd.DataFrame([{"image": b64}])
        loaded = mlflow.pyfunc.load_model(pyfunc_model_uri)
        result = loaded.predict(test_input)
        print(f"Validation result: {result[0]['predictions']['status']}")
        assert result[0]["predictions"]["status"] == "success", "Validation failed"

    # 6. Register to Unity Catalog
    mv = mlflow.register_model(pyfunc_model_uri, registered_model_name)
    version = mv.version

    # 7. Set aliases and tags
    client = mlflow.MlflowClient()
    for alias in aliases:
        client.set_registered_model_alias(registered_model_name, alias, version)

    for k, v in tags.items():
        client.set_model_version_tag(registered_model_name, version, k, v)

    print(f"Registered {registered_model_name} version {version}")
    return {
        "model_uri": pyfunc_model_uri,
        "model_version": version,
        "registered_model_name": registered_model_name,
    }
