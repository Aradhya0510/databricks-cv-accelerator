"""Image datasets from the Hugging Face Hub, built in memory: no network.

``datasets.Dataset.from_dict`` with ``Image`` and ``ClassLabel`` features
gives exactly what ``load_dataset`` returns for a Hub repo.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image as PILImage

datasets = pytest.importorskip("datasets")
from datasets import ClassLabel, Dataset, Features, Image, Sequence, Value  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from src.config.schema import DataConfig  # noqa: E402
from src.tasks.classification.data import HubClassificationDataset  # noqa: E402
from src.tasks.detection.data import HubDetectionDataset  # noqa: E402
from src.tasks.segmentation.data import HubSemanticSegmentationDataset  # noqa: E402
from src.utils import hub_datasets  # noqa: E402
from src.utils.labels import adopt_dataset_class_names  # noqa: E402


def _img(colour=(200, 40, 40), size=(40, 30)):
    return PILImage.new("RGB", size, colour)


def _classification_ds(n=4):
    features = Features({"image": Image(), "labels": ClassLabel(names=["angular_leaf_spot", "bean_rust", "healthy"])})
    return Dataset.from_dict(
        {"image": [_img() for _ in range(n)], "labels": [i % 3 for i in range(n)]}, features=features,
    )


def _detection_ds():
    features = Features({
        "image_id": Value("int64"),
        "image": Image(),
        "objects": {
            "bbox": Sequence(Sequence(Value("float32"), length=4)),
            "category": Sequence(ClassLabel(names=["coverall", "face_shield", "gloves"])),
        },
    })
    return Dataset.from_dict({
        "image_id": [17],
        "image": [_img(size=(100, 80))],
        "objects": [{"bbox": [[10, 20, 30, 40]], "category": [2]}],
    }, features=features)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def test_a_hub_dataset_replaces_the_data_paths():
    cfg = DataConfig(hub_dataset="AI-Lab-Makerere/beans")
    assert cfg.train_data_path is None and cfg.hub_val_split == "validation"


def test_paths_or_a_hub_dataset_are_required_but_not_both():
    with pytest.raises(ValidationError, match="hub_dataset"):
        DataConfig(train_data_path="/Volumes/x/train")
    with pytest.raises(ValidationError, match="not both"):
        DataConfig(hub_dataset="org/ds", train_data_path="/Volumes/x/train")
    with pytest.raises(ValidationError, match="bbox_format"):
        DataConfig(hub_dataset="org/ds", bbox_format="yolo")


def test_hub_splits_use_config_name_revision_and_token(monkeypatch):
    calls = []
    monkeypatch.setattr(
        datasets, "load_dataset",
        lambda name, cfg, *, split, revision, token: calls.append((name, cfg, split, revision, token)) or "ds",
    )
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    cfg = DataConfig(hub_dataset="org/ds", hub_dataset_config="full", hub_val_split="test", hub_revision="v1")
    assert hub_datasets.load_hub_split(cfg, "val") == "ds"
    assert calls == [("org/ds", "full", "test", "v1", "hf_x")]


def test_gated_hub_datasets_name_the_fix(monkeypatch):
    def gated(*a, **k):
        raise OSError("Dataset 'org/ds' is a gated repo.")

    monkeypatch.setattr(datasets, "load_dataset", gated)
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(RuntimeError, match="hub.token_secret"):
        hub_datasets.load_hub_split(DataConfig(hub_dataset="org/ds"), "train")


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

def test_classification_rows_and_class_names():
    ds = HubClassificationDataset(_classification_ds(), label_column="labels")
    assert ds.class_names == ["angular_leaf_spot", "bean_rust", "healthy"]
    pixels, label = ds[1]
    assert pixels.shape == (3, 30, 40) and label == 1


def test_a_wrong_column_lists_the_real_ones():
    with pytest.raises(ValueError, match="Available: .*labels"):
        HubClassificationDataset(_classification_ds(), label_column="label")


def test_detection_boxes_become_absolute_xyxy():
    ds = HubDetectionDataset(_detection_ds())
    assert ds.class_names == ["coverall", "face_shield", "gloves"]
    _, target = ds[0]
    # COCO [x, y, w, h] -> [x1, y1, x2, y2], what the COCO path produces.
    assert target["boxes"].tolist() == [[10, 20, 40, 60]]
    assert target["labels"].tolist() == [2]
    assert target["image_id"].tolist() == [17]


def test_pascal_voc_boxes_pass_through():
    ds = HubDetectionDataset(_detection_ds(), bbox_format="pascal_voc")
    assert ds[0][1]["boxes"].tolist() == [[10, 20, 30, 40]]


def test_out_of_bounds_boxes_are_clipped_or_dropped():
    # A 100x80 image: one box runs past the right edge, one lies wholly outside.
    ds = HubDetectionDataset(Dataset.from_dict({
        "image_id": [5],
        "image": [_img(size=(100, 80))],
        "objects": [{"bbox": [[90, 10, 30, 20], [150, 10, 20, 20], [10, 20, 30, 40]], "category": [0, 1, 2]}],
    }, features=_detection_ds().features))
    with pytest.warns(UserWarning, match="extend past the 100x80 image"):
        _, target = ds[0]
    assert target["boxes"].tolist() == [[90, 10, 100, 30], [10, 20, 40, 60]]
    assert target["labels"].tolist() == [0, 2]


def test_boxes_outside_the_image_no_longer_break_augmentation():
    # Before the clip, albumentations raised "Expected x_min ... to be in the range [0.0, 1.0]".
    pytest.importorskip("albumentations")
    from src.tasks.augmentation import build_augmentations

    ds = HubDetectionDataset(Dataset.from_dict({
        "image": [_img(size=(100, 80))],
        "objects": [{"bbox": [[90, 10, 30, 20], [150, 10, 20, 20]], "category": [0, 1]}],
    }, features=Features({"image": Image(), "objects": {
        "bbox": Sequence(Sequence(Value("float32"), length=4)), "category": Sequence(Value("int64")),
    }})), augmentations=build_augmentations(True, {"horizontal_flip": True}, task_type="detection"))
    with pytest.warns(UserWarning, match="extend past"):
        _, target = ds[0]
    assert target["boxes"].shape == (1, 4)
    assert target["labels"].tolist() == [0]


def test_images_without_objects_give_empty_targets():
    ds = HubDetectionDataset(Dataset.from_dict(
        {"image": [_img()], "objects": [{"bbox": [], "category": []}]},
        features=Features({"image": Image(), "objects": {
            "bbox": Sequence(Sequence(Value("float32"))), "category": Sequence(Value("int64")),
        }}),
    ))
    _, target = ds[0]
    assert target["boxes"].shape == (0, 4) and target["labels"].shape == (0,)
    assert ds.class_names is None


def test_detection_goes_through_the_model_family_adapter():
    seen = {}

    def adapter(image, target):
        seen["target"] = target
        return torch.zeros(3, 8, 8), target

    image, _ = HubDetectionDataset(_detection_ds(), transform=adapter)[0]
    assert image.shape == (3, 8, 8) and "boxes" in seen["target"]


def test_segmentation_masks_keep_their_class_ids():
    mask = np.zeros((30, 40), dtype=np.uint8)
    mask[:, 20:] = 5
    ds = HubSemanticSegmentationDataset(Dataset.from_dict(
        {"image": [_img()], "annotation": [PILImage.fromarray(mask)]},
        features=Features({"image": Image(), "annotation": Image()}),
    ))
    row = ds[0]
    assert sorted(np.unique(np.asarray(row["mask"])).tolist()) == [0, 5]
    assert row["image"].mode == "RGB"


# ---------------------------------------------------------------------------
# Class names from the data reach the model config
# ---------------------------------------------------------------------------

def _model():
    return SimpleNamespace(config=SimpleNamespace(id2label={}, label2id={}))


def test_dataset_class_names_are_adopted_when_the_config_has_none():
    model, cfg = _model(), SimpleNamespace(num_classes=3, class_names=None)
    names = adopt_dataset_class_names(model, cfg, SimpleNamespace(class_names=["a", "b", "c"]))
    assert names == ["a", "b", "c"] and cfg.class_names == names
    assert model.config.id2label == {0: "a", 1: "b", 2: "c"}


def test_configured_class_names_win():
    model, cfg = _model(), SimpleNamespace(num_classes=2, class_names=["x", "y"])
    assert adopt_dataset_class_names(model, cfg, SimpleNamespace(class_names=["a", "b"])) is None
    assert model.config.id2label == {}


def test_more_classes_than_num_classes_is_an_error():
    cfg = SimpleNamespace(num_classes=2, class_names=None)
    with pytest.raises(ValueError, match="num_classes to 3"):
        adopt_dataset_class_names(_model(), cfg, SimpleNamespace(class_names=["a", "b", "c"]))


# ---------------------------------------------------------------------------
# End to end: train from a "Hub" dataset with no class names in the config
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_train_from_a_hub_dataset(tmp_path, monkeypatch):
    import mlflow
    from transformers import ViTConfig, ViTForImageClassification, ViTImageProcessor

    from src.config.schema import PipelineConfig
    from src.engine import TrainingEngine
    from src.utils.manifest import read_run_manifest

    db = f"sqlite:///{tmp_path}/mlflow.db"
    mlflow.set_tracking_uri(db)
    mlflow.set_registry_uri(db)
    monkeypatch.delenv("MLFLOW_RUN_ID", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)

    model_dir = tmp_path / "tiny-vit"
    ViTForImageClassification(ViTConfig(
        image_size=32, patch_size=16, num_hidden_layers=1, num_attention_heads=2,
        hidden_size=32, intermediate_size=64, num_labels=3,
    )).save_pretrained(model_dir)
    ViTImageProcessor(size={"height": 32, "width": 32}).save_pretrained(model_dir)

    splits = {"train": _classification_ds(6), "validation": _classification_ds(3)}
    loaded = []
    monkeypatch.setattr(
        datasets, "load_dataset",
        lambda name, cfg, *, split, revision, token: loaded.append(split) or splits[split],
    )

    config = PipelineConfig(**{
        "model": {"model_name": str(model_dir), "task_type": "classification",
                  "num_classes": 3, "image_size": 32},
        "data": {"hub_dataset": "AI-Lab-Makerere/beans", "label_column": "labels",
                 "batch_size": 3, "num_workers": 0, "augment": False},
        "training": {"max_epochs": 1, "monitor_metric": "val_accuracy", "monitor_mode": "max",
                     "checkpoint_dir": str(tmp_path / "ckpt")},
        "mlflow": {"experiment_name": "hub", "run_name": "hub-train"},
        "output": {"results_dir": str(tmp_path / "results")},
    })
    TrainingEngine(config).train(num_gpus=1)

    assert {"train", "validation"} <= set(loaded)
    manifest = read_run_manifest(config.output.results_dir)
    from src.serving.artifacts import resolve_model_dir

    saved = ViTConfig.from_pretrained(resolve_model_dir(model_uri=manifest["model_uri"]))
    # The ClassLabel names, though the config named no classes.
    assert saved.id2label == {0: "angular_leaf_spot", 1: "bean_rust", 2: "healthy"}
