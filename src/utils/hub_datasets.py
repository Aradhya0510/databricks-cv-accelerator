"""Image datasets from the Hugging Face Hub.

Set ``data.hub_dataset`` (``org/name``) instead of ``train_data_path`` and
``val_data_path``, and each task reads its splits straight from the Hub:

* **classification** -- an image column and a label column (a ``ClassLabel``,
  so the class names come with it), the layout of ``beans``, ``food101``,
  ``cifar10`` and most image-classification datasets;
* **detection** -- an image column and an ``objects`` column holding parallel
  ``bbox`` and ``category`` lists, the layout of ``cppe-5`` and the
  object-detection datasets HF's own fine-tuning guides use;
* **segmentation** -- an image column and a mask column whose pixel values
  are class ids (semantic segmentation), as in ``scene_parse_150``.

Column names are configurable (``data.image_column`` and friends), since Hub
datasets do not agree on them.  Gated or private datasets use the same token
as gated models (``hub.token_secret``).
"""

from __future__ import annotations

from typing import Any, List, Optional

from .hub import explain_hub_errors, hub_token


def hub_split_name(data_cfg, split: str) -> str:
    """The Hub split behind ``"train"`` or ``"val"``."""
    if split == "train":
        return data_cfg.hub_train_split
    if split == "val":
        return data_cfg.hub_val_split
    raise ValueError(f"split must be 'train' or 'val', got {split!r}")


def load_hub_split(data_cfg, split: str):
    """One split of ``data.hub_dataset`` as a ``datasets.Dataset``.

    Downloads go to the Hugging Face cache, so later calls -- other splits,
    other ranks on the node -- read from disk.
    """
    from datasets import load_dataset

    with explain_hub_errors(data_cfg.hub_dataset):
        return load_dataset(
            data_cfg.hub_dataset,
            data_cfg.hub_dataset_config,
            split=hub_split_name(data_cfg, split),
            revision=data_cfg.hub_revision,
            token=hub_token(),
        )


def require_columns(ds, columns: List[str], split: str, hint: str) -> None:
    """Fail with the dataset's real column names when expected ones are missing."""
    missing = [c for c in columns if c not in ds.column_names]
    if missing:
        raise ValueError(
            f"Hub dataset split {split!r} has no column(s) {missing}. "
            f"Available: {ds.column_names}. {hint}"
        )


def class_names_from_feature(feature: Any) -> Optional[List[str]]:
    """Class names from a ``ClassLabel``, or a list/sequence of them."""
    from datasets import ClassLabel, Sequence

    if isinstance(feature, ClassLabel):
        return list(feature.names)
    if isinstance(feature, Sequence):
        return class_names_from_feature(feature.feature)
    if isinstance(feature, list) and feature:
        return class_names_from_feature(feature[0])
    if isinstance(feature, dict):
        return None
    inner = getattr(feature, "feature", None)
    return class_names_from_feature(inner) if inner is not None else None


def to_rgb(image) -> "Image.Image":  # noqa: F821 - PIL imported lazily
    """A PIL RGB image from a decoded ``Image`` feature value."""
    from PIL import Image

    if not isinstance(image, Image.Image):
        import numpy as np

        image = Image.fromarray(np.asarray(image))
    return image.convert("RGB")


def prefetch(data_cfg) -> None:
    """Download both splits once, before training processes start.

    Called once per node by the engine's data staging step, so the GPU
    workers all read the cache instead of racing to download it.
    """
    for split in ("train", "val"):
        ds = load_hub_split(data_cfg, split)
        print(f"Hub dataset {data_cfg.hub_dataset} [{hub_split_name(data_cfg, split)}]: {len(ds)} rows")
