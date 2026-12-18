"""COCO-format detection dataset backed by the shared COCODataSource."""

import warnings
from typing import Any, Dict, Optional, Tuple

import torch
from pathlib import Path
from PIL import Image

from ...utils.coco import COCODataSource


class _ClipsBoxesToImage:
    """Shared by both detection datasets: repair boxes before augmentation."""

    _warned_out_of_bounds = False

    def _clip_to_image(self, boxes, labels, size, image_id):
        """Clip boxes to the image and drop any left with no area.

        Public datasets and labelling-tool exports carry the odd box that
        runs past the image edge (cppe-5 has 45 of them in 16 of its 1,000
        training images).  Passed on unchanged, the first one makes
        albumentations raise and stops the whole run, so they are repaired
        here and counted once in a warning.
        """
        if len(boxes) == 0:
            return boxes, labels
        width, height = size
        clipped = boxes.clone()
        clipped[:, 0::2] = clipped[:, 0::2].clamp(0, width)
        clipped[:, 1::2] = clipped[:, 1::2].clamp(0, height)
        keep = (clipped[:, 2] > clipped[:, 0]) & (clipped[:, 3] > clipped[:, 1])
        changed = int((clipped != boxes).any(dim=1).sum())
        if changed and not self._warned_out_of_bounds:
            self._warned_out_of_bounds = True
            warnings.warn(
                f"Image {image_id}: {changed} box(es) extend past the {width}x{height} image; "
                f"clipped them to its edges and dropped {int((~keep).sum())} left with no area. "
                "Further out-of-bounds boxes are fixed the same way; this warns once per data-loader worker.",
                stacklevel=2,
            )
        return clipped[keep], labels[keep]


class COCODetectionDataset(_ClipsBoxesToImage, torch.utils.data.Dataset):
    """A PyTorch Dataset for COCO-formatted object detection datasets.

    Delegates all annotation parsing to :class:`COCODataSource`, which
    wraps ``pycocotools.COCO`` and provides category mapping, bounding
    box conversion, and crowd-annotation filtering.
    """

    def __init__(
        self,
        root_dir: str,
        annotation_file: str,
        transform: Optional[Any] = None,
        augmentations: Optional[Any] = None,
    ):
        """
        Args:
            root_dir: Directory holding the images named in the annotations.
            annotation_file: COCO ``instances_*.json``.
            transform: The model-family input adapter (resize, normalise,
                box-format conversion).  Always applied last.
            augmentations: Optional albumentations pipeline, applied to the
                raw image and boxes *before* the adapter so the two stay in
                sync.  Training split only.
        """
        self.root_dir = Path(root_dir)
        self.source = COCODataSource(annotation_file)
        self.transform = transform
        self.augmentations = augmentations

        self.class_names = self.source.class_names
        self.cat_to_idx = self.source.cat_to_idx

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, idx: int) -> Tuple[Any, Dict[str, torch.Tensor]]:
        image_id = self.source.image_ids[idx]
        image = Image.open(
            self.source.get_image_path(image_id, str(self.root_dir))
        ).convert("RGB")

        target = self.source.get_detection_target(image_id)
        target["boxes"], target["labels"] = self._clip_to_image(
            target["boxes"], target["labels"], image.size, image_id,
        )

        if self.augmentations is not None:
            image, target = self._augment(image, target)

        if self.transform:
            image, target = self.transform(image, target)

        return image, target

    def _augment(self, image, target):
        return augment_detection(self.augmentations, image, target)


def augment_detection(augmentations, image, target):
    """Co-transform an image and its ``[x1, y1, x2, y2]`` boxes, then rebuild the target."""
    import numpy as np

    result = augmentations(
        image=np.array(image),
        bboxes=target["boxes"].tolist(),
        labels=target["labels"].tolist(),
    )
    image = Image.fromarray(result["image"])

    if len(result["bboxes"]) == 0:
        target["boxes"] = torch.zeros((0, 4), dtype=torch.float32)
        target["labels"] = torch.zeros(0, dtype=torch.int64)
    else:
        target["boxes"] = torch.as_tensor(result["bboxes"], dtype=torch.float32)
        target["labels"] = torch.as_tensor(result["labels"], dtype=torch.int64)
    return image, target


def _subfeature(objects, key):
    """The feature of one field of the objects column, however it is nested.

    ``datasets`` describes "a list of objects" as a dict of lists, a
    ``Sequence``/``List`` wrapping a dict, or a one-element list of a dict.
    """
    if isinstance(objects, dict):
        return objects.get(key)
    if isinstance(objects, list) and objects and isinstance(objects[0], dict):
        return objects[0].get(key)
    inner = getattr(objects, "feature", None)
    if isinstance(inner, dict):
        return inner.get(key)
    return None


class HubDetectionDataset(_ClipsBoxesToImage, torch.utils.data.Dataset):
    """Object detection from a Hugging Face Hub dataset split.

    Each row holds an image and an objects column of parallel lists --
    ``{"bbox": [[...], ...], "category": [0, 3, ...]}`` -- the layout HF's
    detection datasets and fine-tuning guides use.  Boxes are converted to the
    absolute ``[x1, y1, x2, y2]`` the COCO path produces, so augmentation and
    the model-family adapters are shared with it.
    """

    def __init__(
        self,
        hf_dataset,
        *,
        image_column: str = "image",
        objects_column: str = "objects",
        bbox_key: str = "bbox",
        category_key: str = "category",
        bbox_format: str = "coco",
        transform: Optional[Any] = None,
        augmentations: Optional[Any] = None,
        split: str = "train",
    ):
        from ...utils.hub_datasets import class_names_from_feature, require_columns

        require_columns(
            hf_dataset, [image_column, objects_column], split,
            "Set data.image_column and data.objects_column to the dataset's columns.",
        )
        if bbox_format not in ("coco", "pascal_voc"):
            raise ValueError(f"bbox_format must be 'coco' or 'pascal_voc', got {bbox_format!r}")

        self.ds = hf_dataset
        self.image_column = image_column
        self.objects_column = objects_column
        self.bbox_key = bbox_key
        self.category_key = category_key
        self.bbox_format = bbox_format
        self.transform = transform
        self.augmentations = augmentations

        category = _subfeature(hf_dataset.features[objects_column], category_key)
        self.class_names = class_names_from_feature(category) if category is not None else None

    def __len__(self) -> int:
        return len(self.ds)

    def _boxes_xyxy(self, boxes) -> torch.Tensor:
        if len(boxes) == 0:
            return torch.zeros((0, 4), dtype=torch.float32)
        t = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        if self.bbox_format == "coco":
            t = torch.cat([t[:, :2], t[:, :2] + t[:, 2:]], dim=1)
        return t

    def __getitem__(self, idx: int) -> Tuple[Any, Dict[str, torch.Tensor]]:
        from ...utils.hub_datasets import to_rgb

        row = self.ds[idx]
        image = to_rgb(row[self.image_column])
        objects = row[self.objects_column]
        if isinstance(objects, list):  # a list of per-object dicts
            boxes = [o[self.bbox_key] for o in objects]
            labels = [o[self.category_key] for o in objects]
        else:
            boxes, labels = objects[self.bbox_key], objects[self.category_key]

        image_id = int(row.get("image_id", idx))
        boxes, labels = self._clip_to_image(
            self._boxes_xyxy(boxes),
            torch.as_tensor(labels, dtype=torch.int64).reshape(-1),
            image.size, image_id,
        )
        target = {"boxes": boxes, "labels": labels, "image_id": torch.tensor([image_id])}

        if self.augmentations is not None:
            image, target = augment_detection(self.augmentations, image, target)
        if self.transform:
            image, target = self.transform(image, target)
        return image, target
