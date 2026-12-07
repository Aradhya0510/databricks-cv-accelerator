"""Architectures beyond the ones named in the example configs.

Processors and model configs are built in code and saved to disk, so these
run offline against the real transformers classes.
"""

from __future__ import annotations

import pytest
import torch
from PIL import Image

from src.utils import hf
from src.utils.hf import image_size_overrides, load_sized_image_processor, match_model_family


@pytest.fixture(autouse=True)
def _fresh_model_type_cache():
    hf.checkpoint_model_type.cache_clear()
    yield
    hf.checkpoint_model_type.cache_clear()


def _save(tmp_path, name, *objs):
    d = tmp_path / name
    for obj in objs:
        obj.save_pretrained(d)
    return str(d)


# ---------------------------------------------------------------------------
# Processor sizing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("processor_cls", [
    "ViTImageProcessor",         # height/width
    "ConvNextImageProcessor",    # shortest_edge (+ crop_pct)
    "CLIPImageProcessor",        # shortest_edge + crop_size
    "DetrImageProcessor",        # shortest_edge + longest_edge
])
def test_every_processor_shape_outputs_the_configured_size(tmp_path, processor_cls):
    import transformers

    source = _save(tmp_path, processor_cls, getattr(transformers, processor_cls)())
    processor = load_sized_image_processor(source, 64)

    pixels = processor(Image.new("RGB", (90, 70)), return_tensors="pt").pixel_values
    assert tuple(pixels.shape[-2:]) == (64, 64)


def test_convnext_is_given_a_shortest_edge(tmp_path):
    # Passing {"height", "width"} crashed with "'SizeDict' object has no attribute 'keys'".
    from transformers import ConvNextImageProcessor

    assert image_size_overrides(ConvNextImageProcessor(), 224) == {"size": {"shortest_edge": 224}}


def test_unknown_size_shapes_are_left_alone():
    class Odd:
        size = {"max_pixels": 1000}

    assert image_size_overrides(Odd(), 224) == {}


# ---------------------------------------------------------------------------
# Family detection by model_type
# ---------------------------------------------------------------------------

def test_a_snapshot_path_is_recognised_by_its_config(tmp_path):
    from transformers import ConditionalDetrConfig

    from src.tasks.detection.adapters import detect_detection_family

    # Nothing in the path says "detr".
    source = _save(tmp_path, "base_model", ConditionalDetrConfig(use_pretrained_backbone=False))
    family, cfg = detect_detection_family(source)
    assert family == "conditional-detr" and cfg.requires_pixel_mask


def test_a_universal_segmentation_snapshot_is_not_treated_as_semantic(tmp_path):
    from transformers import Mask2FormerConfig

    from src.tasks.segmentation.adapters import detect_segmentation_family

    source = _save(tmp_path, "acme-seg", Mask2FormerConfig(use_pretrained_backbone=False))
    family, cfg = detect_segmentation_family(source)
    assert family == "mask2former" and cfg.model_type == "universal"


def test_model_type_wins_over_a_misleading_name(tmp_path):
    from transformers import YolosConfig

    source = _save(tmp_path, "my-detr-finetune", YolosConfig())
    assert match_model_family(source, ["yolos", "detr"]) == "yolos"


def test_names_are_the_fallback_without_a_readable_config():
    assert match_model_family("SenseTime/deformable-detr", ["yolos", "detr"]) == "detr"
    assert match_model_family("acme/unknown", ["yolos", "detr"]) is None


def test_unlisted_detectors_get_detr_style_targets():
    """Every transformers detector trains on normalised cxcywh + class_labels.

    The old default handed over raw tensors and absolute xyxy boxes, which no
    transformers detection model accepts.
    """
    from src.tasks.detection.adapters import detect_detection_family

    from src.tasks.detection.adapters import _DEFAULT_CONFIG

    family, cfg = detect_detection_family("acme/ppe-detector")
    assert family == "generic" and cfg is _DEFAULT_CONFIG


def test_an_unlisted_detector_trains_end_to_end(tmp_path):
    """Deformable DETR has no family entry; one training step must still work."""
    from transformers import (
        DeformableDetrConfig,
        DeformableDetrForObjectDetection,
        DeformableDetrImageProcessor,
    )

    from src.tasks.detection.adapters import get_input_adapter
    from src.tasks.detection.collate import detection_collate_fn

    config = DeformableDetrConfig(
        use_timm_backbone=False, use_pretrained_backbone=False,
        backbone_config={"model_type": "resnet", "num_channels": 3, "embedding_size": 8,
                         "hidden_sizes": [8, 8, 8, 8], "depths": [1, 1, 1, 1],
                         "out_features": ["stage2", "stage3", "stage4"]},
        d_model=32, encoder_layers=1, decoder_layers=2, encoder_ffn_dim=32,
        decoder_ffn_dim=32, encoder_attention_heads=2, decoder_attention_heads=2,
        num_queries=10, num_labels=3, num_feature_levels=3, encoder_n_points=2, decoder_n_points=2,
    )
    source = _save(tmp_path, "base", DeformableDetrForObjectDetection(config), DeformableDetrImageProcessor())

    adapter = get_input_adapter(source, image_size=64)
    samples = []
    for size in ((90, 70), (50, 80)):  # mixed sizes must still batch
        target = {"boxes": torch.tensor([[5.0, 5.0, 40.0, 30.0]]),
                  "labels": torch.tensor([1]), "image_id": torch.tensor([0])}
        samples.append(adapter(Image.new("RGB", size), target))
    batch = detection_collate_fn(samples)

    model = DeformableDetrForObjectDetection.from_pretrained(source)
    out = model(pixel_values=batch["pixel_values"], labels=batch["labels"])
    assert torch.isfinite(out.loss)
