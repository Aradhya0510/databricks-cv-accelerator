"""The segmentation PyFunc's request params: max_size and output_format.

The model and processor are faked, so these run without weights: a 2-class
"model" whose logits put class 1 in the right half of the image.
"""

from __future__ import annotations

import base64
import io

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from PIL import Image  # noqa: E402

from src.serving.pyfunc import SegmentationPyFuncModel  # noqa: E402


class _Processor:
    def __call__(self, images, return_tensors):
        return {"pixel_values": torch.zeros(1, 3, 8, 8)}


class _Model:
    def __call__(self, pixel_values):
        logits = torch.zeros(1, 2, 8, 8)
        logits[:, 1, :, 4:] = 1.0  # right half -> class 1
        return type("Out", (), {"logits": logits})()


def _served():
    m = SegmentationPyFuncModel()
    m.processor, m.model, m.model_type = _Processor(), _Model(), "semantic"
    return m


def _image_b64(width=200, height=100):
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (120, 80, 40)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def test_defaults_keep_the_full_size_list_map():
    pred = _served().predict(None, [{"image": _image_b64()}])[0]["predictions"]
    assert pred["status"] == "success"
    assert (pred["height"], pred["width"]) == (100, 200)
    assert len(pred["segmentation_map"]) == 100 and len(pred["segmentation_map"][0]) == 200
    assert pred["unique_classes"] == [0, 1]


def test_max_size_caps_the_longest_side():
    pred = _served().predict(None, [{"image": _image_b64()}], params={"max_size": 50})[0]["predictions"]
    assert (pred["height"], pred["width"]) == (25, 50)
    assert len(pred["segmentation_map"]) == 25 and len(pred["segmentation_map"][0]) == 50


def test_png_output_decodes_to_the_same_map():
    served = _served()
    as_list = served.predict(None, [{"image": _image_b64()}])[0]["predictions"]
    as_png = served.predict(None, [{"image": _image_b64()}], params={"output_format": "png_base64"})[0]["predictions"]
    assert "segmentation_map" not in as_png
    decoded = np.array(Image.open(io.BytesIO(base64.b64decode(as_png["segmentation_png"]))))
    assert decoded.shape == (100, 200)
    assert decoded.tolist() == as_list["segmentation_map"]
    assert len(as_png["segmentation_png"]) < len(str(as_list["segmentation_map"])) / 10


def test_unknown_output_format_is_rejected():
    with pytest.raises(ValueError, match="output_format must be one of"):
        _served().predict(None, [{"image": _image_b64()}], params={"output_format": "jpeg"})


# ---------------------------------------------------------------------------
# confidence_threshold
# ---------------------------------------------------------------------------

class _UnsureLeftModel:
    """Left half: a 50/50 tie between classes 0 and 1. Right half: confidently class 1."""

    def __call__(self, pixel_values):
        logits = torch.zeros(1, 2, 8, 8)
        logits[:, 1, :, 4:] = 5.0
        return type("Out", (), {"logits": logits})()


def test_threshold_marks_low_confidence_pixels_uncertain():
    served = _served()
    served.model = _UnsureLeftModel()
    params = {"confidence_threshold": 0.6, "max_size": 16}
    pred = served.predict(None, [{"image": _image_b64(16, 16)}], params=params)[0]["predictions"]
    seg = np.array(pred["segmentation_map"])
    assert (seg[:, :6] == 255).all()          # the tied left side
    assert (seg[:, 10:] == 1).all()           # the confident right side
    assert 0.3 < pred["uncertain_fraction"] < 0.7
    assert 255 in pred["unique_classes"]


def test_threshold_off_by_default_and_label_configurable():
    served = _served()
    served.model = _UnsureLeftModel()
    off = served.predict(None, [{"image": _image_b64(16, 16)}])[0]["predictions"]
    assert "uncertain_fraction" not in off and 255 not in off["unique_classes"]
    custom = served.predict(None, [{"image": _image_b64(16, 16)}],
                            params={"confidence_threshold": 0.6, "uncertain_label": 99})[0]["predictions"]
    assert 99 in custom["unique_classes"] and 255 not in custom["unique_classes"]


@pytest.mark.parametrize("bad", [{"confidence_threshold": 1.5}, {"uncertain_label": -1}])
def test_bad_threshold_params_are_rejected(bad):
    with pytest.raises(ValueError):
        _served().predict(None, [{"image": _image_b64()}], params=bad)


def _tiny_mask2former():
    from transformers import (
        Mask2FormerConfig, Mask2FormerForUniversalSegmentation, Mask2FormerImageProcessor, SwinConfig,
    )
    cfg = Mask2FormerConfig(
        backbone_config=SwinConfig(image_size=64, embed_dim=16, depths=[1, 1, 1, 1], num_heads=[1, 1, 1, 1],
                                   window_size=4, out_features=["stage1", "stage2", "stage3", "stage4"]),
        use_pretrained_backbone=False, hidden_dim=32, mask_feature_size=32, feature_size=32,
        encoder_layers=1, decoder_layers=2, num_attention_heads=2, encoder_feedforward_dim=32,
        dim_feedforward=32, num_queries=4, num_labels=3,
    )
    m = SegmentationPyFuncModel()
    m.model = Mask2FormerForUniversalSegmentation(cfg).eval()
    m.processor = Mask2FormerImageProcessor(size={"height": 64, "width": 64})
    m.model_type = "universal"
    return m


def test_universal_model_supports_every_param():
    """A tiny randomly initialised Mask2Former: the universal path, not accuracy."""
    torch.manual_seed(0)
    served = _tiny_mask2former()
    image = _image_b64(80, 40)

    plain = served.predict(None, [{"image": image}], params={"max_size": 40})[0]["predictions"]
    assert plain["status"] == "success", plain.get("error")
    assert (plain["height"], plain["width"]) == (20, 40)
    assert set(plain["unique_classes"]) <= {0, 1, 2}

    # A random model is never 99% sure, so nearly every pixel becomes uncertain.
    strict = served.predict(None, [{"image": image}], params={
        "max_size": 40, "confidence_threshold": 0.99, "output_format": "png_base64",
    })[0]["predictions"]
    assert strict["status"] == "success", strict.get("error")
    assert strict["uncertain_fraction"] > 0.9
    decoded = np.array(Image.open(io.BytesIO(base64.b64decode(strict["segmentation_png"]))))
    assert decoded.shape == (20, 40) and 255 in np.unique(decoded)

    # With a low cutoff nothing is uncertain, and the classes match the plain map's.
    loose = served.predict(None, [{"image": image}], params={
        "max_size": 40, "confidence_threshold": 0.01,
    })[0]["predictions"]
    assert loose["uncertain_fraction"] == 0.0
    assert set(loose["unique_classes"]) <= {0, 1, 2}
