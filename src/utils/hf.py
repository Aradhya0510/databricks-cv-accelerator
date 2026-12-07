"""Shared HuggingFace loading helpers.

Transformers v5 relaxed two ``from_pretrained`` defaults in ways that change
numerics without changing any calling code, so both are pinned here rather than
inherited from the library:

``dtype``
    v5 loads a checkpoint in whatever precision it was *saved* in
    (``dtype="auto"``), where v4 forced float32.  Fine-tuning needs float32
    master weights: mixed precision is applied by HF Trainer through the
    ``bf16``/``fp16`` TrainingArguments, and letting a bf16-saved checkpoint
    become the master copy degrades the optimizer state rather than speeding
    anything up.  Serving pins it too — endpoints are often CPU-only, where a
    half-precision checkpoint is slow at best and unimplemented at worst.

``backend``
    v5 replaced the slow/fast image-processor split with named backends and
    defaults to torchvision whenever torchvision is installed, which in the
    AI Runtime AI environment it always is.  The torchvision and PIL backends
    resize differently, so
    leaving the choice implicit means a library upgrade can move eval metrics
    with no change to this repo.  Pinning it makes preprocessing reproducible
    and keeps training and serving on the same path.
"""

from __future__ import annotations

import functools
from typing import Any, Iterable, Optional

import torch

_REQUIRED_MAJOR = 5


def require_transformers_v5(version: str | None = None) -> None:
    """Fail fast when the environment predates the v5 APIs used here.

    The AI Runtime AI environment ships v5, but an older environment version,
    the Standard environment with a hand-picked stack, or a serving image can
    still resolve 4.x — which would otherwise fail much later and much less
    legibly, as a ``TypeError`` about an unexpected ``backend`` keyword deep
    inside ``from_pretrained``.

    Args:
        version: The version to check. Reads the installed one when omitted;
            passing it explicitly is for tests.
    """
    if version is None:
        import transformers

        version = transformers.__version__

    try:
        major = int(version.split(".", 1)[0])
    except ValueError:
        # Unparseable version means a source build; assume it is intentional.
        return

    if major < _REQUIRED_MAJOR:
        raise RuntimeError(
            f"This framework requires transformers >= {_REQUIRED_MAJOR}, but "
            f"found {version}. On AI Runtime, use the Databricks AI environment "
            f"(databricks_ai_v6), which ships v5; elsewhere, "
            f"`pip install 'transformers>={_REQUIRED_MAJOR}'`."
        )


# Checked on import so that it trips before any model or processor is built —
# every task routes its processor construction through this module.
require_transformers_v5()


# The precision to load pretrained weights in. See the module docstring.
MODEL_DTYPE = torch.float32

# The image-processor implementation to preprocess with. See the module docstring.
IMAGE_PROCESSOR_BACKEND = "torchvision"


def load_image_processor(source: str, *, backend: str | None = None, **kwargs: Any):
    """``AutoImageProcessor.from_pretrained`` with the backend pinned.

    Args:
        source: A hub model id or a local directory.
        backend: Overrides :data:`IMAGE_PROCESSOR_BACKEND`.  Needed only by a
            model family whose torchvision processor lacks a capability the
            task depends on.
        **kwargs: Forwarded to ``from_pretrained``.
    """
    from transformers import AutoImageProcessor

    return AutoImageProcessor.from_pretrained(
        source,
        backend=backend or IMAGE_PROCESSOR_BACKEND,
        **kwargs,
    )


def _size_fields(size: Any) -> dict:
    """The set fields of a processor ``size``: a dict, or v5's ``SizeDict``."""
    if size is None:
        return {}
    if isinstance(size, dict):
        return {k: v for k, v in size.items() if v is not None}
    return {
        k: getattr(size, k)
        for k in ("height", "width", "shortest_edge", "longest_edge")
        if getattr(size, k, None) is not None
    }


def image_size_overrides(processor: Any, image_size: int) -> dict:
    """``from_pretrained`` kwargs that make *processor* output ``image_size``.

    Image processors describe their resize in different shapes, and passing
    the wrong one fails -- ConvNeXt's rejects ``{"height", "width"}`` with
    ``'SizeDict' object has no attribute 'keys'``:

    * ``height``/``width`` (ViT, Swin, BEiT, SegFormer, ...): a fixed size.
    * ``shortest_edge`` alone (ConvNeXt, CLIP, BiT, ...): resize the short
      side, then centre-crop to ``crop_size`` where the processor crops.
    * ``shortest_edge`` + ``longest_edge`` (DETR family, Mask2Former, ...):
      aspect-preserving; replaced with a fixed size so batches are uniform
      and memory is predictable, which these processors support.

    Anything else is left as the checkpoint ships it.
    """
    fields = _size_fields(getattr(processor, "size", None))
    square = {"height": image_size, "width": image_size}

    if "height" in fields or "width" in fields:
        return {"size": square}
    if "shortest_edge" in fields and "longest_edge" in fields:
        return {"size": square}
    if "shortest_edge" in fields:
        overrides = {"size": {"shortest_edge": image_size}}
        if _size_fields(getattr(processor, "crop_size", None)):
            overrides["crop_size"] = square
        return overrides
    return {}


def load_sized_image_processor(source: str, image_size: int, **kwargs: Any):
    """:func:`load_image_processor`, resized to ``image_size`` in the form it expects."""
    base = load_image_processor(source, **{k: v for k, v in kwargs.items() if k == "backend"})
    return load_image_processor(source, **image_size_overrides(base, image_size), **kwargs)


@functools.lru_cache(maxsize=64)
def checkpoint_model_type(source: str) -> Optional[str]:
    """``model_type`` from a checkpoint's ``config.json``, or ``None``.

    Hub id or local directory alike; only the small config file is read.
    """
    try:
        from transformers import AutoConfig

        return AutoConfig.from_pretrained(source).model_type
    except Exception:  # noqa: BLE001 - unreadable config: fall back to the name
        return None


def _normalise(name: str) -> str:
    return name.lower().replace("_", "").replace("-", "")


def match_model_family(source: str, families: Iterable[str]) -> Optional[str]:
    """The family key *source* belongs to, by its ``model_type`` first.

    Matching the model *name* alone breaks as soon as the name stops saying
    what the model is: a snapshot at ``/Volumes/.../base_model`` or a
    fine-tune called ``acme/ppe-detector``.  The checkpoint's own
    ``model_type`` is authoritative; the name is the fallback when the config
    cannot be read or names a type with no entry.
    """
    families = list(families)
    model_type = checkpoint_model_type(source)
    if model_type:
        for family in families:
            if _normalise(family) == _normalise(model_type):
                return family

    lower = source.lower()
    for family in families:
        if family in lower:
            return family
    return None
