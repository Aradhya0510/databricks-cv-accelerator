"""Attach human-readable class names to a model config.

``id2label`` / ``label2id`` ride along with ``save_pretrained``, so setting
them once at model construction is all it takes for the serving wrappers to
return real class names instead of ``LABEL_0``.  Without this the label
information is known at training time and then thrown away.
"""

from __future__ import annotations

from typing import List, Optional


def apply_label_names(
    model,
    class_names: Optional[List[str]],
    num_classes: int,
) -> None:
    """Set ``id2label`` / ``label2id`` on *model*'s config, in place.

    Does nothing when *class_names* is absent, leaving whatever the checkpoint
    shipped with.  When present it must already match *num_classes* — the
    config schema enforces that, so a mismatch here is a programming error.
    """
    if not class_names:
        return

    if len(class_names) != num_classes:
        raise ValueError(
            f"class_names has {len(class_names)} entries but num_classes is "
            f"{num_classes}"
        )

    model.config.id2label = {i: name for i, name in enumerate(class_names)}
    model.config.label2id = {name: i for i, name in enumerate(class_names)}


def label_names_from_config(model_config, num_classes: int) -> List[str]:
    """Read class names back off a model config, falling back to indices."""
    id2label = getattr(model_config, "id2label", None) or {}
    return [str(id2label.get(i, i)) for i in range(num_classes)]


def adopt_dataset_class_names(model, model_cfg, dataset) -> Optional[List[str]]:
    """Use the class names the training data carries when the config has none.

    An ImageFolder's subdirectory names and a Hub dataset's ``ClassLabel``
    names define what label id *i* means; written into the model config they
    are what serving returns.  They used to be discarded unless repeated by
    hand as ``model.class_names``.

    Returns the names adopted, or ``None`` when nothing changed.
    """
    names = list(getattr(dataset, "class_names", None) or [])
    if not names:
        return None

    num_classes = model_cfg.num_classes
    if len(names) > num_classes:
        raise ValueError(
            f"The training data has {len(names)} classes but model.num_classes "
            f"is {num_classes}: labels {num_classes}..{len(names) - 1} would be "
            f"out of range. Set num_classes to {len(names)}."
        )

    if model_cfg.class_names:
        if list(model_cfg.class_names) != names:
            print(
                f"Note: model.class_names {list(model_cfg.class_names)} differ "
                f"from the dataset's {names}; using the config's."
            )
        return None

    if len(names) != num_classes:
        print(
            f"Note: the data names {len(names)} classes but num_classes is "
            f"{num_classes}; class names not applied to the model."
        )
        return None

    apply_label_names(model, names, num_classes)
    model_cfg.class_names = names
    return names
