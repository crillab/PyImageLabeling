"""Model card: what a model file predicts, in words.

A .pth only knows its labels by number (the id each label had in the project
it was trained in). Opened in another project, label 2 may be something else
entirely, and its predictions would land on the wrong label without a word.

The card is a small JSON file next to the model, ``<model>.pth.json``. It
names every label the model predicts (name and colour), and keeps a short,
human-readable summary of how the model was trained. When a model is loaded,
its labels are matched to the project's labels by name. A model without a
card (trained elsewhere, or before cards existed) still loads; the app then
asks the user to write one.

The card is never written inside the .pth: the model file is left untouched.
"""
import datetime
import json
import os

from PyImageLabeling.logging_setup import get_logger

log = get_logger("ml.model_card")

CARD_FORMAT = "pyimagelabeling-model-card"
CARD_VERSION = 1
BACKGROUND_LABEL = 255


def card_path(model_path):
    """The card of a model file: the same path, with .json appended."""
    return f"{model_path}.json"


def model_classes(class_to_label_id):
    """[(class, label id when trained)] of the labels a model predicts,
    background left out, in class order."""
    out = []
    for cls, lid in (class_to_label_id or {}).items():
        try:
            cls, lid = int(cls), int(lid)
        except (TypeError, ValueError):
            continue
        if lid != BACKGROUND_LABEL:
            out.append((cls, lid))
    return sorted(out)


def _color_list(color):
    """[r, g, b] from a QColor, a list or a tuple; None if unreadable."""
    if color is None:
        return None
    if hasattr(color, "red"):
        return [int(color.red()), int(color.green()), int(color.blue())]
    try:
        r, g, b = (int(c) for c in list(color)[:3])
        return [r, g, b]
    except (TypeError, ValueError):
        return None


def _card_label(entry):
    out = {"class": int(entry["class"]),
           "label_id": int(entry["label_id"]),
           "name": str(entry["name"]),
           "color": _color_list(entry.get("color"))}
    if entry.get("validation_iou") is not None:
        out["validation_iou"] = float(entry["validation_iou"])
    return out


def build_card(labels, notes="", training=None, image_filter=""):
    """A card dict.

    labels: [{"class", "label_id", "name", "color", "validation_iou"
    (optional)}] (color: QColor or [r, g, b]); training: short summary of how the model was trained;
    image_filter: the images the model is meant for (text their names
    contain, as the Images column of the Models window), "" = all.
    """
    return {
        "format": CARD_FORMAT,
        "version": CARD_VERSION,
        "written": datetime.datetime.now().isoformat(timespec="seconds"),
        "labels": [_card_label(entry) for entry in labels],
        "notes": notes or "",
        "training": dict(training or {}),
        "image_filter": image_filter or "",
    }


def validate_card(card, class_to_label_id=None):
    """The card if it can be used, else None.

    With class_to_label_id (the model's own mapping), the card must name
    exactly the classes the model predicts: a card copied next to another
    model must not relabel it.
    """
    if not isinstance(card, dict) or card.get("format") != CARD_FORMAT:
        return None
    labels = card.get("labels")
    if not isinstance(labels, list) or not labels:
        return None
    try:
        classes = sorted(int(e["class"]) for e in labels)
        for e in labels:
            int(e["label_id"])
            if not str(e["name"]).strip():
                return None
    except (KeyError, TypeError, ValueError):
        return None
    if len(set(classes)) != len(classes):
        return None
    if class_to_label_id is not None:
        expected = [cls for cls, _ in model_classes(class_to_label_id)]
        if classes != expected:
            return None
    if not isinstance(card.get("image_filter", ""), str):
        card["image_filter"] = ""
    return card


def card_filter(card):
    """The image filter a card proposes ("" = all images)."""
    return str((card or {}).get("image_filter") or "").strip()


def read_card(model_path, class_to_label_id=None):
    """The card next to a model file, or None (absent, unreadable, or not
    the card of this model)."""
    path = card_path(model_path)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            card = json.load(f)
    except (OSError, ValueError) as e:
        log.warning(f"Unreadable model card {path}: {e}")
        return None
    card = validate_card(card, class_to_label_id)
    if card is None:
        log.warning(f"Model card {path} does not describe this model: "
                    "ignored")
    return card


def write_card(model_path, card):
    """Write the card next to the model (through a temporary file, so a
    failed write never leaves half a card). Returns its path."""
    path = card_path(model_path)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(card, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)
    return path


def _key(name):
    return " ".join(str(name).split()).casefold()


def match_labels(card_labels, project_labels):
    """{class: project label id or None}: each label of the card matched to
    the project label with the same name (case and spacing ignored).

    project_labels: {label id: name}.
    """
    by_name = {}
    for lid, name in project_labels.items():
        by_name.setdefault(_key(name), lid)
    return {int(e["class"]): by_name.get(_key(e["name"]))
            for e in card_labels}


def guess_by_number(classes, project_labels):
    """{class: project label id or None} for a model without card: the
    project label with the number the label had when trained, as before
    cards existed."""
    return {cls: (lid if lid in project_labels else None)
            for cls, lid in classes}


def training_summary(predictor):
    """Short description of a trained predictor, for the card."""
    net = getattr(predictor, "model", None)
    probe = getattr(predictor, "probe", None)
    out = {}
    if net is not None:
        out["backbone"] = getattr(net, "backbone_name", None)
        if getattr(net, "enable_segmentation", False):
            out["decoder"] = getattr(net, "seg_decoder", None)
    elif probe is not None:
        out["backbone"] = "DINOv2 linear probe"
    out["mode"] = getattr(predictor, "training_mode", None)
    tiling = getattr(predictor, "tiling", None)
    if tiling:
        out["tiles"] = dict(tiling)
    else:
        out["image_size"] = getattr(predictor, "image_size", None)
    metrics = getattr(predictor, "val_metrics", None) or {}
    if "seg_miou" in metrics:
        out["validation_miou"] = round(float(metrics["seg_miou"]), 4)
    return {k: v for k, v in out.items() if v is not None}
