"""The models of a project, several of which can predict together.

The predictor holds one "live" model (MLPredictor attributes). The list
keeps, for every model, its file, the project label each of its classes
predicts, an optional filter on the image names, and - while it is in
memory - its state, swapped into the predictor when it is needed.

Weights are only read when a model is first used, and only a few models stay
in memory (``ml.models_in_memory`` in parameters.json, default 2).

The list of a project is kept in ``models.json`` in its folder.
"""
import fnmatch
import gc
import json
import os
import uuid

import torch

from PyImageLabeling.logging_setup import get_logger
from PyImageLabeling.model.ML import ModelCard

log = get_logger("ml.model_list")

MODELS_FILE = "models.json"
MODELS_FOLDER = "models"
DEFAULT_IN_MEMORY = 2


class ModelLoadError(RuntimeError):
    pass


def peek_model_file(path):
    """What a model file predicts, without building the network: its
    classes, backbone and tiles. Raises on an unreadable file."""
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True,
                        mmap=True)
    except RuntimeError:
        # mmap needs the zip format of torch >= 1.6
        ck = torch.load(path, map_location="cpu", weights_only=True)
    try:
        probe = ck.get("probe")
        mapping = (probe or {}).get("class_to_label_id") \
            if probe is not None else ck.get("class_to_label_id")
        info = {
            "class_to_label_id": {int(k): int(v)
                                  for k, v in (mapping or {}).items()},
            "backbone": ("DINOv2 linear probe" if probe is not None
                         else ck.get("backbone_name")),
            "probe": probe is not None,
            "decoder": ck.get("seg_decoder"),
            "tiles": ck.get("tiling"),
            "image_size": ck.get("image_size"),
            "mode": ck.get("training_mode"),
        }
    finally:
        del ck
    return info


def peek_summary(info):
    """Training summary for a card, from peek_model_file."""
    out = {"backbone": info.get("backbone"), "decoder": info.get("decoder"),
           "mode": info.get("mode")}
    if info.get("tiles"):
        out["tiles"] = dict(info["tiles"])
    else:
        out["image_size"] = info.get("image_size")
    return {k: v for k, v in out.items() if v is not None}


def _patterns(text):
    """Patterns of an image filter: ';'-separated, a bare word matches
    anywhere in the name."""
    out = []
    for part in (text or "").split(";"):
        part = part.strip().casefold()
        if not part:
            continue
        if not any(c in part for c in "*?["):
            part = f"*{part}*"
        out.append(part)
    return out


class ModelEntry:
    """One model of the list."""

    def __init__(self, path=None, name=None):
        self.id = uuid.uuid4().hex
        self.path = os.path.abspath(path) if path else None
        if name is None:
            name = (os.path.splitext(os.path.basename(path))[0] if path
                    else "Trained model (not saved)")
        self.name = name
        self.active = True
        self.filter = ""
        self.classes = []        # [(class, label id when trained)]
        self.mapping = None      # {class: project label id}; None = to ask
        self.card = None
        self.info = {}           # peek_model_file / training summary
        self.state = None        # predictor state while in memory
        self.error = None
        self.last_used = 0

    @property
    def unsaved(self):
        return self.path is None

    @property
    def loaded(self):
        return self.state is not None

    def matches(self, image_path):
        patterns = _patterns(self.filter)
        if not patterns:
            return True
        name = os.path.basename(image_path or "").casefold()
        return any(fnmatch.fnmatchcase(name, p) for p in patterns)

    def label_ids(self):
        """Project label ids its classes predict, in class order."""
        if not self.mapping:
            return []
        return [self.mapping[c] for c, _ in self.classes
                if c in self.mapping]


class ModelList:

    def __init__(self, predictor):
        self.predictor = predictor
        self.entries = []
        self.current = None      # the entry whose state is live
        self._clock = 0

    # ------------------------------------------------------------------

    def in_memory_limit(self):
        try:
            from PyImageLabeling.model.Utils import Utils
            value = int(Utils.load_parameters().get("ml", {}).get(
                "models_in_memory", DEFAULT_IN_MEMORY))
        except Exception:
            value = DEFAULT_IN_MEMORY
        return max(1, value)

    def find(self, path):
        path = os.path.abspath(path)
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None

    def add(self, entry):
        self.entries.append(entry)
        return entry

    def remove(self, entry):
        if entry is self.current:
            self.predictor.ml_clear_trained_state()
            self.current = None
        entry.state = None
        if entry in self.entries:
            self.entries.remove(entry)
        self._free_memory()

    def clear(self, keep_unsaved=True):
        """Forget the models (opening another project). A trained model not
        saved yet is kept: it exists nowhere else."""
        for entry in list(self.entries):
            if keep_unsaved and entry.unsaved:
                continue
            self.remove(entry)

    def active_for(self, image_path):
        return [e for e in self.entries
                if e.active and e.matches(image_path)]

    # ------------------------------------------------------------------
    # Swapping models in and out of the predictor
    # ------------------------------------------------------------------

    def _keep_current(self):
        """Save the live state into its entry before swapping it out (the
        thresholds may have changed meanwhile)."""
        cur = self.current
        if cur is not None and cur.state is not None \
                and self.predictor.trained:
            cur.state = self.predictor.ml_capture_model_state()
            self.predictor.ml_park_model()

    def activate(self, entry):
        """Make `entry` the live model of the predictor, reading its file
        if it is not in memory. Raises ModelLoadError."""
        self._clock += 1
        entry.last_used = self._clock
        if entry is self.current and entry.state is not None \
                and self.predictor.trained:
            return
        self._keep_current()
        self.current = None          # parked: set again once entry is live
        if entry.state is not None:
            self.predictor.ml_restore_model_state(entry.state)
            try:
                self.predictor.ml_unpark_model()
            except MemoryError as e:
                raise ModelLoadError(f"{entry.name}: {e}") from None
        else:
            if entry.unsaved:
                raise ModelLoadError(f"{entry.name}: not in memory any more")
            if not os.path.isfile(entry.path):
                entry.error = "file not found"
                raise ModelLoadError(f"{entry.name}: file not found")
            if not self.predictor.load_model_file(entry.path):
                reason = (getattr(self.predictor, "ml_load_error", None)
                          or "see the log")
                entry.error = f"could not be loaded ({reason})"
                raise ModelLoadError(f"{entry.name}: could not be loaded "
                                     f"({reason})")
            entry.error = None
            if entry.mapping:
                self.predictor.ml_apply_label_mapping(entry.mapping)
            entry.state = self.predictor.ml_capture_model_state()
        self.current = entry
        self._evict()

    def _evict(self):
        """Keep at most in_memory_limit() models in memory (an unsaved one
        is never dropped: it exists nowhere else)."""
        limit = self.in_memory_limit()
        loaded = [e for e in self.entries if e.state is not None]
        droppable = sorted((e for e in loaded
                            if not e.unsaved and e is not self.current),
                           key=lambda e: e.last_used)
        dropped = False
        while len(loaded) > limit and droppable:
            victim = droppable.pop(0)
            victim.state = None
            loaded.remove(victim)
            dropped = True
        if dropped:
            self._free_memory()

    @staticmethod
    def _free_memory():
        gc.collect()
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def set_trained(self):
        """The model the predictor just trained joins the list, in place of
        the previous unsaved one."""
        for entry in [e for e in self.entries if e.unsaved]:
            entry.state = None
            self.entries.remove(entry)
        entry = ModelEntry()
        entry.classes = self.predictor.ml_model_classes()
        entry.mapping = {c: l for c, l in entry.classes}
        entry.info = ModelCard.training_summary(self.predictor)
        entry.state = self.predictor.ml_capture_model_state()
        self._clock += 1
        entry.last_used = self._clock
        self.entries.insert(0, entry)
        self.current = entry
        self._evict()
        return entry

    def mark_saved(self, entry, path):
        entry.path = os.path.abspath(path)
        entry.name = os.path.splitext(os.path.basename(path))[0]
        entry.card = self.predictor.ml_model_card()
        if entry is self.current:
            entry.state = self.predictor.ml_capture_model_state()

    # ------------------------------------------------------------------
    # models.json of the project
    # ------------------------------------------------------------------

    def to_json(self, project_dir, label_names):
        models = []
        for entry in self.entries:
            if entry.unsaved:
                continue
            path = entry.path
            try:
                rel = os.path.relpath(path, project_dir)
                if not rel.startswith(".."):
                    path = rel
            except ValueError:
                pass
            models.append({
                "path": path,
                "active": bool(entry.active),
                "filter": entry.filter,
                "labels": [
                    {"class": c, "label_id": lid,
                     "name": label_names.get(lid, "")}
                    for c, lid in sorted((entry.mapping or {}).items())],
            })
        return {"version": 1, "models": models}

    def write(self, project_dir, label_names):
        if not project_dir or not os.path.isdir(project_dir):
            return None
        path = os.path.join(project_dir, MODELS_FILE)
        data = self.to_json(project_dir, label_names)
        if not data["models"] and not os.path.exists(path):
            return None
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, path)
        return path

    def read(self, project_dir, label_names):
        """Add the models listed in the project's models.json. Returns the
        paths that could not be read. The labels are matched by id when the
        name still agrees, else by name; a class left unmatched makes the
        entry's mapping None (asked before its first use)."""
        problems = []
        path = os.path.join(project_dir or "", MODELS_FILE)
        if not project_dir or not os.path.isfile(path):
            return problems
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError) as e:
            log.warning(f"Unreadable {path}: {e}")
            return [path]
        by_name = {" ".join(n.split()).casefold(): lid
                   for lid, n in label_names.items()}
        for item in data.get("models", []):
            model_path = item.get("path")
            if not model_path:
                continue
            if not os.path.isabs(model_path):
                model_path = os.path.join(project_dir, model_path)
            if self.find(model_path) is not None:
                continue
            try:
                info = peek_model_file(model_path)
            except Exception as e:
                log.warning(f"Model {model_path} not readable: {e}")
                problems.append(model_path)
                continue
            entry = ModelEntry(model_path)
            entry.info = info
            entry.classes = ModelCard.model_classes(info["class_to_label_id"])
            entry.card = ModelCard.read_card(model_path,
                                             info["class_to_label_id"])
            entry.active = bool(item.get("active", True))
            entry.filter = str(item.get("filter", "") or "")
            mapping = {}
            for lab in item.get("labels", []):
                try:
                    cls, lid = int(lab["class"]), int(lab["label_id"])
                except (KeyError, TypeError, ValueError):
                    continue
                name = " ".join(str(lab.get("name", "")).split()).casefold()
                if lid in label_names and (
                        not name or " ".join(
                            label_names[lid].split()).casefold() == name):
                    mapping[cls] = lid
                elif name in by_name:
                    mapping[cls] = by_name[name]
            classes = {c for c, _ in entry.classes}
            entry.mapping = mapping if set(mapping) == classes else None
            self.add(entry)
        return problems
