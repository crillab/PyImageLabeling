from PyQt6.QtWidgets import QMessageBox, QProgressDialog
from PyQt6.QtCore import Qt
import os
import numpy as np

from PyImageLabeling.controller.Events import Events
from PyImageLabeling.model.ML.MLPredictor import ml_log
from PyImageLabeling.controller.settings.MLSetting import MLSetting
from PyImageLabeling.logging_setup import get_logger

log = get_logger("ml.events")

class MLEvents(Events):
    def __init__(self):
        super().__init__()
        self.ml_predictions_current = []  # Current predictions for active image

    def ml_predictor_start(self, image_path, confidence_threshold=0.7):
        return self.model.predict_image(image_path, confidence_threshold)

    def ml_train_model(self):
        """Train the ML model on current annotations (detection + segmentation)"""
        log.info("STARTING ML TRAINING")
        try:
            from PyImageLabeling.model.SAM.debug_log import log_state
            log_state("ml_train_model: start")
        except Exception:
            pass

        # Use paths chosen in settings, fallback to all paths
        selected_paths = getattr(self, '_ml_selected_image_paths', None)

        # ----------------------------------------------------------------
        # Quick data check before committing to training, and before
        # dropping the current model (a refused training keeps it). Images
        # are not loaded for it any more: the training reads the masks of
        # the images that are not loaded from their files.
        # ----------------------------------------------------------------
        n_detection, n_segmentation = self.model.ml_training_image_counts(
            selected_paths)
        log.info(f"Found: {n_detection} detection images, "
                 f"{n_segmentation} segmentation images")

        # the heads enabled in ML > Settings (read as train_model will)
        self.model._apply_ml_params()
        use_detection    = self.model.enable_detection
        use_segmentation = self.model.enable_segmentation
        if not (use_detection or use_segmentation):
            QMessageBox.warning(
                self.view, "Nothing to Train",
                "Both the detection and the segmentation heads are disabled."
                "\n\nEnable at least one in ML > Settings.")
            return

        usable = ((n_detection if use_detection else 0)
                  + (n_segmentation if use_segmentation else 0))
        chosen = self.model.ml_chosen_label_ids()
        if chosen is not None and not chosen:
            QMessageBox.warning(
                self.view, "Nothing to Train",
                "No label is chosen.\n\nChoose at least one in ML > "
                "Settings (Labels to Learn).")
            return
        if usable < 1:
            off = " (head disabled in ML > Settings)"
            first = ("None of the labels chosen in ML > Settings is "
                     "annotated on the selected images."
                     if chosen is not None else
                     "Please annotate at least 1 image before training.")
            QMessageBox.warning(
                self.view, "Insufficient Data",
                f"{first}\n\n"
                f"Found:\n"
                f"  - {n_detection} images with geometric shapes"
                f"{'' if use_detection else off}\n"
                f"  - {n_segmentation} images with painted pixels"
                f"{'' if use_segmentation else off}"
            )
            return

        # uncertainties depend on weights: drop cached active-learning ranking
        try:
            self._al_ranking = None
            self._al_pos = -1
        except Exception:
            pass

        self.ml_predictions_current = []
        if hasattr(self.model, 'ml_segmentation_pixmap'):
            self.model.ml_segmentation_pixmap = None
        if hasattr(self.model, 'ml_clear_predictions_visual'):
            self.model.ml_clear_predictions_visual()

        if hasattr(self.model, 'ml_clear_trained_state'):
            self.model.ml_clear_trained_state()
        # reflect "training, no model yet" immediately instead of leaving a
        # stale green badge from the model that was there before
        self.ml_update_status()

        # Training progress is handled inside model.train_model() via its
        # own modal QProgressDialog + QThread — just call it directly.
        try:
            self.model.train_model(selected_paths)
            self.ml_update_status()
            try:
                from PyImageLabeling.model.SAM.debug_log import log_state
                log_state("ml_train_model: done")
            except Exception:
                pass
        except Exception as e:
            try:
                from PyImageLabeling.model.SAM.debug_log import log_state
                log_state(f"ml_train_model: FAILED {type(e).__name__}: {e}")
            except Exception:
                pass
            QMessageBox.critical(
                self.view, "Training Failed",
                f"Failed to train model:\n{str(e)}\n\nCheck console for details."
            )
    
    def ml_predict_current(self, ask=True):
        """Predict on the current image with every active model of the
        list whose image filter accepts it; their predictions are merged
        (a pixel predicted by any of them is kept).

        When every checked model (two or more) accepts the image, no filter
        told them apart: the user picks the ones to use (ask=False, for a
        new confidence, keeps the last choice on this image)."""
        from PyImageLabeling.model.ML.ModelList import ModelLoadError
        lst = self.ml_model_list
        # a live model outside the list (set up by code): used as before
        live_only = not lst.entries and self.model.ml_model_info()["trained"]
        if not lst.entries and not live_only:
            QMessageBox.information(
                self.view, "No Model",
                "No model available.\n\n"
                "Train one (Train Model) or add one you saved earlier "
                "(Models…).")
            return

        current_image_item = self.model.get_current_image_item()
        if current_image_item is None:
            return
        current_image_path = current_image_item.path_image
        if not current_image_path:
            return

        entries = [None] if live_only else lst.active_for(current_image_path)
        if not entries:
            QMessageBox.information(
                self.view, "No Active Model",
                "No active model predicts on this image: check the models "
                "and their image filters in Models….")
            return
        if not live_only and len(entries) > 1 and \
                len(entries) == sum(1 for e in lst.entries if e.active):
            last_path, last = getattr(self, "_ml_models_chosen", (None, []))
            if not ask and last_path == current_image_path:
                entries = [e for e in entries if e in last] or entries
            else:
                from PyImageLabeling.controller.settings.ModelsDialog import (
                    ChooseModelsDialog)
                entries = ChooseModelsDialog.ask(
                    self.view, entries, self._ml_entry_labels,
                    os.path.basename(current_image_path))
                if not entries:
                    return
            self._ml_models_chosen = (current_image_path, list(entries))

        # labels left to match (the project's labels changed since)
        asked = False
        for entry in entries:
            if entry is not None and entry.mapping is None:
                entry.mapping = self.ml_models_resolve_labels(entry)
                asked = True
        if asked:
            self.ml_models_changed()

        # clear old predictions FIRST (a prediction that finds nothing must
        # not leave the previous one to Accept)
        self.model.ml_forget_predictions()
        self.ml_predictions_current = []
        if hasattr(self.model, 'ml_segmentation_pixmap'):
            self.model.ml_segmentation_pixmap = None
        self.model.ml_predictions_image = current_image_path

        confidence = self.view.ml_confidence_slider.value() / 100.0
        self.view.statusBar().showMessage(
            f"Generating predictions (confidence: {confidence:.2f})...")

        # a large image takes a few seconds (one tile after another), a
        # model not in memory a few more to load: a progress window, which
        # can cancel
        from PyQt6.QtWidgets import QApplication
        from PyImageLabeling.model.ML.MLPredictor import PredictionCancelled
        predictions, segmentation = [], {}
        used, failed = [], []
        progress = _PredictionProgress(self.view, len(entries))
        self.model.ml_progress = progress.tiles
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            for i, entry in enumerate(entries):
                name = (entry.name if entry is not None else
                        self._ml_model_badge(self.model.ml_model_info(),
                                             short=True))
                loading = entry is not None and entry.state is None
                progress.start_model(i, name, loading)
                try:
                    if entry is not None:
                        lst.activate(entry)
                except ModelLoadError as e:
                    failed.append(str(e))
                    continue
                progress.start_model(i, name, False)
                # capabilities come from the predictor: asking the net said
                # False for a DINO probe, which trains no net at all
                info = self.model.ml_model_info()
                boxes, seg = self._ml_compute_predictions(
                    current_image_path, confidence, info["can_detect"],
                    info["can_segment"])
                predictions.extend(boxes)
                for label_id, mask in (seg or {}).items():
                    if label_id in segmentation:
                        segmentation[label_id] = np.maximum(
                            segmentation[label_id], mask)
                    else:
                        segmentation[label_id] = mask
                used.append(name)
        except PredictionCancelled:
            self.model.ml_predictions_image = None
            self.ml_review_end()
            self.view.statusBar().showMessage("Prediction cancelled")
            return
        finally:
            self.model.ml_progress = None
            progress.close()
            QApplication.restoreOverrideCursor()
            self.ml_models_refresh_panel()

        if predictions:
            self.ml_predictions_current = predictions
            self.model.ml_visualize_predictions(predictions)
        has_seg = any(np.any(mask > 0) for mask in segmentation.values())
        if has_seg:
            self.model.ml_visualize_segmentation(segmentation)

        parts = []
        if predictions:
            parts.append(f"{len(predictions)} boxes")
        if has_seg:
            parts.append("segmentation")
        where = ", ".join(used) or "no model"
        if parts:
            message = (f"Generated {' + '.join(parts)} [{where}] "
                       f"(confidence: {confidence:.2f})")
        else:
            message = (f"No predictions found from {where} "
                       f"(confidence: {confidence:.2f})")
        if failed:
            message += " — not used: " + "; ".join(failed)
        self.view.statusBar().showMessage(message)
        if parts:
            self.ml_review_start()
        else:
            self.ml_review_end()

    def _ml_compute_predictions(self, current_image_path, confidence,
                                has_detection, has_segmentation):
        """Boxes and segmentation of the live model on an image, not drawn.
        Returns (boxes, {label id: mask})."""
        predictions  = []
        segmentation = None

        if has_detection:
            try:
                predictions = self.ml_predictor_start(
                    current_image_path, confidence) or []
                log.info(f"Detection: {len(predictions)} boxes")
            except Exception as e:
                ml_log(f"Detection prediction failed: {e}")
                import traceback; traceback.print_exc()

        if has_segmentation:
            try:
                segmentation = self.model.predict_segmentation(
                    current_image_path, confidence)
            except Exception as e:
                ml_log(f"Segmentation prediction failed: {e}")
                import traceback; traceback.print_exc()

        return predictions, segmentation

    def ml_accept_predictions(self):
        """
        Accept both box predictions AND segmentation.
        Clears predictions after acceptance.
        """
        self.ml_review_end()
        accepted_boxes        = 0
        accepted_segmentation = False

        # predictions made on another image (or cleared) are not accepted:
        # changing image clears the scene, not the predictions
        if not self.model.ml_predictions_are_current():
            self.ml_predictions_current = []
            self.model.ml_forget_predictions()
        
        # Accept bounding boxes
        if self.ml_predictions_current:
            accepted_boxes = self.model.ml_accept_predictions(
                self.ml_predictions_current)
            self.ml_predictions_current = []
        
        # Accept segmentation
        if (hasattr(self.model, 'ml_segmentation_predictions') and 
                self.model.ml_segmentation_predictions is not None and
                len(self.model.ml_segmentation_predictions) > 0):
            accepted_segmentation = self.model.ml_accept_segmentation()
        
        # Clear ALL predictions from scene
        self.model.ml_clear_predictions_visual()
        
        if accepted_boxes == 0 and not accepted_segmentation:
            QMessageBox.information(
                self.view, "No Predictions",
                "No predictions to accept. Generate predictions first.")
            return
        
        self.ml_update_stats(immediate=True)

        message_parts = []
        if accepted_boxes > 0:
            message_parts.append(f"{accepted_boxes} boxes")
        if accepted_segmentation:
            message_parts.append("segmentation")
        
        self.view.statusBar().showMessage(
            f"Accepted {' and '.join(message_parts)} as permanent annotations")
    
    def ml_clear_predictions(self):
        """Clear all predictions from current image"""
        self.ml_review_end()
        self.ml_predictions_current = []
        if hasattr(self.model, 'ml_segmentation_pixmap'):
            self.model.ml_segmentation_pixmap = None
        self.model.ml_forget_predictions()
        self.view.statusBar().showMessage("Predictions cleared")
    
    # ------------------------------------------------------------------
    # Review of a prediction: Accept / Reject panel over the image
    # ------------------------------------------------------------------

    ml_review_active = False

    def _ml_review_parts(self):
        panel = getattr(self, "_ml_review_panel", None)
        if panel is None:
            from PyImageLabeling.view.PredictionReviewPanel import (
                PredictionReviewGuard, PredictionReviewPanel)
            panel = PredictionReviewPanel(
                self.view.zoomable_graphics_view,
                self.ml_accept_predictions, self.ml_reject_predictions)
            self._ml_review_panel = panel
            self._ml_review_guard = PredictionReviewGuard(
                self.view, panel, self._ml_review_allowed,
                self.ml_accept_predictions, self.ml_reject_predictions,
                self.ml_review_pending)
        return self._ml_review_panel, self._ml_review_guard

    def _ml_review_allowed(self):
        """Widgets of the main window that still answer during a review:
        the image (zoom, move) and the confidence."""
        view = self.view
        return [view.zoomable_graphics_view,
                getattr(view, "ml_confidence_slider", None),
                getattr(view, "ml_show_predictions_checkbox", None)]

    def _ml_predicted_labels(self):
        """[(name, QColor)] of the labels the shown prediction paints."""
        from PyQt6.QtGui import QColor
        items = self.model.get_label_items()
        ids = [lid for lid, mask in
               (getattr(self.model, "ml_segmentation_predictions", None)
                or {}).items()
               if isinstance(mask, np.ndarray) and np.any(mask > 0)]
        out = []
        for lid in ids:
            if lid in items:
                out.append((items[lid].get_name(), items[lid].get_color()))
            else:
                out.append((f"label {lid}", QColor(255, 0, 0)))
        names = {name for name, _ in out}
        for pred in self.ml_predictions_current or []:
            name = pred[5] if len(pred) == 6 and pred[5] else "boxes"
            if name not in names:
                names.add(name)
                color = next((i.get_color() for i in items.values()
                              if i.get_name() == name), QColor(0, 100, 255))
                out.append((name, color))
        return out

    def ml_review_start(self):
        """A prediction is shown: until it is accepted or rejected, only
        zoom, move and the confidence answer (see PredictionReviewPanel)."""
        panel, guard = self._ml_review_parts()
        self.ml_review_active = True
        panel.show_for(self._ml_predicted_labels())
        guard.install()

    def ml_review_end(self):
        self.ml_review_active = False
        panel = getattr(self, "_ml_review_panel", None)
        if panel is not None:
            panel.hide()
            self._ml_review_guard.remove()

    def ml_review_pending(self):
        """True while a review is open on predictions that still exist
        (closed on the way when they were dropped by other means)."""
        if not self.ml_review_active:
            return False
        model = self.model
        if self.ml_predictions_current or (
                getattr(model, "ml_segmentation_predictions", None)
                and model.ml_predictions_are_current()):
            return True
        self.ml_review_end()
        return False

    def ml_reject_predictions(self):
        """Reject: the prediction is dropped, nothing is painted."""
        self.ml_clear_predictions()
        self.view.statusBar().showMessage("Prediction rejected")

    def ml_toggle_predictions(self, state):
        """Toggle visibility of predictions"""
        show = (state == Qt.CheckState.Checked.value)
        if show:
            self.model.ml_visualize_predictions(self.ml_predictions_current)
        else:
            self.model.ml_clear_predictions_visual()
    
    def ml_update_confidence(self, value):
        """Update confidence threshold and refresh predictions if they exist"""
        confidence = value / 100.0
        self.view.ml_confidence_label.setText(f"{confidence:.2f}")
        
        if self.model.get_current_image_item() is not None:
            should_refresh = bool(self.ml_predictions_current)
            if not should_refresh and (
                    hasattr(self.model, 'ml_segmentation_predictions') and
                    self.model.ml_segmentation_predictions):
                should_refresh = True
            if should_refresh:
                ml_log(f"Refreshing predictions with new confidence: {confidence:.2f}")
                self.ml_predict_current(ask=False)
    
    def _ml_model_badge(self, info, short=False):
        """One line saying which model is predicting and where it came from."""
        if not info["trained"]:
            return "no model"
        kind = info["kind"] or "model"
        if short:
            kind = kind.replace("DINOv2 linear probe", "DINOv2")
            kind = kind.replace(" head ", " ")
        if info["origin"] == "loaded":
            where = "loaded"
        elif info["saved"]:
            where = "trained + saved"
        else:
            where = "trained (not saved)"
        return f"{kind}, {where}"

    def ml_update_status(self):
        """Say which model is live, and whether it is only in memory.

        "ML: Trained" was ambiguous: after loading a model at startup and
        training another one, both existed and nothing on screen said which
        one answers a prediction.
        """
        info = self.model.ml_model_info()
        label = self.view.ml_status_label

        lst = getattr(self, "_ml_model_list", None)
        active = [e for e in lst.entries if e.active] if lst else []
        if len(active) > 1 or (active and not info["trained"]):
            # several models, or one not read from its file yet
            names = self.model._label_name_or_number
            label.setText(f"ML: {len(active)} model"
                          f"{'s' if len(active) > 1 else ''} active ✓")
            label.setStyleSheet("color: green;")
            label.setToolTip(
                "Predict Current uses every active model (Models…, ML "
                "panel):\n\n" + "\n".join(
                    f"• {e.name}"
                    + (" (not saved)" if e.unsaved else "")
                    + (f" → {', '.join(names(l) for l in e.label_ids())}"
                       if e.mapping else "")
                    + (f"  [images: {e.filter}]" if e.filter else "")
                    for e in active))
            self._ml_show_stats()
            return

        if not info["trained"]:
            label.setText("ML: no model")
            label.setStyleSheet("color: gray;")
            label.setToolTip(
                "No model available.\n\n"
                "Train one with ML > Train Model, or load one you saved "
                "earlier with Models… (ML panel)."
            )
            self._ml_show_stats()
            return

        if info["origin"] == "loaded":
            text = f"ML: loaded ✓ {info['kind']}"
            tooltip = (
                "Predictions come from the model you loaded:\n"
                f"{info['path']}\n\n"
                "A new training replaces it, and is NOT written back to that "
                "file unless you save it explicitly."
            )
        elif info["saved"]:
            text = f"ML: trained ✓ {info['kind']} · saved"
            tooltip = (
                "Predictions come from the model you trained in this session, "
                "which you then saved.\n\n"
                f"{info['kind']}\n"
                f"Saved to: {info['path']}\n\n"
                "A new training replaces it. That new model is NOT written "
                "back to this file unless you save it again."
            )
        else:
            text = (f"ML: trained ✓ {info['kind']} · "
                    "not saved — in memory only")
            tooltip = (
                "Predictions come from the model you just trained.\n\n"
                f"{info['kind']}\n\n"
                "This model is not on disk: closing PyImageLabeling loses it, "
                "and starting another training discards it.\n"
                "Save it in Models… (ML panel) to keep it."
            )

        if info.get("labels"):
            tooltip += "\n\nPredicts: " + ", ".join(info["labels"])
            if not info.get("card"):
                tooltip += ("\n(no model card: labels matched by their "
                            "number when trained)")

        label.setText(text)
        label.setStyleSheet("color: green;")
        label.setToolTip(tooltip)
        self._ml_show_stats()
    
    def ml_update_stats(self, immediate=False):
        """Update the ML stats label with current annotation counts.

        Called after every brush stroke / shape, so it must stay cheap: a
        full recount of every loaded image cost ~135 ms with 20 images in
        RAM, which made the pixel tools feel laggy. Two changes:
        - per-image paint counts are cached (see
          MLPredictor._painted_label_count)
        - the label refresh is coalesced on a short timer, so a burst of
          strokes triggers one recount instead of one per stroke
        """
        timer = getattr(self, "_ml_stats_timer", None)
        if timer is None:
            from PyQt6.QtCore import QTimer
            timer = QTimer(self.view)
            timer.setSingleShot(True)
            timer.setInterval(250)
            timer.timeout.connect(self._ml_refresh_stats)
            self._ml_stats_timer = timer
        if immediate:
            timer.stop()
            self._ml_refresh_stats()
        else:
            # never refresh synchronously here: this is called from the
            # middle of brush strokes / shape commits
            timer.start()

    def ml_invalidate_stats_cache(self, path_image=None):
        """Drop cached paint counts (all images, or one)."""
        cache = getattr(self.model, "_ml_label_count_cache", None)
        if not cache:
            return
        if path_image is None:
            cache.clear()
        else:
            cache.pop(path_image, None)

    def ml_unload_image_items(self, keep=()):
        """Drop cached ImageItems (and their full-size pixmaps) from RAM.

        Propagation loads every image to paint/predict, which leaves
        hundreds of full-resolution overlay pixmaps resident. That is what
        made the pixel tools feel heavy afterwards. Images holding unsaved
        strokes are kept.
        """
        keep = set(keep)
        model = self.model
        current = getattr(model, "current_image_item", None)
        dropped = 0
        for path in list(model.image_items.keys()):
            if path in keep:
                continue
            item = model.image_items.get(path)
            if item is None or item is current:
                continue
            # Unsaved strokes live only in the overlays: dropping the item
            # lost them, and the project no longer looked modified (no
            # "save?" on closing). Keep it, as the LRU eviction does.
            try:
                if item.get_edited():
                    continue
            except Exception:
                continue
            # Remember whether this image was annotated before dropping it:
            # an unloaded image is not an unlabeled one, and active learning
            # (ml_suggest_next) would otherwise offer it again.
            try:
                model.ml_note_annotated_state(
                    path, model._image_is_annotated(item))
            except Exception:
                pass
            # End the overlay painters first. Each overlay holds an ACTIVE
            # QPainter bound to its pixmap; dropping the ImageItem lets the
            # GC destroy pixmap and painter in any order, and a painter that
            # outlives its device corrupts the heap -- the process then
            # aborts natively in the next innocent Qt call (seen inside
            # QListWidgetItem(), setIcon() and QRectF() alike).
            try:
                for overlay in item.get_labeling_overlays():
                    painter = getattr(overlay, "labeling_overlay_painter",
                                      None)
                    if painter is not None and painter.isActive():
                        painter.end()
            except Exception:
                pass
            # Drop the dict reference only. Do NOT call into the Qt scene
            # here: these background ImageItems share the live scene, and
            # touching their graphics items from this state kills the
            # process natively (0xC0000409). Their overlays were never added
            # to the scene, so simply forgetting them is enough.
            model.image_items[path] = None
            dropped += 1
        if dropped:
            self.ml_invalidate_stats_cache()
            # those images left RAM: their cached paint scan is meaningless
            try:
                model.ml_invalidate_painted_cache()
            except Exception:
                pass
        return dropped

    def _ml_refresh_stats(self):
        # the status badge and the Statistics panel (ml_update_status()
        # writes both: the panel names the model too)
        self.ml_update_status()

    def _ml_show_stats(self):
        """Write the Statistics panel: what the project holds for a
        training, and which model is live."""
        # Every image of the project: only the loaded ones used to be
        # counted, so the panel said 0 right after opening a project or
        # after a training (which released the images).
        annotated_images, total_annotations = \
            self.model.ml_annotation_counts()

        model_status = self._ml_model_badge(self.model.ml_model_info())
        lst = getattr(self, "_ml_model_list", None)
        if lst is not None and lst.entries:
            active = sum(1 for e in lst.entries if e.active)
            model_status = (f"{active} active of {len(lst.entries)} "
                            "(Models…)")

        self.view.ml_stats_label.setText(
            f"Annotated Images: {annotated_images}\n"
            f"Total Annotations: {total_annotations}\n"
            f"Model Status: {model_status}"
        )

    # ------------------------------------------------------------------
    # Active learning
    # ------------------------------------------------------------------

    def _ml_goto_file(self, path):
        """Select a file-bar row by path. Returns True if found."""
        try:
            bar = self.view.file_bar_list
            for row in range(bar.count()):
                item = bar.item(row)
                if getattr(item, "file_path", None) == path:
                    # a no-op setCurrentRow still fires selection machinery
                    # on the way through (this is what used to stack-buffer-
                    # overflow the process), so switch directly instead
                    if bar.currentItem() is not item:
                        bar.setCurrentRow(row)
                    else:
                        # already current, but the model may disagree with the
                        # bar (same-row setCurrentRow emits nothing) -- call
                        # the slot directly, it is re-entry safe
                        try:
                            self.select_image(item)
                        except AttributeError:
                            pass
                    return True
        except Exception:
            pass
        return False

    def ml_suggest_next(self):
        """Jump to the most uncertain unlabeled image (active learning).

        First call ranks all unlabeled images (cancelable); next calls
        cycle through the ranking. Annotate it, retrain, repeat.
        """
        from PyQt6.QtWidgets import QMessageBox, QProgressDialog
        from PyQt6.QtCore import Qt
        import os as _os

        if not self.model.is_trained():
            QMessageBox.information(
                self.view, "Suggest next",
                "Train the model first — suggestions need uncertainties.")
            return

        ranking = getattr(self, "_al_ranking", None)
        if not ranking:
            progress = QProgressDialog(
                "Scoring unlabeled images…", "Cancel",
                0, 1, self.view)
            progress.setWindowTitle("Active learning")
            progress.setWindowModality(Qt.WindowModality.ApplicationModal)
            progress.setMinimumDuration(0)
            progress.show()

            def _prog(done, total):
                progress.setMaximum(max(total, 1))
                progress.setLabelText(
                    f"Scoring unlabeled images… ({done} / {total})")
                progress.setValue(done)

            ranking = self.model.al_rank_unlabeled(
                progress_cb=_prog, cancel_cb=progress.wasCanceled)
            try:
                progress.close()
            except Exception:
                pass
            if not ranking:
                QMessageBox.information(
                    self.view, "Suggest next",
                    "Everything is annotated — nice work!")
                return
            self._al_ranking = ranking
            self._al_pos = -1
            top3 = ", ".join(
                f"{_os.path.basename(p)}:{s:.2f}"
                for p, s in ranking[:3])
            ml_log(f"[active-learning] top: {top3}")

        self._al_pos = (getattr(self, "_al_pos", -1) + 1) % len(ranking)
        path, score = ranking[self._al_pos]
        found = self._ml_goto_file(path)
        try:
            self.view.statusBar().showMessage(
                f"Label next ({self._al_pos + 1}/{len(ranking)}, "
                f"uncertainty {score:.2f}): {_os.path.basename(path)}"
                + ("" if found else " (not in file bar)"))
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------

    def ml_train_setting(self):
        from PyImageLabeling.controller.settings.MLSetting import MLSetting
        mlsetting = MLSetting(self.view.zoomable_graphics_view, self.model)
        if mlsetting.exec():
            self.model.num_epochs           = mlsetting.epochs_spinbox.value()
            self.model.batch_size           = mlsetting.batch_spinbox.value()
            self.model.learning_rate        = mlsetting.lr_spinbox.value()
            self.model.image_size           = mlsetting.imgsize_combo.currentData()
            self.model.enable_segmentation  = mlsetting.enable_seg_checkbox.isChecked()
            self.model.enable_detection     = mlsetting.enable_det_checkbox.isChecked()
            self.model.pretrained           = mlsetting.pretrained_checkbox.isChecked()
            self.model.confidence_threshold = mlsetting.conf_spinbox.value()
            self.model.nms_threshold        = mlsetting.nms_spinbox.value()
            # labels of the next training: None = all of them
            self.model.train_label_ids = mlsetting.chosen_label_ids()
            self.model.other_labels_as_background = \
                mlsetting.other_labels_checkbox.isChecked()
            # tiles of the next training (a trained model keeps its own)
            from PyImageLabeling.model.ML import Tiling
            self.model.tiling_mode  = mlsetting.tiling_mode()
            self.model.tile_size    = Tiling.normalize_tile_size(
                mlsetting.tile_spinbox.value())
            self.model.tile_overlap = Tiling.normalize_overlap(
                mlsetting.overlap_spinbox.value(), self.model.tile_size)
            self.model.tile_scale   = mlsetting.scale_combo.currentData()
            self.model.tile_sampling  = mlsetting.sampling_combo.currentData()
            self.model.labelled_share = mlsetting.share_spinbox.value() / 100
            self.model.seg_loss       = mlsetting.loss_combo.currentData()

            self._ml_selected_image_paths = mlsetting.selected_image_paths
            log.info(f"ML settings applied. "
                     f"{len(self._ml_selected_image_paths)} images selected for training.")

    # ------------------------------------------------------------------
    # Models of the project (ModelList, ModelsDialog, model cards)
    # ------------------------------------------------------------------

    @property
    def ml_model_list(self):
        from PyImageLabeling.model.ML.ModelList import ModelList
        lst = getattr(self, "_ml_model_list", None)
        if lst is None or lst.predictor is not self.model:
            lst = ModelList(self.model)
            self._ml_model_list = lst
        return lst

    def ml_open_models(self):
        """ML panel > Models…: the window listing the models."""
        self.all_events(self.ml_open_models.__name__)
        from PyImageLabeling.controller.settings.ModelsDialog import \
            ModelsDialog
        ModelsDialog(self.view, self).exec()
        self.ml_models_changed()

    def _ml_label_names(self):
        return {lid: item.get_name()
                for lid, item in self.model.label_items.items()}

    def ml_models_changed(self):
        """The list changed: write models.json, refresh the panel."""
        try:
            self.ml_model_list.write(self.model.project_directory(),
                                     self._ml_label_names())
        except OSError as e:
            log.warning(f"models.json not written: {e}")
        self.ml_models_refresh_panel()

    def ml_models_refresh_panel(self):
        label = getattr(self.view, "ml_models_label", None)
        lst = self.ml_model_list
        if label is not None:
            active = [e.name for e in lst.entries if e.active]
            if not lst.entries:
                text = "No model: train one, or add one in Models…"
            elif not active:
                text = f"{len(lst.entries)} model(s), none active"
            else:
                text = "Active: " + ", ".join(active)
            label.setText(text)
            label.setToolTip("\n".join(
                f"{'☑' if e.active else '☐'} {e.name}"
                + (f"  [images: {e.filter}]" if e.filter else "")
                for e in lst.entries))
        try:
            self.ml_update_status()
        except Exception:
            pass

    def ml_models_project_opened(self):
        """Another project is open: its models replace the list (a trained
        model not saved yet stays)."""
        lst = self.ml_model_list
        lst.clear(keep_unsaved=True)
        problems = lst.read(self.model.project_directory(),
                            self._ml_label_names())
        if problems:
            self._ml_status_message(
                f"{len(problems)} model(s) of models.json could not be "
                "read (moved or deleted?)")
        self.ml_models_refresh_panel()

    def ml_models_trained(self):
        """End of a training: the new model joins the list."""
        self.ml_model_list.set_trained()
        self.ml_models_refresh_panel()

    def ml_models_add(self, parent=None):
        """Add model files to the list. Returns the entries added."""
        from PyQt6.QtWidgets import QFileDialog, QApplication
        from PyImageLabeling.model.ML import ModelCard
        from PyImageLabeling.model.ML.ModelList import (
            ModelEntry, peek_model_file, MODELS_FOLDER)
        from PyImageLabeling.model.ML.MLPredictor import LOADABLE_BACKBONES
        parent = parent if parent is not None else self.view
        if not self.model.label_items and not self.model.file_paths:
            QMessageBox.information(
                parent, "No project open",
                "Open a project first: the models predict its labels.")
            return []
        start = os.path.join(self.model.project_directory(), MODELS_FOLDER)
        if not os.path.isdir(start):
            start = self.model.project_directory()
        paths, _ = QFileDialog.getOpenFileNames(
            parent, "Add Models (Ctrl+click or Shift+click to select several)",
            start, "PyTorch Model (*.pth);;All Files (*)")
        added, refused = [], []
        for path in paths:
            if self.ml_model_list.find(path) is not None:
                continue
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                info = peek_model_file(path)
            except Exception as e:
                QApplication.restoreOverrideCursor()
                refused.append(f"{os.path.basename(path)}: could not be read "
                               f"as a model ({e})")
                continue
            QApplication.restoreOverrideCursor()
            backbone = info.get("backbone")
            if not info["probe"] and backbone and backbone not in LOADABLE_BACKBONES:
                refused.append(f"{os.path.basename(path)}: uses the backbone "
                               f"'{backbone}', which this version of "
                               "PyImageLabeling does not have")
                continue
            entry = ModelEntry(path)
            entry.info = info
            entry.classes = ModelCard.model_classes(info["class_to_label_id"])
            if not entry.classes:
                refused.append(f"{os.path.basename(path)}: predicts no label")
                continue
            entry.card = ModelCard.read_card(path, info["class_to_label_id"])
            # the images the model is meant for, as its card says
            entry.filter = ModelCard.card_filter(entry.card)
            entry.mapping = self.ml_models_resolve_labels(entry, parent)
            self.ml_model_list.add(entry)
            added.append(entry)
        if added:
            self.ml_models_changed()
        if refused:
            title = ("Model not added" if len(refused) == 1
                     else f"{len(refused)} models not added")
            QMessageBox.warning(parent, title, "\n\n".join(refused))
        return added

    def ml_models_resolve_labels(self, entry, parent=None, ask_all=False):
        """{class: project label id} of a model.

        With a card, labels are matched by name and only the missing ones
        are asked. Without a card, the user is asked what each class
        predicts and the answers are written as the model's card. ask_all
        asks for every class (Labels… button), preset to the current
        mapping. Cancelling falls back on the label numbers.
        """
        from PyImageLabeling.model.ML import ModelCard
        from PyImageLabeling.model.ML.ModelList import peek_summary
        from PyImageLabeling.controller.settings.ModelCardDialog import (
            ModelCardDialog, MODE_WRITE, MODE_MATCH, MODE_EDIT, NEW_LABEL,
        )
        project = self._ml_label_names()
        classes = entry.classes
        card = entry.card
        by_class = {int(e["class"]): e for e in (card or {}).get("labels", [])}

        if card is not None:
            matches = ModelCard.match_labels(card["labels"], project)
            if not ask_all and all(l is not None for l in matches.values()):
                return matches
        else:
            matches = ModelCard.guess_by_number(classes, project)
        if ask_all and entry.mapping:
            matches = {c: (l if l in project else None)
                       for c, l in entry.mapping.items()}

        rows = []
        for cls, lid in classes:
            named = by_class.get(cls)
            if named is not None:
                caption = f"'{named['name']}'"
                new_name, new_color = named["name"], \
                    self._ml_qcolor(named.get("color") or ())
            else:
                caption = f"Label {lid} when trained"
                new_name, new_color = "", None
            rows.append((cls, caption, matches.get(cls), new_name, new_color))

        mode = MODE_EDIT if ask_all else (
            MODE_MATCH if card is not None else MODE_WRITE)
        dialog = ModelCardDialog(
            parent if parent is not None else self.view, mode,
            entry.path or entry.name, self._ml_entry_summary(entry), rows,
            project)
        if not dialog.exec():
            if ask_all and entry.mapping:
                return entry.mapping
            # as before cards: each class goes to the label with its number
            missing = [lid for _, lid in classes if lid not in project]
            if missing:
                self._ml_status_message(
                    f"{entry.name}: label(s) {', '.join(map(str, missing))} "
                    "are not in this project, their predictions are dropped.")
            return {c: l for c, l in classes}

        trained_ids = dict(classes)
        mapping, card_labels = {}, []
        for cls, choice in dialog.choices().items():
            if choice[0] == NEW_LABEL:
                label = self.add_label(choice[1], choice[2])
                lid = label.get_label_id()
                project[lid] = choice[1]
            else:
                lid = choice[1]
            mapping[cls] = lid
            item = self.model.label_items.get(lid)
            card_labels.append({
                "class": cls, "label_id": trained_ids[cls],
                "name": project[lid],
                "color": item.get_color() if item else None})

        if mode == MODE_WRITE and entry.path:
            new_card = ModelCard.build_card(
                card_labels, notes=dialog.notes(),
                training=peek_summary(entry.info),
                image_filter=entry.filter)
            new_card["written_by"] = "user, for a model without card"
            try:
                ModelCard.write_card(entry.path, new_card)
                entry.card = new_card
            except OSError as e:
                QMessageBox.warning(
                    self.view, "Model card not saved",
                    "The labels are used for now, but the card could not be "
                    f"written next to the model:\n{e}")
        return mapping

    def ml_models_set_labels(self, entry, mapping):
        """New mapping for an entry: applied to its state if in memory."""
        entry.mapping = dict(mapping)
        if entry.state is not None:
            lst = self.ml_model_list
            lst.activate(entry)
            self.model.ml_apply_label_mapping(mapping)
            entry.state = self.model.ml_capture_model_state()

    def ml_models_save(self, entry, parent=None):
        """Save a model trained in this session (one Save dialog)."""
        from PyQt6.QtWidgets import QFileDialog
        from PyImageLabeling.model.ML.ModelList import MODELS_FOLDER
        parent = parent if parent is not None else self.view
        lst = self.ml_model_list
        if entry.state is None:
            return None
        project = self.model.project_directory()
        folder = os.path.join(project, MODELS_FOLDER) if project else ""
        names = [self.model._label_name_or_number(l)
                 for l in entry.label_ids()]
        backbone = str(entry.info.get("backbone") or "model")
        suggested = "_".join(["-".join(n.split()) for n in names[:3]]
                             + [backbone.replace("/", "-")]) or "model"
        path, _ = QFileDialog.getSaveFileName(
            parent, "Save Model",
            os.path.join(folder or "", suggested + ".pth"),
            "PyTorch Model (*.pth)")
        if not path:
            return None
        if not path.endswith(".pth"):
            path += ".pth"
        directory = os.path.dirname(path)
        os.makedirs(directory, exist_ok=True)
        lst.activate(entry)
        name = os.path.splitext(os.path.basename(path))[0]
        result = self.model.save_model_file(directory, name)
        lst.mark_saved(entry, result["path"])
        if entry.filter and not result.get("card_error"):
            self.ml_models_set_filter(entry, entry.filter)
        self.ml_models_changed()
        if result.get("card_error"):
            QMessageBox.warning(
                parent, "Saved without its card",
                "The model is saved, but its card (the names of its labels) "
                f"could not be written next to it:\n{result['card_error']}")
        return result["path"]

    def _ml_entry_labels(self, entry):
        """The project labels a model of the list paints, as a text."""
        if not entry.mapping:
            return "labels asked before use"
        return ", ".join(self.model._label_name_or_number(l)
                         for l in entry.label_ids())

    def ml_models_set_filter(self, entry, text):
        """Images filter of a model (Images column), kept in the project
        (models.json) and in the model's card, so that the model brings it
        to another project."""
        from PyImageLabeling.model.ML import ModelCard
        entry.filter = (text or "").strip()
        if entry.card is not None and entry.path and not entry.unsaved \
                and ModelCard.card_filter(entry.card) != entry.filter:
            card = dict(entry.card, image_filter=entry.filter)
            try:
                ModelCard.write_card(entry.path, card)
                entry.card = card
                if self.ml_model_list.current is entry:
                    self.model.ml_set_model_card(card)
            except OSError as e:
                log.warning(f"Image filter not written in the card of "
                            f"{entry.name}: {e}")
        self.ml_models_changed()

    def ml_models_details(self, entry):
        """Text describing a model, for the Details… button."""
        from PyImageLabeling.model.ML import ModelCard
        names = [self.model._label_name_or_number(l)
                 for l in entry.label_ids()]
        lines = [f"<b>{entry.name}</b>",
                 entry.path or "trained in this session, not saved",
                 "",
                 "<b>Predicts:</b> " + (", ".join(names) or "?")]
        card = entry.card
        if card:
            lines.append("<b>Card:</b> " + ", ".join(
                e["name"] + (f" (validation IoU {e['validation_iou']:.2f})"
                             if e.get("validation_iou") is not None else "")
                for e in card["labels"]))
            if card.get("notes"):
                lines.append("<b>Notes:</b> " + card["notes"])
            if ModelCard.card_filter(card):
                lines.append("<b>Images:</b> names containing "
                             + ModelCard.card_filter(card))
        else:
            lines.append("<b>Card:</b> none (labels matched by number)")
        info = card.get("training") if card else None
        info = info or entry.info or {}
        for key in ("backbone", "decoder", "mode", "tiles", "image_size",
                    "validation_miou"):
            if info.get(key) is not None:
                lines.append(f"<b>{key.replace('_', ' ').capitalize()}:</b> "
                             f"{info[key]}")
        if entry.filter:
            lines.append(f"<b>Images:</b> {entry.filter}")
        lines.append("<b>In memory:</b> " + ("yes" if entry.loaded else "no"))
        if entry.error:
            lines.append(f"<b>Problem:</b> {entry.error}")
        return "<br>".join(lines)

    @staticmethod
    def _ml_qcolor(rgb):
        from PyQt6.QtGui import QColor
        try:
            return QColor(*[int(c) for c in rgb[:3]])
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _ml_entry_summary(entry):
        info = entry.info or {}
        parts = [str(info.get("backbone") or "model")]
        if info.get("decoder"):
            parts.append(f"{info['decoder']} decoder")
        tiles = info.get("tiles")
        if tiles:
            parts.append(f"tiles {tiles.get('tile_size')} px")
        n = len(entry.classes)
        parts.append(f"{n} label{'s' if n > 1 else ''} + background")
        return " · ".join(parts)

    def _ml_status_message(self, text):
        try:
            self.view.statusBar().showMessage(text, 10000)
        except (AttributeError, RuntimeError):
            pass


class _PredictionProgress:
    """Progress window of a prediction: one step per model, split in tiles
    as they are done. Its Cancel button raises PredictionCancelled at the
    next tile (or once the loading of a model ends)."""

    STEP = 1000

    def __init__(self, parent, models):
        self.models = max(1, models)
        self.index, self.name = 0, ""
        self.dialog = QProgressDialog("Preparing…", "Cancel", 0,
                                      self.models * self.STEP, parent)
        self.dialog.setWindowTitle("Predicting")
        self.dialog.setWindowModality(Qt.WindowModality.WindowModal)
        self.dialog.setMinimumDuration(0)
        self.dialog.setMinimumWidth(420)
        self.dialog.setAutoClose(False)
        self.dialog.setAutoReset(False)
        self.dialog.setValue(0)

    def _prefix(self):
        if self.models > 1:
            return f"Model {self.index + 1} of {self.models}: {self.name}"
        return self.name

    def _refresh(self):
        from PyQt6.QtWidgets import QApplication
        from PyImageLabeling.model.ML.MLPredictor import PredictionCancelled
        QApplication.processEvents()
        if self.dialog.wasCanceled():
            raise PredictionCancelled()

    def start_model(self, index, name, loading):
        self.index, self.name = index, name
        what = "Loading the model…" if loading else "Reading the image…"
        self.dialog.setLabelText(f"{self._prefix()}\n{what}")
        self.dialog.setValue(index * self.STEP)
        self._refresh()

    def tiles(self, done, total):
        """ml_progress callback of the predictor."""
        total = max(1, total)
        self.dialog.setLabelText(f"{self._prefix()}\nTile {done} of {total}")
        self.dialog.setValue(self.index * self.STEP
                             + int(self.STEP * done / total))
        self._refresh()

    def close(self):
        self.dialog.close()
        self.dialog.deleteLater()
