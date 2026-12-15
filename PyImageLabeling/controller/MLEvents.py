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
    
    def ml_predict_current(self):
        """
        Generate predictions for current image
        """
        info = self.model.ml_model_info()
        if not info["trained"]:
            QMessageBox.information(
                self.view, "Model Not Trained",
                "No model available.\n\n"
                "Either train one (ML > Train Model) or load one you saved "
                "earlier (ML > Load Model)."
            )
            return
        
        current_image_item = self.model.get_current_image_item()
        if current_image_item is None:
            return
        
        current_image_path = current_image_item.path_image
        if not current_image_path:
            return
        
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
        
        # Check capabilities. This has to come from the predictor: asking the
        # net ("model.model") said False for a DINO probe, which trains no
        # net at all, and asking the predictor for "enable_segmentation" was
        # always False because the attribute lives on the net.
        has_segmentation = info["can_segment"]
        has_detection    = info["can_detect"]

        # a large image takes a few seconds (one tile after another)
        from PyQt6.QtWidgets import QApplication
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            predictions, segmentation = self._ml_run_predictions(
                current_image_path, confidence, has_detection,
                has_segmentation)
        finally:
            QApplication.restoreOverrideCursor()

        # Update status bar
        parts = []
        if predictions:
            parts.append(f"{len(predictions)} boxes")
        if segmentation is not None and any(
                np.any(mask > 0) for mask in segmentation.values()):
            parts.append("segmentation")
        
        if parts:
            where = self._ml_model_badge(info, short=True)
            self.view.statusBar().showMessage(
                f"Generated {' + '.join(parts)} "
                f"[{where}] (confidence: {confidence:.2f})")
        else:
            self.view.statusBar().showMessage(
                f"No predictions found from {self._ml_model_badge(info, short=True)} "
                f"(confidence: {confidence:.2f})")
    
    def _ml_run_predictions(self, current_image_path, confidence,
                            has_detection, has_segmentation):
        """Predict and draw boxes and/or segmentation on the current image.
        Returns (boxes, segmentation)."""
        predictions  = []
        segmentation = None

        # Try detection prediction
        if has_detection:
            try:
                predictions = self.ml_predictor_start(current_image_path, confidence)
                if predictions:
                    self.ml_predictions_current = predictions
                    self.model.ml_visualize_predictions(predictions)
                    log.info(f"Detection: {len(predictions)} boxes")
                else:
                    ml_log("No predictions after thresholding")
            except Exception as e:
                ml_log(f"Detection prediction failed: {e}")
                import traceback; traceback.print_exc()

        # Try segmentation prediction
        if has_segmentation:
            try:
                segmentation = self.model.predict_segmentation(
                    current_image_path, confidence)
                if segmentation is not None and any(
                        np.any(mask > 0) for mask in segmentation.values()):
                    self.model.ml_visualize_segmentation(segmentation)
                    log.info("Segmentation: displayed on screen")
            except Exception as e:
                ml_log(f"Segmentation prediction failed: {e}")
                import traceback; traceback.print_exc()

        return predictions, segmentation

    def ml_accept_predictions(self):
        """
        Accept both box predictions AND segmentation.
        Clears predictions after acceptance.
        """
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
        self.ml_predictions_current = []
        if hasattr(self.model, 'ml_segmentation_pixmap'):
            self.model.ml_segmentation_pixmap = None
        self.model.ml_forget_predictions()
        self.view.statusBar().showMessage("Predictions cleared")
    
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
                self.ml_predict_current()
    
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

        if not info["trained"]:
            label.setText("ML: no model")
            label.setStyleSheet("color: gray;")
            label.setToolTip(
                "No model available.\n\n"
                "Train one with ML > Train Model, or load one you saved "
                "earlier with ML > Load Model."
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
                "Use ML > Save Trained Model to keep it."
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
    # Labels of a loaded model (model card)
    # ------------------------------------------------------------------

    def ml_resolve_model_labels(self, parent=None):
        """Point each class of the model just loaded at a project label.

        With a card, the labels are matched by name; only those the project
        lacks are asked. Without a card, the user is asked what each class
        predicts and the answers are written as the model's card.
        Returns "matched", "asked", "by_number" or None (nothing to do).
        """
        from PyImageLabeling.model.ML import ModelCard
        from PyImageLabeling.controller.settings.ModelCardDialog import (
            ModelCardDialog, MODE_WRITE, MODE_MATCH, NEW_LABEL,
        )
        model = self.model
        classes = model.ml_model_classes()        # [(class, trained id)]
        if not classes:
            return None
        project = {lid: item.get_name()
                   for lid, item in model.label_items.items()}
        card = model.ml_model_card()
        path = model.ml_model_info().get("path")

        if card is not None:
            by_class = {int(e["class"]): e for e in card["labels"]}
            matches = ModelCard.match_labels(card["labels"], project)
            if all(lid is not None for lid in matches.values()):
                model.ml_apply_label_mapping(matches)
                return "matched"
            mode = MODE_MATCH
            rows = []
            for cls, _ in classes:
                entry = by_class[cls]
                rows.append((cls, f"'{entry['name']}'",
                             matches.get(cls), entry["name"],
                             entry.get("color")
                             and self._ml_qcolor(entry["color"])))
        else:
            mode = MODE_WRITE
            guess = ModelCard.guess_by_number(classes, project)
            rows = [(cls, f"Label {lid} when trained",
                     guess[cls], "", None) for cls, lid in classes]

        dialog = ModelCardDialog(
            parent if parent is not None else self.view, mode, path,
            self._ml_model_summary(), rows, project)
        if not dialog.exec():
            # as before cards: each class goes to the label with its number
            missing = [lid for _, lid in classes if lid not in project]
            if missing:
                self._ml_status_message(
                    "Model loaded without matching its labels: "
                    f"label(s) {', '.join(map(str, missing))} are not in "
                    "this project, their predictions are dropped.")
            return "by_number"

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
            item = model.label_items.get(lid)
            card_labels.append({
                "class": cls, "label_id": trained_ids[cls],
                "name": project[lid],
                "color": item.get_color() if item else None})
        model.ml_apply_label_mapping(mapping)

        if mode == MODE_WRITE and path:
            new_card = ModelCard.build_card(
                card_labels, notes=dialog.notes(),
                training=ModelCard.training_summary(model))
            new_card["written_by"] = "user, for a model without card"
            try:
                ModelCard.write_card(path, new_card)
                model.ml_set_model_card(new_card)
            except OSError as e:
                QMessageBox.warning(
                    self.view, "Model card not saved",
                    "The labels are used for now, but the card could not be "
                    f"written next to the model:\n{e}")
        return "asked"

    @staticmethod
    def _ml_qcolor(rgb):
        from PyQt6.QtGui import QColor
        try:
            return QColor(*[int(c) for c in rgb[:3]])
        except (TypeError, ValueError):
            return None

    def _ml_model_summary(self):
        """One line on the live model, for the card dialog."""
        from PyImageLabeling.model.ML import ModelCard
        info = self.model.ml_model_info()
        summary = ModelCard.training_summary(self.model)
        parts = [info.get("kind") or "model"]
        tiles = summary.get("tiles")
        if tiles:
            parts.append(f"tiles {tiles.get('tile_size')} px")
        n = len(self.model.ml_model_classes())
        parts.append(f"{n} class{'es' if n > 1 else ''} + background")
        if "validation_miou" in summary:
            parts.append(f"validation mIoU {summary['validation_miou']:.2f}")
        return " · ".join(parts)

    def _ml_status_message(self, text):
        try:
            self.view.statusBar().showMessage(text, 10000)
        except (AttributeError, RuntimeError):
            pass
