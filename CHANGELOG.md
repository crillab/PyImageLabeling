# Changelog

Each `## <version>` section becomes the text of the GitHub release of that
version: the Release workflow refuses to publish a version without one.

## Unreleased

### Added
- After a prediction, an **Accept / Reject panel** in the top-left corner of
  the image. Until the prediction is accepted or rejected (Enter / Escape
  too), the image can be zoomed and moved (left or middle button, whatever
  the tool) and the confidence changed, but the rest of the window does not
  answer: a click elsewhere makes the panel flash red. A prediction left
  pending could be painted later by mistake, or forgotten. The *Accept
  Predictions* and *Clear Predictions* buttons of the ML panel are gone (the
  panel replaces them).
- *File > Export Image…* (Ctrl+Shift+E): saves the displayed image at full
  size, as a PNG or JPEG, with the label layers shown on it and the
  prediction on screen, without accepting it: nothing is written into the
  project (an export into the project folder is refused, it would be read
  as one of its images). JPEG is much faster on very large images.
- Model cards. A model file only knew its labels by the number they had in the
  project it was trained in: loaded in a project numbered otherwise, its
  predictions landed on the wrong label, or nowhere, without a word. Saving a
  model now also writes `<model>.pth.json` next to it, with the name and
  colour of each label it predicts, the validation IoU of each label, and how
  it was trained (backbone, decoder, tiles). The model file itself is
  unchanged. When a model is loaded, its labels are matched to the project's
  labels **by name**; the labels the project lacks are asked for (pick a
  project label, or create it with the card's name and colour). A model
  without a card (saved before, or trained outside the app) asks which label
  each class predicts, preset to the label with the same number, and the
  answers are written as its card; *Later* loads it as before, by number.
  The tooltip of the ML status lists the labels the active model predicts.
- *Models…* in the ML panel, under *Train Model*: the models of the project,
  kept in `models.json` in its folder. Several models can predict together:
  *Predict Current* asks every checked model, each on the labels of its card,
  and merges their masks (a pixel predicted by any of them is kept). A model
  can be limited to the images whose name contains some text (*Images*
  column: several patterns separated by `;`, `*` and `?` allowed). *Add…*
  adds model files (their labels matched as above), *Labels…* changes which
  project label each class paints, *Details…* shows the card, *Save…* saves
  the model trained in this session (one Save dialog, in `<project>/models/`
  by default). A model is read from its file only when it first predicts, and
  at most two stay in memory (`ml.models_in_memory` in parameters.json). A new
  training joins the list, in place of the previous unsaved model. Only the
  model predicting is on the GPU (the others wait in RAM), and a model file
  is read in RAM first, so that a large encoder fits on a small GPU. Several
  files can be added at once; the ones refused are listed in one message.
  The *Images (name contains)* filter is also kept in the model's card
  (`image_filter`), so a model added to another project comes with it; an
  empty filter reads *all images*. When every checked model would predict on
  the image (no filter tells them apart), *Predict Current* asks which ones
  to use (a new confidence keeps that choice).
- Model files trained (outside the app) with the histology encoders
  Hibou-B or H-optimus-0 are loaded and predict: their architecture is built
  without download, the weights come from the file. H-optimus-0 needs the
  `timm` package. They are not offered for a training in the app.
- A prediction shows a progress window (model after model, tile after tile),
  with a *Cancel* button.

### Changed
- *Save Trained Model* and *Load Existing Model* left the ML training
  settings: models are added, chosen and saved in *Models…*.

## 1.0.15 (2026-11-19)

### Added
- Segmentation models on large images, by tiles. A segmentation model used to
  see the whole image resized to its input size (416 px), so an 8192 px image
  lost most of its detail and its aspect ratio. With tiles, training draws
  random crops of the images (half of them on an annotated pixel, so that small
  classes are seen) and prediction slides a window of overlapping tiles over
  the image, each pixel being taken from the tile where it is the farthest
  from the edge. Validation goes through the same sliding window. New
  *Segmentation Input* group in the ML settings: the user chooses *Whole
  image* (resized to the Image Size, the default) or *Tiles*, with *Tile
  Size* (multiple of 32, default 512 px), *Overlap* (default 128 px) and
  *Resolution* (full, half, quarter). The group shows the size of the largest
  image of the project and recommends tiles above twice the tile size, without
  choosing for the user.
  Each epoch sees about a third of every image, whatever the tile size. The
  tiling is saved with the model; models saved before predict on the whole
  image, as they were trained. Detection is unchanged (whole image).
- DINOv2 backbones (*DINOv2-S/14*, *DINOv2-B/14*) in *Backbone Architecture*,
  for tiles of any size: the encoder is frozen by default, *Fine-tune Last
  Blocks* trains its last blocks at a tenth of the learning rate. New *Linear*
  decoder (a 1x1 convolution on the last 4 layers, as in the DINOv2 paper),
  next to *Multi-scale (FPN)*, whose levels are then made from 4 depths of the
  encoder. The *Segmentation Head* choice is gone: the former *DINOv2-linear*
  head (frozen DINOv2-S, whole image squeezed to 448 px) is now this backbone,
  frozen, with the linear decoder (an old setting is read that way), and can
  detect too. Its model files still load and predict.
- *Patience* in the ML settings (0 = off, the default): the validation runs
  at every epoch, the training stops after that many epochs without progress
  of the mIoU of the labels (the detection loss for a detection-only model),
  and the weights of the best epoch are kept. The training window shows the
  validation of each epoch.
- The training window shows what the training is made of and how it goes:
  the settings used (whole image or tiles, backbone, epochs, batch, learning
  rate, train/validation images), a table of the labels (training images and
  share of the pixels of each label, inputs of the epoch holding it, IoU on
  the training inputs, then on the validation images), and for each epoch
  the loss next to a reference loss (a model that only knows the proportions
  of the labels: 100 % of it = nothing learnt from the image), the pixel
  accuracy, the time per epoch and left, the GPU memory, and a loss curve.
  The training log can be unfolded. The window stays open at the end with the
  validation results, instead of a message box.
- *File > New Project…* (Ctrl+Shift+N): an empty project in a folder (an
  empty `labels.json` makes it a project), to fill with *Add Images* and
  *Import Labels*. Opening an empty folder offers the same. The title bar shows
  the folder of the open project.
- *File > Add Images…* (Ctrl+Shift+A): copy images from another folder into
  the open project folder and list them, without closing the project. A file
  of the project is never overwritten; masks are not copied (their label ids
  belong to the other project: use *Import Labels*).
- *File > Import Labels…* (Ctrl+Shift+L): import masks from another folder
  (binary, indexed or RGB) as a new label of the open project. Same import as
  *New Label > Import data*, wizard first.
- `load.memory_keep_images` parameter in `default_parameters.json` (default 8).
- `--sam-prefetch` CLI flag: pre-download the SAM2 checkpoints (offline-friendly,
  no GUI needed) instead of starting the download mid-labeling.
- SAM loading is hardened: a download failure (e.g. `IncompleteRead` over an
  unstable connection) no longer leaves a half-written checkpoint in the cache —
  it is purged so the next attempt restarts clean, and the error message now
  points to the connection instead of a generic crash.
- `load.memory_keep_images` parameter in `default_parameters.json` (default 8),
  controlling how many images stay loaded while browsing (see Fixed below).

### Internal / refactor
- `Model` god-object decomposition: `CompactUndoEntry`, `LabelingOverlay`,
  `ImageItem`, `LabelItem`, mask-name helpers (`Masks`), geometry tools
  (`GeometryUpdater`) and the image index (`ImageCatalog`) are now separate
  modules; the central class was renamed `Core` -> `Base`
  (`PyImageLabeling/model/Base.py`). No behavior change: backward-compatible
  re-exports are kept (`from PyImageLabeling.model.Core import ...` still
  works), full test suite green throughout.

### Changed
- *ML > Train* no longer loads every selected image (a full-size overlay per
  painted label) to read its masks: images that are not loaded are read from
  their mask files. Without an image selection in the ML settings, training
  uses every annotated image of the project, not only the loaded ones.
- When the GPU runs out of memory during a segmentation training, the batches
  are split in halves (and kept smaller) instead of the training failing.
- Segmentation predictions no longer include a mask for the background.
- Save writes into the opened folder, also when it has no `labels.json` yet:
  it used to ask where to save, which split the project between two folders.
  A project with no label yet opens without the "No label definition could
  be read" error.
- File menu grouped (open / add / import, save, navigation, recovery) with
  separators; *Load images and labels* is now *Open Project…*, *Save labels*
  *Save*, *Save copy* *Save Copy…*.
- Button tooltips rewritten: several described another tool (Paintbrush,
  Rectangle, Contour Filling, Magic Pen, Polygon), and the tooltip of a button
  whose action has a shortcut now shows it.
- The auto-save snapshot is no longer offered at startup: recovering it is
  up to the user, through *File > Recover Unsaved Annotations…*.
- One project = one folder: opening a folder now **replaces** the open project
  (unsaved annotations: Save / Discard / Cancel) and shows its first image.
  It used to append the new images to the list while resetting the overlays of
  the previous ones and redirecting every save to the new folder, so the old
  images showed no annotation and strokes made on them were saved in the
  wrong folder.
- All `print()` calls in the app have been routed through the new `logging`-based
  setup (`logging_setup.py`); the `ML_VERBOSE` log level now lands in the same
  stream (stdout → stderr). `PYIMAGELABELING_LOG_LEVEL` selects the level.
- `torch.load` now sets `weights_only=True`, freezing the safe default below
  torch 2.6.
- Much lower memory per loaded image: labeling overlays are now created lazily
  (only for the labels that have a mask on the image, plus the selected label),
  and recoloring a label no longer keeps a second full-size pixmap per overlay.
  On an 8192×4400 slide with 5 labels, about 60 % less RAM per loaded image.

### Fixed
- ML *Accept* painted a prediction that was no longer shown: after *Clear*,
  after a prediction that found nothing, or on another image (changing image
  cleared the scene, not the prediction, which was then painted on the new
  image). *Accept* now takes the prediction made on the image shown only.
- After a training stopped by *Patience*, the training window still said how
  much time was left.
- The status bar held an empty progress bar that nothing ever filled: it
  took a third of the width and cut the messages next to the ML badge. Removed.
- The ML *Statistics* panel counts every image of the project: it only
  counted the images loaded in memory, so it showed 0 right after opening a
  project or after a training. An annotation is a shape, or a label painted
  on an image (counting the painted regions of the images that are not
  loaded would decode every mask).
- The ML *Statistics* panel is refreshed when a project is opened or
  created, images are added or removed, labels are imported or removed, and
  its *Model Status* line follows the status bar badge (end of a training,
  model loaded or saved). Only the labeling tools refreshed it, so it kept
  "0 / Not trained" until the first stroke.
- Releasing the loaded images after a propagation (and, until now, after
  every ML training) also dropped the images holding unsaved strokes: the
  strokes were lost and the project no longer looked modified, so closing did
  not offer to save. Those images are now kept, as the LRU eviction does.
- `dup.png` and `dup.jpg` in one folder no longer share a single mask file:
  their masks are named after the full file name (`dup.png.label.0.png`). Every
  other mask keeps the plain name (`img.label.0.png`), read by every version.
  Mask names never depend on where the folder is: a project can be moved,
  renamed or unzipped elsewhere. (Development versions since 1.0.14 named masks
  after a digest of the absolute image path, which hid every saved annotation
  once the folder moved; those masks are still read, and replaced at the next
  save. When several files hold the mask of an image, the most recent wins.)
- A corrupted image (0-byte or garbage PNG) no longer crashes `save()` and takes
  every other image's annotations down with it.
- Mask writes are now isolated per overlay and per image; a failed write marks
  the image as still unsaved (`Save Error` dialog) so it can be retried.
- `complete_state.json` is merged rather than overwritten: completion ticks from
  another instance working in the same folder survive.
- `select_image` now keeps only the `load.memory_keep_images` most recent images
  in memory (default 8, 0 disables unloading), evicting unsaved work never.
- Settings on a read-only installation fall back to `~/.pyimagelabeling` instead
  of crashing on the first launch with `PermissionError`; unwritable everywhere,
  the app boots on in-memory defaults.
- Opening a folder with no image no longer returns silently: a message says so
  and, for a parent folder, lists the subfolders that do contain images
  (subfolders are not scanned). The open project is left untouched.
- Closing the window with unsaved annotations no longer drops them silently
  (only the auto-save snapshot, up to 5 minutes old, survived): it asks
  Save / Discard / Cancel, and stays open if the save does not go through.
- *File > Recover Unsaved Annotations…* did nothing: the menu's `checked`
  flag reached a parameter meant for the startup offer, and the error was
  only logged.
- Importing masks for a new label (*New Label > Import data*) no longer
  reopens the project: the masks show up in the open project at once.
  Reopening it asked to save or discard the unsaved strokes, and Cancel left
  the imported masks on disk but not shown.
- Importing masks no longer writes the files that match no image of the
  project: written under their own name they were masks of no image, orphans
  in the project folder (a whole folder of slides and masks could end up
  there, silently). A report lists what was left out; when nothing matches, no
  label is created. When several images match a file, the longest name wins
  (`img_2` over `img` for `img_2_mask.png`). A label name clash no longer leaves
  the imported masks behind, under the id the next label would get.
- Masks loaded from a file take the color of their label. The color was read
  back from the `labels.json` next to the mask, red when the label was not in
  it yet: masks just imported for a new label showed in red.

## 1.0.14 (2026-10-24)

### New
- **SAM Assist**: click to add (+) or remove (−) points, or drag a box, and Segment Anything draws the mask. Presets range from fast to precise, plus a medical model (MedSAM).
- **Text-to-mask**: describe the object in English or French (colors, shapes, position); Grounding DINO finds it and SAM draws the mask.
- **One-shot propagation**: annotate one image and propagate the label to all the others (DINOv2 + SAM, no training), then *Review batch* to check and fix each one.
- **Active learning**: *Suggest next to label* jumps to the image the model is least sure about.
- **DINOv2 segmentation backbone** for model training, next to ResNet.
- **Import existing masks** into a label.
- **Never lose your work**: auto-save with recovery after a crash, and saves that can no longer be left half-written.
- **Crash report** listing the last actions before a crash (*Help > Crash Report & Logs*).
- **`pyimagelabeling` command** to start the app after `pip install PyImageLabeling`, or after `uv tool install PyImageLabeling` without installing Python yourself.
- Smoother painting.

### Fixed
- Importing existing masks into a label did nothing.
- The label dialog reported an import error that had not happened.
- A trained DINOv2 model never predicted.
- Text-to-mask crashed on the first object found.
- Without network, a failed model download broke every later DINO action until the app was restarted.
- The Windows executable forgot its settings at every launch.
- Deleting several selected polygons at once.
- *Clear All* and undo: undo no longer goes back past a *Clear All*, and the undo depth setting applies everywhere.
- The PyPI package shipped the maintainer's own `parameters.json` (local settings and folder paths) and the test files.

- `SAMEvents` / `SAM2Assistant` UI guards (59 silent catches) now log at
  `DEBUG` instead of swallowing failures quietly.
- Now built and checked automatically for each release, without UPX compression, which caused antivirus false alarms. 284 MB instead of 347 MB.
