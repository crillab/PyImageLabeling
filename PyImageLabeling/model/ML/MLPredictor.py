from PyImageLabeling.model.Base import Base
from PyQt6.QtWidgets import QGraphicsRectItem, QGraphicsTextItem, QGraphicsPixmapItem, QMessageBox
from PyQt6.QtGui import QPen, QColor, QBrush, QPixmap, QImage
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyImageLabeling.model.Labeling.RectangleItem import RectangleItem
import os
import threading
import time
import cv2
import re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from PyImageLabeling.logging_setup import get_logger
from PyImageLabeling.model.ML import DinoBackbone, LabelStats, Tiling
from PyImageLabeling.model.ML import ModelCard
log = get_logger("ml.predictor")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Tiles drawn per unlabeled image to score its uncertainty (active learning):
# enough to cover a slide, without predicting all of it.
AL_MAX_TILES = 64

# In the masks collected for a training (label ids, 255 = nothing painted),
# the pixels of a label that is not learnt and is ignored by the loss
# (ML > Settings: the other labels are not counted as background).
IGNORED_LABEL = 254

# A training with no target there (segmentation masks are mapped to classes
# with it as default): F.cross_entropy's default ignore_index.
TORCH_IGNORE = -100

# Segmentation losses (ML settings): cross-entropy, or cross-entropy + Dice
SEG_LOSS_CE = "ce"
SEG_LOSS_CE_DICE = "ce_dice"
SEG_LOSSES = (SEG_LOSS_CE, SEG_LOSS_CE_DICE)


def dice_loss(logits, target, ignore_index, background=None, smooth=1.0):
    """1 - soft Dice of the classes other than `background`, over the whole
    batch (per class: 2 |P.T| / (|P| + |T|), with P the predicted
    probabilities and T the one-hot targets), averaged over the classes.

    Each class weighs the same, whatever its number of pixels: with
    labels covering a few percent of the images, the cross-entropy alone
    is mostly about the background. Pixels at `ignore_index` (or with no
    class) are left out.
    """
    c = logits.shape[1]
    keep = [k for k in range(c) if k != background]
    if not keep:
        return logits.sum() * 0.0
    probs = torch.softmax(logits.float(), dim=1)
    valid = (target != ignore_index) & (target >= 0) & (target < c)
    t = torch.where(valid, target, torch.zeros_like(target))
    onehot = F.one_hot(t, c).permute(0, 3, 1, 2).to(probs.dtype)
    v = valid.unsqueeze(1).to(probs.dtype)
    probs = probs * v
    onehot = onehot * v
    dims = (0, 2, 3)
    inter = (probs * onehot).sum(dims)
    denom = probs.sum(dims) + onehot.sum(dims)
    dice = (2 * inter + smooth) / (denom + smooth)
    return 1.0 - dice[keep].mean()

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    ALBUMENTATIONS_AVAILABLE = True
except (ImportError, ModuleNotFoundError):
    A = None
    ToTensorV2 = None
    ALBUMENTATIONS_AVAILABLE = False

# --- console noise -------------------------------------------------------
# Training used to print one line per image (and per label per image), which
# buried everything useful: ~500 lines for a 500-image run. Chatter now goes
# through ml_log() and stays quiet unless the user asks for it.
# Errors keep printing (force=True), they are actionable.
ML_VERBOSE = False


def ml_log(message, force=False):
    """Log `message` only when ML_VERBOSE is on, or when force=True.

    Routed through logging (stderr): force=True messages are errors and
    stay visible; verbose chatter goes at INFO.
    """
    if force:
        log.error(message)
    elif ML_VERBOSE:
        log.info(message)


def set_ml_verbose(value):
    global ML_VERBOSE
    ML_VERBOSE = bool(value)

BACKBONE_REGISTRY = {
    # ========== ResNet Family (Classic CNNs) ==========
    "ResNet18":        ("resnet18",           "ResNet18_Weights"),
    "ResNet34":        ("resnet34",           "ResNet34_Weights"),
    "ResNet50":        ("resnet50",           "ResNet50_Weights"),
    "ResNet101":       ("resnet101",          "ResNet101_Weights"),
    "ResNet152":       ("resnet152",          "ResNet152_Weights"),
    
    # ========== MobileNet Family (Lightweight - Mobile/Edge) ==========
    "MobileNetV3-Small": ("mobilenet_v3_small", "MobileNet_V3_Small_Weights"),
    "MobileNetV3-Large": ("mobilenet_v3_large", "MobileNet_V3_Large_Weights"),
    "MobileNetV2":       ("mobilenet_v2",       "MobileNet_V2_Weights"),
    
    # ========== EfficientNet Family (Best Accuracy/Speed Trade-off) ==========
    "EfficientNet-B0": ("efficientnet_b0",    "EfficientNet_B0_Weights"),
    "EfficientNet-B1": ("efficientnet_b1",    "EfficientNet_B1_Weights"),
    "EfficientNet-B2": ("efficientnet_b2",    "EfficientNet_B2_Weights"),
    "EfficientNet-B3": ("efficientnet_b3",    "EfficientNet_B3_Weights"),
    "EfficientNet-B4": ("efficientnet_b4",    "EfficientNet_B4_Weights"),
    # B5-B7 existent mais très lourds (>500M params)
    
    # ========== Vision Transformer Family (Modern - Best Accuracy) ==========
    "ViT-B/16":        ("vit_b_16",           "ViT_B_16_Weights"),
    "ViT-B/32":        ("vit_b_32",           "ViT_B_32_Weights"),
    "ViT-L/16":        ("vit_l_16",           "ViT_L_16_Weights"),  # Large, très précis
    
    # ========== Swin Transformer (Excellent for Detection/Segmentation) ==========
    "Swin-Tiny":       ("swin_t",             "Swin_T_Weights"),
    "Swin-Small":      ("swin_s",             "Swin_S_Weights"),
    "Swin-Base":       ("swin_b",             "Swin_B_Weights"),
    
    # ========== ConvNeXt (Modern CNN - Competitive with Transformers) ==========
    "ConvNeXt-Tiny":   ("convnext_tiny",      "ConvNeXt_Tiny_Weights"),
    "ConvNeXt-Small":  ("convnext_small",     "ConvNeXt_Small_Weights"),
    "ConvNeXt-Base":   ("convnext_base",      "ConvNeXt_Base_Weights"),
    
    # ========== RegNet Family (Efficient at Scale) ==========
    "RegNet-Y-400MF":  ("regnet_y_400mf",     "RegNet_Y_400MF_Weights"),
    "RegNet-Y-800MF":  ("regnet_y_800mf",     "RegNet_Y_800MF_Weights"),
    "RegNet-Y-1.6GF":  ("regnet_y_1_6gf",     "RegNet_Y_1_6GF_Weights"),
    "RegNet-Y-3.2GF":  ("regnet_y_3_2gf",     "RegNet_Y_3_2GF_Weights"),
    
    # ========== DenseNet Family (Dense Connections) ==========
    "DenseNet121":     ("densenet121",        "DenseNet121_Weights"),
    "DenseNet161":     ("densenet161",        "DenseNet161_Weights"),
    "DenseNet169":     ("densenet169",        "DenseNet169_Weights"),
    
    # ========== Wide ResNet (Better Feature Representation) ==========
    "Wide-ResNet50":   ("wide_resnet50_2",    "Wide_ResNet50_2_Weights"),
    "Wide-ResNet101":  ("wide_resnet101_2",   "Wide_ResNet101_2_Weights"),
    
    # ========== ResNeXt (Grouped Convolutions) ==========
    "ResNeXt50":       ("resnext50_32x4d",    "ResNeXt50_32X4D_Weights"),
    "ResNeXt101":      ("resnext101_32x8d",   "ResNeXt101_32X8D_Weights"),
    
    # ========== MaxViT (Hybrid CNN + Transformer) ==========
    "MaxViT-Tiny":     ("maxvit_t",           "MaxVit_T_Weights"),
}

BACKBONE_NAMES = list(BACKBONE_REGISTRY.keys()) + DinoBackbone.DINOV2_NAMES
# what a model file may use: those of a training, and encoders that are
# only loaded (DinoBackbone.HISTOLOGY_BACKBONES)
LOADABLE_BACKBONES = BACKBONE_NAMES + DinoBackbone.LOAD_ONLY_NAMES
DEFAULT_BACKBONE = "ResNet18"
 
 
def _load_backbone_dynamically(backbone_name: str, pretrained: bool):
    """
    Dynamically import and instantiate the requested backbone model.
    This avoids importing all models at startup - only loads when needed.
    Models are downloaded from internet if not cached locally.
    """
    if backbone_name not in BACKBONE_REGISTRY:
        log.warning(f"[backbone] Unknown '{backbone_name}', falling back to {DEFAULT_BACKBONE}")
        backbone_name = DEFAULT_BACKBONE
    
    model_fn_name, weights_class_name = BACKBONE_REGISTRY[backbone_name]
    
    try:
        # Import dynamically from torchvision.models
        from torchvision import models
        
        log.debug(f"[backbone] Loading {backbone_name}...")
        
        # Get the model constructor function
        model_constructor = getattr(models, model_fn_name)
        
        # Get the weights class if pretrained
        weights = None
        if pretrained:
            weights_class = getattr(models, weights_class_name)
            weights = weights_class.DEFAULT
            log.debug(f"[backbone] Downloading pretrained weights if not cached...")
        
        # Instantiate the model (will download weights if needed)
        backbone_model = model_constructor(weights=weights)
        
        log.info(f"[backbone] ✓ Successfully loaded {backbone_name} (pretrained={pretrained})")
        return backbone_model
        
    except Exception as e:
        log.error(f"[backbone] ✗ Error loading {backbone_name}: {e}")
        log.error(f"[backbone] Falling back to {DEFAULT_BACKBONE}")
        # Fallback to ResNet18
        from torchvision import models
        model_constructor = getattr(models, "resnet18")
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        return model_constructor(weights=weights)
 
def _build_backbone(backbone_name: str, pretrained: bool):
    if DinoBackbone.is_dinov2(backbone_name):
        ext = DinoBackbone.DinoV2Extractor(backbone_name, pretrained)
        return _measured_backbone(backbone_name, ext)

    bb = _load_backbone_dynamically(backbone_name, pretrained)

    # ── ResNet / Wide-ResNet / ResNeXt ──────────────────────────────────
    if backbone_name in (
        "ResNet18", "ResNet34", "ResNet50", "ResNet101", "ResNet152",
        "Wide-ResNet50", "Wide-ResNet101",
        "ResNeXt50", "ResNeXt101",
    ):
        children = list(bb.children())
        # children: [conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4, avgpool, fc]
        layer1 = nn.Sequential(*children[:5])   # stem + layer1
        layer2 = children[5]
        layer3 = children[6]
        layer4 = children[7]

        class _ResNetExtractor(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer1 = layer1
                self.layer2 = layer2
                self.layer3 = layer3
                self.layer4 = layer4
            def forward(self, x):
                x = self.layer1(x)
                x = self.layer2(x)
                x = self.layer3(x)
                return self.layer4(x)
            def stages(self):
                return [self.layer1, self.layer2, self.layer3, self.layer4]

        ext = _ResNetExtractor()

    # ── MobileNetV2 / MobileNetV3 ────────────────────────────────────────
    elif backbone_name in ("MobileNetV2", "MobileNetV3-Small", "MobileNetV3-Large"):
        features = bb.features

        class _MobileNetExtractor(nn.Module):
            def __init__(self):
                super().__init__()
                self.features = features
            def forward(self, x):
                return self.features(x)
            def stages(self):
                return list(self.features)

        ext = _MobileNetExtractor()

    # ── EfficientNet B0-B4 ───────────────────────────────────────────────
    elif backbone_name in (
        "EfficientNet-B0", "EfficientNet-B1", "EfficientNet-B2",
        "EfficientNet-B3", "EfficientNet-B4",
    ):
        features = bb.features

        class _EfficientNetExtractor(nn.Module):
            def __init__(self):
                super().__init__()
                self.features = features
            def forward(self, x):
                return self.features(x)
            def stages(self):
                return list(self.features)

        ext = _EfficientNetExtractor()

    # ── Vision Transformer (ViT) ─────────────────────────────────────────
    # FIX 1: class_token is bb.class_token, NOT encoder.pos_embedding[:, :1]
    # FIX 2: encoder.forward() already adds pos_embedding — do NOT add it manually
    elif backbone_name in ("ViT-B/16", "ViT-B/32", "ViT-L/16"):

        class _ViTExtractor(nn.Module):
            def __init__(self, vit_model):
                super().__init__()
                self.conv_proj  = vit_model.conv_proj
                self.class_token = vit_model.class_token   # nn.Parameter [1,1,D]
                self.encoder    = vit_model.encoder        # adds pos_embedding internally
                self.hidden_dim = vit_model.hidden_dim

            def forward(self, x):
                # 1. Patch projection → [B, D, H/p, W/p]
                x = self.conv_proj(x)
                B, D, h, w = x.shape

                # 2. Flatten patches → [B, N, D]
                x = x.flatten(2).transpose(1, 2)

                # 3. Prepend class token → [B, 1+N, D]
                cls = self.class_token.expand(B, -1, -1)
                x = torch.cat([cls, x], dim=1)

                # 4. Transformer (encoder adds pos_embedding + dropout + layers + ln)
                x = self.encoder(x)   # → [B, 1+N, D]

                # 5. Drop class token, reshape to spatial [B, D, h, w]
                x = x[:, 1:]          # [B, N, D]
                x = x.transpose(1, 2).reshape(B, D, h, w)
                return x

        ext = _ViTExtractor(bb)

    # ── Swin Transformer ─────────────────────────────────────────────────
    # FIX: bb.features outputs [B, H, W, C] (channels-last).
    #      Must apply bb.norm then bb.permute to get [B, C, H, W].
    elif backbone_name in ("Swin-Tiny", "Swin-Small", "Swin-Base"):

        class _SwinExtractor(nn.Module):
            def __init__(self, swin_model):
                super().__init__()
                self.features = swin_model.features
                self.norm     = swin_model.norm      # LayerNorm on channels-last
                self.permute  = swin_model.permute   # Permute([0,3,1,2]) → BCHW

            def forward(self, x):
                x = self.features(x)   # [B, H, W, C]
                x = self.norm(x)       # [B, H, W, C]
                x = self.permute(x)    # [B, C, H, W]
                return x

            channels_last = True
            def stages(self):
                return list(self.features)
            def finish(self, x):
                return self.norm(x)

        ext = _SwinExtractor(bb)

    # ── ConvNeXt ─────────────────────────────────────────────────────────
    # bb.features uses LayerNorm2d (BCHW-native) → output is already [B, C, H, W]
    elif backbone_name in ("ConvNeXt-Tiny", "ConvNeXt-Small", "ConvNeXt-Base"):
        features = bb.features

        class _ConvNeXtExtractor(nn.Module):
            def __init__(self):
                super().__init__()
                self.features = features
            def forward(self, x):
                return self.features(x)
            def stages(self):
                return list(self.features)

        ext = _ConvNeXtExtractor()

    # ── RegNet ───────────────────────────────────────────────────────────
    # FIX: RegNet layout is [stem, trunk_output, avgpool, fc] — only 4 children.
    #      children[5/6/7] don't exist. Must use named attributes directly.
    elif backbone_name in (
        "RegNet-Y-400MF", "RegNet-Y-800MF",
        "RegNet-Y-1.6GF",  "RegNet-Y-3.2GF",
    ):
        stem         = bb.stem
        trunk_output = bb.trunk_output   # Sequential of block1…block4

        class _RegNetExtractor(nn.Module):
            def __init__(self):
                super().__init__()
                self.stem         = stem
                self.trunk_output = trunk_output
            def forward(self, x):
                x = self.stem(x)
                return self.trunk_output(x)
            def stages(self):
                return [self.stem, *self.trunk_output]

        ext = _RegNetExtractor()

    # ── DenseNet ─────────────────────────────────────────────────────────
    # FIX: bb.features ends at norm5 (BN without activation).
    #      Original DenseNet forward applies F.relu before avgpool — must do the same.
    elif backbone_name in ("DenseNet121", "DenseNet161", "DenseNet169"):
        features = bb.features

        class _DenseNetExtractor(nn.Module):
            def __init__(self):
                super().__init__()
                self.features = features
            def forward(self, x):
                return F.relu(self.features(x), inplace=True)
            def stages(self):
                return list(self.features)
            def finish(self, x):
                return F.relu(x)

        ext = _DenseNetExtractor()

    # ── MaxViT ───────────────────────────────────────────────────────────
    elif backbone_name == "MaxViT-Tiny":
        stem   = bb.stem
        blocks = bb.blocks

        class _MaxViTExtractor(nn.Module):
            def __init__(self):
                super().__init__()
                self.stem   = stem
                self.blocks = blocks
            def forward(self, x):
                x = self.stem(x)
                for block in self.blocks:  # iterate instead of calling directly
                    x = block(x)
                return x
            def stages(self):
                return [self.stem, *self.blocks]

        ext = _MaxViTExtractor()

    else:
        raise ValueError(f"Unhandled backbone: {backbone_name}")

    return _measured_backbone(backbone_name, ext)


def _measured_backbone(backbone_name, ext):
    """(ext, channels of its last layer), with the channels of the maps
    each decoder gets measured by a dummy forward."""
    ext.eval()
    with torch.no_grad():
        dummy  = torch.zeros(1, 3, 224, 224)
        output = ext(dummy)
        feat_ch = output.shape[1]

        ext.pyramid_channels = [f.shape[1] for f in backbone_pyramid(ext, dummy)]
        ext.linear_channels = [f.shape[1]
                               for f in backbone_linear_inputs(ext, dummy)]

    log.debug(f"[backbone] {backbone_name}: feat_channels={feat_ch}, "
              f"output_shape={output.shape}, "
              f"pyramid_channels={ext.pyramid_channels}")
    return ext, feat_ch


def backbone_pyramid(ext, x):
    """Feature maps of the backbone from fine to coarse: the last one of
    each resolution, from 1/4 of the input down to the last layer (whose
    map is exactly ext(x)). A backbone without stages (ViT: a single
    resolution) gives [ext(x)]; DINOv2 builds its own levels."""
    if hasattr(ext, "pyramid"):
        return ext.pyramid(x)
    if not hasattr(ext, "stages"):
        return [ext(x)]
    height = x.shape[-2]
    channels_last = getattr(ext, "channels_last", False)
    feats, sizes = [], []
    for stage in ext.stages():
        x = stage(x)
        h = x.shape[1] if channels_last else x.shape[2]
        if sizes and sizes[-1] == h:
            feats[-1] = x
        else:
            feats.append(x)
            sizes.append(h)
    if hasattr(ext, "finish"):
        feats[-1] = ext.finish(feats[-1])
    if channels_last:
        feats = [f.permute(0, 3, 1, 2) for f in feats]
    # 1/2 maps are left out: large, and little use with a 1/4 level
    keep = [f for f, h in zip(feats, sizes) if height / h >= 3.5]
    return keep or feats[-1:]


def backbone_linear_inputs(ext, x):
    """Maps the linear decoder concatenates, the last one being the last
    layer of the backbone: the last 4 layers of DINOv2 (as in its paper),
    the pyramid of the other backbones."""
    if hasattr(ext, "last_layers"):
        return ext.last_layers(x)
    return backbone_pyramid(ext, x)

# ---------------------------------------------------------------------------
# Background training thread
# ---------------------------------------------------------------------------

class PredictionCancelled(BaseException):
    """Raised by the progress callback of a prediction the user cancelled
    (a BaseException for the same reason as TrainingCancelled)."""


class TrainingCancelled(BaseException):
    """Raised in the training thread once the user has cancelled. A
    BaseException, like asyncio's CancelledError: the `except Exception`
    around the validation or the stats must not swallow it."""


class TrainingWorker(QThread):
    progress   = pyqtSignal(str)            # log messages  → console
    status     = pyqtSignal(str)            # what is going on → dialog text
    epoch_done = pyqtSignal(int, int, float) # current, total, loss → progress bar
    stats      = pyqtSignal(object)         # settings, data, epoch figures → dialog
    finished   = pyqtSignal()
    cancelled  = pyqtSignal()
    error      = pyqtSignal(str)

    def __init__(self, predictor, selected_paths=None):
        super().__init__()
        self.predictor      = predictor
        self.selected_paths = selected_paths
        self.cancel_event   = threading.Event()

    def cancel(self):
        """Ask the training to stop (it does at its next batch or image).
        Called from the GUI thread."""
        self.cancel_event.set()

    def run(self):
        cancelled = False
        try:
            self.predictor.train_model_core(
                selected_paths  = self.selected_paths,
                epoch_callback  = self.epoch_done.emit,
                log_callback    = self.progress.emit,
                status_callback = self.status.emit,
                stats_callback  = self.stats.emit,
                cancel_event    = self.cancel_event,
            )
            self.finished.emit()
        except TrainingCancelled:
            cancelled = True
        except Exception as e:
            import traceback
            self.error.emit(f"{e}\n{traceback.format_exc()}")
        # out of the except block: the traceback, which holds the network
        # and the batches of the stopped training, is gone before the GUI
        # thread releases the GPU memory
        if cancelled:
            self.cancelled.emit()


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

class ObjectDetectionDataset(Dataset):
    def __init__(self, image_paths, annotations_list, label_id_to_class,
                 image_size=416, augment=True):
        self.image_paths       = image_paths
        self.annotations_list  = annotations_list
        self.label_id_to_class = label_id_to_class
        self.image_size        = image_size
        self.augment           = augment
        self.use_albumentations = ALBUMENTATIONS_AVAILABLE

        if ALBUMENTATIONS_AVAILABLE:
            try:
                common = [
                    A.Resize(height=image_size, width=image_size),
                    A.Normalize(mean=[0.485, 0.456, 0.406],
                                std =[0.229, 0.224, 0.225]),
                    ToTensorV2(),
                ]
                aug = [A.HorizontalFlip(p=0.5),
                       A.RandomBrightnessContrast(0.2, 0.2, p=0.5)] if augment else []
                self.transform = A.Compose(
                    aug + common,
                    bbox_params=A.BboxParams(format='pascal_voc',
                                            label_fields=['labels']),
                )
            except Exception:
                self.use_albumentations = False

    def _basic_transform(self, image, boxes):
        h, w = image.shape[:2]
        image = cv2.resize(image, (self.image_size, self.image_size))
        if self.augment and np.random.random() > 0.5:
            image = cv2.flip(image, 1)
            boxes = [[self.image_size - b[2], b[1],
                      self.image_size - b[0], b[3]] for b in boxes]
        image = image.astype(np.float32) / 255.0
        image = (image - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        image = torch.from_numpy(image).permute(2, 0, 1).float()
        sx, sy = self.image_size / w, self.image_size / h
        boxes  = [[b[0]*sx, b[1]*sy, b[2]*sx, b[3]*sy] for b in boxes]
        return image, boxes

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = cv2.imread(self.image_paths[idx])
        if image is None:
            return (torch.zeros(3, self.image_size, self.image_size),
                    torch.zeros(1, 4),
                    torch.zeros(1, dtype=torch.int64))

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w  = image.shape[:2]

        boxes, labels = [], []
        for x, y, bw, bh, label_id in self.annotations_list[idx]:
            x1 = max(0, min(x,    w - 1))
            y1 = max(0, min(y,    h - 1))
            x2 = max(0, min(x+bw, w))
            y2 = max(0, min(y+bh, h))
            if (x2 - x1) >= 2 and (y2 - y1) >= 2:
                boxes.append([float(x1), float(y1), float(x2), float(y2)])
                labels.append(self.label_id_to_class.get(label_id, 0))

        if not boxes:
            boxes  = [[0.0, 0.0, 2.0, 2.0]]
            labels = [0]

        if not self.use_albumentations:
            image, boxes = self._basic_transform(image, boxes)
        else:
            try:
                t      = self.transform(image=image, bboxes=boxes, labels=labels)
                image  = t['image']
                boxes  = list(t.get('bboxes', [])) or [[0.0, 0.0, 2.0, 2.0]]
                labels = list(t.get('labels', [])) or [0]
            except Exception:
                self.use_albumentations = False
                image, boxes = self._basic_transform(image, boxes)

        return (image,
                torch.tensor(boxes,  dtype=torch.float32),
                torch.tensor(labels, dtype=torch.int64))


class SegmentationDataset(Dataset):
    def __init__(self, image_paths, masks, label_id_to_class,
                 image_size=416, augment=True):
        self.image_paths       = image_paths
        self.masks             = masks
        self.label_id_to_class = label_id_to_class
        self.image_size        = image_size
        self.augment           = augment

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = cv2.imread(self.image_paths[idx])
        if image is None:
            return (torch.zeros(3, self.image_size, self.image_size),
                    torch.zeros(self.image_size, self.image_size, dtype=torch.long))

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask  = self.masks[idx]

        image = cv2.resize(image, (self.image_size, self.image_size))
        mask  = cv2.resize(mask,  (self.image_size, self.image_size),
                           interpolation=cv2.INTER_NEAREST)

        if self.augment and np.random.random() > 0.5:
            image = cv2.flip(image, 1)
            mask  = cv2.flip(mask,  1)
        if self.augment and np.random.random() > 0.5:
            alpha = np.random.uniform(0.8, 1.2)
            beta  = np.random.randint(-20, 20)
            image = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

        image = image.astype(np.float32) / 255.0
        image = (image - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        image = torch.from_numpy(image).permute(2, 0, 1).float()

        # a value with no class (IGNORED_LABEL) is left out of the loss
        mask_mapped = np.full(mask.shape, TORCH_IGNORE, dtype=np.int64)
        for orig_id, class_id in self.label_id_to_class.items():
            mask_mapped[mask == orig_id] = class_id

        return image, torch.from_numpy(mask_mapped)


class TileDataset(Dataset):
    """Random training tiles of large images (see Tiling).

    An epoch draws Tiling.tiles_per_image() tiles per source (its area),
    `labelled_share` of them centred on an annotated pixel, as `sampling`
    says (Tiling.SAMPLINGS). Masks hold class ids, and Tiling.IGNORE_INDEX
    where a tile goes past the image.
    """

    def __init__(self, sources, tile_size, augment=True,
                 sampling=Tiling.DEFAULT_SAMPLING,
                 labelled_share=Tiling.LABELLED_SHARE):
        self.sources   = list(sources)
        self.tile_size = tile_size
        self.augment   = augment
        self.sampling  = Tiling.normalize_sampling(sampling)
        self.labelled_share = (0.0 if self.sampling == Tiling.SAMPLING_RANDOM
                               else Tiling.normalize_share(labelled_share))
        counts = [Tiling.tiles_per_image(*src.shape, tile_size)
                  for src in self.sources]
        self.owner = np.repeat(np.arange(len(self.sources)), counts)
        self.rng   = np.random.default_rng()
        # balanced: the images holding each class
        self.class_sources = {}
        for i, src in enumerate(self.sources):
            for c in (src.points or {}):
                self.class_sources.setdefault(c, []).append(i)
        self.classes = sorted(self.class_sources)

    def __len__(self):
        return len(self.owner)

    def _draw(self, idx):
        rng, tile = self.rng, self.tile_size
        if self.sampling == Tiling.SAMPLING_BALANCED:
            if self.classes and rng.random() < self.labelled_share:
                c = self.classes[int(rng.integers(len(self.classes)))]
                owners = self.class_sources[c]
                source = self.sources[owners[int(rng.integers(len(owners)))]]
                return source.sample(tile, rng, cls=c)
            return self.sources[self.owner[idx]].sample(tile, rng, 0.0)
        return self.sources[self.owner[idx]].sample(
            tile, rng, self.labelled_share)

    def __getitem__(self, idx):
        image, mask = self._draw(idx)
        if self.augment and self.rng.random() > 0.5:
            image = image[:, ::-1]
            mask  = mask[:, ::-1]
        if self.augment and self.rng.random() > 0.5:
            alpha = self.rng.uniform(0.8, 1.2)
            beta  = int(self.rng.integers(-20, 20))
            image = cv2.convertScaleAbs(np.ascontiguousarray(image),
                                        alpha=alpha, beta=beta)
        image = (image.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return (torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))),
                torch.from_numpy(mask.astype(np.int64)))


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class SegmentationHead(nn.Module):
    def __init__(self, in_channels=512, num_classes=2):
        super().__init__()
        self.up1  = nn.ConvTranspose2d(in_channels, 256, 4, 2, 1)
        self.bn1  = nn.BatchNorm2d(256)
        self.up2  = nn.ConvTranspose2d(256, 128, 4, 2, 1)
        self.bn2  = nn.BatchNorm2d(128)
        self.up3  = nn.ConvTranspose2d(128,  64, 4, 2, 1)
        self.bn3  = nn.BatchNorm2d(64)
        self.up4  = nn.ConvTranspose2d( 64,  32, 4, 2, 1)
        self.bn4  = nn.BatchNorm2d(32)
        self.final = nn.Conv2d(32, num_classes, 1)

    def forward(self, x):
        x = F.relu(self.bn1(self.up1(x)))
        x = F.relu(self.bn2(self.up2(x)))
        x = F.relu(self.bn3(self.up3(x)))
        x = F.relu(self.bn4(self.up4(x)))
        x = self.final(x)
        return F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)


SEG_DECODER_SIMPLE = "simple"   # upsamples the last layer only (1/32)
SEG_DECODER_FPN    = "fpn"      # combines the 1/4 … 1/32 layers
SEG_DECODER_LINEAR = "linear"   # 1x1 conv on the concatenated layers
SEG_DECODERS       = (SEG_DECODER_SIMPLE, SEG_DECODER_FPN,
                      SEG_DECODER_LINEAR)
SEG_DECODER_NAMES  = {SEG_DECODER_SIMPLE: "last layer only",
                      SEG_DECODER_FPN:    "multi-scale (FPN)",
                      SEG_DECODER_LINEAR: "linear"}
DEFAULT_SEG_DECODER = SEG_DECODER_FPN


class FPNSegmentationHead(nn.Module):
    """Feature-pyramid decoder (as in Panoptic FPN / U-Net).

    The last layer of the backbone knows *what* is there but only at 1/32
    of the resolution: a 32 x 32 px block per value, so the edges of small
    objects are lost. The earlier layers still have the fine detail. Each
    level is brought to `channels` by a 1x1 conv, then from the coarsest
    to the finest: upsample, add the next finer level, 3x3 conv. The
    classes are predicted on the finest level (1/4) and upsampled to the
    input size.
    """

    def __init__(self, in_channels_list, num_classes=2, channels=128):
        super().__init__()
        self.lateral = nn.ModuleList(
            nn.Conv2d(c, channels, 1) for c in in_channels_list)
        self.smooth = nn.ModuleList(
            nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1,
                                    bias=False),
                          nn.BatchNorm2d(channels), nn.ReLU(inplace=True))
            for _ in in_channels_list)
        self.final = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
            nn.Conv2d(channels, num_classes, 1))

    def forward(self, feats, out_size):
        x = self.smooth[-1](self.lateral[-1](feats[-1]))
        for i in range(len(feats) - 2, -1, -1):
            x = F.interpolate(x, size=feats[i].shape[-2:], mode="bilinear",
                              align_corners=False)
            x = self.smooth[i](x + self.lateral[i](feats[i]))
        x = self.final(x)
        return F.interpolate(x, size=out_size, mode="bilinear",
                             align_corners=False)


class LinearSegmentationHead(nn.Module):
    """Linear decoder (the linear evaluation of the DINOv2 paper): the
    maps, brought to the size of the finest, are concatenated, then batch
    norm and a 1x1 convolution give the classes, upsampled to the input
    size. Nothing is learnt but this projection: it shows what the
    backbone features already tell apart."""

    def __init__(self, in_channels_list, num_classes=2):
        super().__init__()
        channels = sum(in_channels_list)
        self.bn = nn.BatchNorm2d(channels)
        self.classifier = nn.Conv2d(channels, num_classes, 1)

    def forward(self, feats, out_size):
        size = feats[0].shape[-2:]
        x = torch.cat([f if f.shape[-2:] == size else
                       F.interpolate(f, size=size, mode="bilinear",
                                     align_corners=False)
                       for f in feats], dim=1)
        x = self.classifier(self.bn(x))
        return F.interpolate(x, size=out_size, mode="bilinear",
                             align_corners=False)


class FastObjectDetectorWithSegmentation(nn.Module):
    def __init__(self, num_classes=2, pretrained=True, enable_segmentation=True,
                 enable_detection=True, backbone_name=DEFAULT_BACKBONE,
                 seg_decoder=SEG_DECODER_SIMPLE):
        super().__init__()
        self.backbone_name = backbone_name
        # SIMPLE by default: what the models saved before the FPN head use
        self.seg_decoder = (seg_decoder if seg_decoder in SEG_DECODERS
                            else SEG_DECODER_SIMPLE)

        # Build backbone and measure its output channels automatically
        self.backbone, feat_ch = _build_backbone(backbone_name, pretrained)

        # Detection neck: always projects feat_ch → 256 → 128
        self.conv1 = nn.Conv2d(feat_ch, 256, 3, padding=1)
        self.bn1   = nn.BatchNorm2d(256)
        self.conv2 = nn.Conv2d(256, 128, 3, padding=1)
        self.bn2   = nn.BatchNorm2d(128)

        self.objectness      = nn.Conv2d(128, 1,           1)
        self.bbox_regressor  = nn.Conv2d(128, 4,           1)
        self.class_predictor = nn.Conv2d(128, num_classes, 1)

        self.enable_segmentation = enable_segmentation
        if enable_segmentation:
            if self.seg_decoder == SEG_DECODER_FPN:
                self.segmentation_head = FPNSegmentationHead(
                    self.backbone.pyramid_channels, num_classes)
            elif self.seg_decoder == SEG_DECODER_LINEAR:
                self.segmentation_head = LinearSegmentationHead(
                    self.backbone.linear_channels, num_classes)
            else:
                self.segmentation_head = SegmentationHead(
                    feat_ch, num_classes)

        self.grid_size   = 13
        self.num_classes = num_classes
        self.enable_detection = enable_detection 
        
    def forward(self, x):
        multi = (self.enable_segmentation
                 and self.seg_decoder in (SEG_DECODER_FPN,
                                          SEG_DECODER_LINEAR))
        if multi:
            feats = (backbone_pyramid(self.backbone, x)
                     if self.seg_decoder == SEG_DECODER_FPN
                     else backbone_linear_inputs(self.backbone, x))
            x4 = feats[-1]
        else:
            x4 = self.backbone(x)

        det = F.relu(self.bn1(self.conv1(x4)))
        det = F.relu(self.bn2(self.conv2(det)))

        obj  = torch.sigmoid(self.objectness(det))
        bbox = self.bbox_regressor(det)
        cls  = self.class_predictor(det)

        self.grid_size = obj.size(2)

        obj  = obj.permute(0, 2, 3, 1).contiguous()
        bbox = bbox.permute(0, 2, 3, 1).contiguous()
        cls  = cls.permute(0, 2, 3, 1).contiguous()

        if not self.enable_segmentation:
            seg = None
        elif multi:
            seg = self.segmentation_head(feats, x.shape[-2:])
        else:
            seg = self.segmentation_head(x4)
            # x32 of the last layer is the input size at 1/32 only (not
            # with the 1/14 of DINOv2 or the 1/16 of ViT-B/16)
            if seg.shape[-2:] != x.shape[-2:]:
                seg = F.interpolate(seg, size=x.shape[-2:], mode="bilinear",
                                    align_corners=False)
        return obj, bbox, cls, seg

    def predict_boxes(self, objectness, bbox_pred, class_pred,
                      image_size=416, conf_threshold=0.5):
        batch_size = objectness.size(0)
        grid_size  = self.grid_size
        stride     = image_size / grid_size

        all_boxes, all_scores, all_classes = [], [], []

        for b in range(batch_size):
            boxes, scores, classes = [], [], []
            for i in range(grid_size):
                for j in range(grid_size):
                    confidence = objectness[b, i, j, 0].item()
                    if confidence < conf_threshold:
                        continue

                    class_scores = torch.softmax(class_pred[b, i, j, :], dim=0)
                    class_id     = torch.argmax(class_scores).item()
                    final_conf   = confidence * class_scores[class_id].item()
                    if final_conf < conf_threshold:
                        continue

                    dx, dy, dw, dh = bbox_pred[b, i, j, :].cpu().numpy()
                    cx = (j + 0.5 + dx) * stride
                    cy = (i + 0.5 + dy) * stride
                    w  = torch.exp(torch.tensor(dw)).item() * stride * 2
                    h  = torch.exp(torch.tensor(dh)).item() * stride * 2

                    x1 = max(0,          cx - w / 2)
                    y1 = max(0,          cy - h / 2)
                    x2 = min(image_size, cx + w / 2)
                    y2 = min(image_size, cy + h / 2)

                    boxes.append([x1, y1, x2, y2])
                    scores.append(final_conf)
                    classes.append(class_id)

            all_boxes.append(boxes)
            all_scores.append(scores)
            all_classes.append(classes)

        return all_boxes, all_scores, all_classes


# ---------------------------------------------------------------------------
# Main predictor
# ---------------------------------------------------------------------------

class _EarlyStopping:
    """Stops a training when the validation has not improved for
    `patience` epochs, and keeps the weights of its best epoch. Watched:
    the mIoU of the labels (background left out), or the detection loss
    of a detection-only training."""

    MIN_GAIN = 1e-4

    def __init__(self, patience):
        self.patience = patience
        self.best_score = None
        self.best_epoch = None
        self.best_metrics = None
        self.best_state = None
        self.metrics = None
        self.last_epoch = None
        self.waited = 0

    @staticmethod
    def score(metrics):
        if "seg_miou" in metrics:
            return metrics["seg_miou"]
        if "det_loss" in metrics:
            return -metrics["det_loss"]
        return None

    def update(self, epoch, metrics, model):
        self.metrics, self.last_epoch = metrics or {}, epoch
        score = self.score(self.metrics)
        if score is None:
            return
        if self.best_score is None or score > self.best_score + self.MIN_GAIN:
            self.best_score, self.best_epoch = score, epoch
            self.best_metrics = dict(self.metrics)
            # on the CPU: the GPU memory is the training's
            self.best_state = {k: v.detach().to("cpu", copy=True)
                               for k, v in model.state_dict().items()}
            self.waited = 0
        else:
            self.waited += 1

    def should_stop(self):
        return bool(self.patience) and self.waited >= self.patience

    def restore(self, model):
        """Put the best weights back, if they are not the last ones."""
        if self.best_state is None or self.best_epoch == self.last_epoch:
            return False
        model.load_state_dict(self.best_state)
        return True

    def describe(self, best=False):
        metrics = self.best_metrics if best else self.metrics
        if "seg_miou" in metrics:
            text = f"mIoU (labels) {metrics['seg_miou']:.3f}"
        elif "det_loss" in metrics:
            text = f"detection loss {metrics['det_loss']:.4f}"
        else:
            return "n/a"
        if not best and self.best_epoch is not None:
            text += (f" | best epoch {self.best_epoch} | "
                     f"{self.waited}/{self.patience} without progress")
        return text

    def stats(self):
        """For the training window."""
        if not self.patience or self.metrics is None:
            return {}
        out = {"patience": self.patience, "waited": self.waited,
               "best_epoch": self.best_epoch,
               "val_score": self.score(self.metrics),
               "best_score": self.best_score,
               "val_metric": ("miou" if "seg_miou" in self.metrics
                              else "det_loss")}
        if self.metrics.get("seg_iou"):
            out["val_iou"] = dict(self.metrics["seg_iou"])
        return out


class MLPredictor(Base):
    def __init__(self):
        super().__init__()

        # one read per session: parameters["ml"]["verbose"] turns the ML
        # chatter back on when someone is actually debugging a training run
        try:
            from PyImageLabeling.model.Utils import Utils as _U
            set_ml_verbose(
                _U.load_parameters().get("ml", {}).get("verbose", False))
        except Exception:
            set_ml_verbose(False)

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        log.info(f"Using device: {self.device}")

        self.model   = None
        self.trained = False
        self.probe   = None
        self._probe_val_items = None

        # Where the live model comes from. Without this there is no way to
        # tell a model loaded from disk from one trained in this session
        # (which only exists in memory until it is saved).
        self._model_origin = None   # "trained" | "loaded"
        self._model_saved  = False
        self._model_path   = None
        # the card of the live model (ModelCard), None when it has none
        self._model_card   = None

        self.image_size            = 416
        self.confidence_threshold  = 0.3
        self.nms_threshold         = 0.4
        self.segmentation_threshold = 0.5

        # FIX: training_mode must survive save/load
        self.training_mode       = None
        # heads the next training may use (ML settings); each one is
        # trained only if the annotations it learns from exist
        self.enable_segmentation = True
        self.enable_detection    = True
        self.batch_size          = 8
        self.num_epochs          = 50
        self.learning_rate       = 0.001
        self.backbone_name       = DEFAULT_BACKBONE
        self.use_pretrained      = True
        self.seg_backbone        = "resnet"
        # labels the next training learns (ML settings): None = all of
        # them. The pixels of the others count as background, or are
        # ignored by the loss.
        self.train_label_ids            = None
        self.other_labels_as_background = True
        # label statistics of the mask files (LabelStats), by file and date
        self._ml_label_stats_cache = {}

        # Tiles (segmentation on large images), as set for the next
        # training: "auto" uses them when an image is more than twice the
        # tile size (after scaling), "on" always, "off" never.
        self.tiling_mode  = "off"
        self.tile_size    = Tiling.DEFAULT_TILE_SIZE
        self.tile_overlap = Tiling.DEFAULT_OVERLAP
        self.tile_scale   = 1.0
        # how the training tiles are drawn (Tiling.SAMPLINGS), and the loss
        self.tile_sampling  = Tiling.DEFAULT_SAMPLING
        self.labelled_share = Tiling.LABELLED_SHARE
        self.seg_loss       = SEG_LOSS_CE
        self.seg_decoder    = DEFAULT_SEG_DECODER
        # DINOv2 backbone: number of its last blocks trained (0 = frozen)
        self.finetune_blocks = 0
        # epochs without progress on the validation before stopping (0 =
        # off: all the epochs, validation at the end only)
        self.patience = 0
        # ... and as used by the live model: None (whole image resized to
        # image_size) or {"tile_size", "overlap", "scale"}. Saved with it.
        self.tiling = None
        self._seg_val_sources = None

        self.ml_predictions_current    = []
        self.ml_prediction_items       = []
        self.ml_segmentation_predictions = None
        # the image the predictions on screen were made on: Accept paints
        # them on that image only
        self.ml_predictions_image = None

        self.label_id_to_class = {}
        self.class_to_label_id = {}
        self.val_metrics = {}
        self._det_val_loader = None
        self._seg_val_loader = None

    # ------------------------------------------------------------------
    # Train/val split + shared loss (used by training and evaluation)
    # ------------------------------------------------------------------

    @staticmethod
    def _split_train_val(items, val_every=5):
        """Deterministic split: every `val_every`-th item goes to val.

        Guarantees at least 1 val item when len(items) >= val_every,
        and never empties the train set.
        """
        if len(items) < val_every:
            return list(items), []
        train, val = [], []
        for i, it in enumerate(items):
            if (i + 1) % val_every == 0:
                val.append(it)
            else:
                train.append(it)
        if not val:
            val.append(train.pop())
        return train, val

    def _detection_batch_loss(self, images, targets, num_classes):
        """Forward + loss for one detection batch (no backward).

        Returns (loss_tensor, {"obj": float, "bbox": float, "cls": float}).
        Shared by the training loop and validation.
        """
        objectness, bbox_pred, class_pred, _ = self.model(images)
        gs = self.model.grid_size

        obj_t   = torch.zeros_like(objectness)
        bbox_t  = torch.zeros_like(bbox_pred)
        cls_t   = torch.zeros(images.size(0), gs, gs,
                              dtype=torch.long, device=self.device)

        for b in range(images.size(0)):
            boxes  = targets[b]["boxes"].to(self.device)
            labels = targets[b]["labels"].to(self.device)
            for bi, box in enumerate(boxes):
                if box.sum() <= 0:
                    continue
                x1, y1, x2, y2 = box
                cx = (x1 + x2) / 2;  cy = (y1 + y2) / 2
                w  =  x2 - x1;        h  =  y2 - y1
                gx = max(0, min(int(cx/self.image_size*gs), gs-1))
                gy = max(0, min(int(cy/self.image_size*gs), gs-1))
                stride = self.image_size / gs
                obj_t[b, gy, gx, 0] = 1.0
                bbox_t[b, gy, gx, 0] = (cx - gx*stride) / stride
                bbox_t[b, gy, gx, 1] = (cy - gy*stride) / stride
                bbox_t[b, gy, gx, 2] = torch.log(torch.clamp(w/stride/2, min=1e-6))
                bbox_t[b, gy, gx, 3] = torch.log(torch.clamp(h/stride/2, min=1e-6))
                lv = min(labels[bi].item(), num_classes - 1)
                cls_t[b, gy, gx] = lv

        pos = obj_t == 1;  neg = obj_t == 0
        pos_loss = F.binary_cross_entropy(objectness[pos], obj_t[pos]) \
                   if pos.any() else torch.tensor(0., device=self.device)
        neg_loss = F.binary_cross_entropy(objectness[neg], obj_t[neg])
        obj_loss = 5.0 * pos_loss + 0.5 * neg_loss

        obj_mask = obj_t > 0.5
        if obj_mask.any():
            bbox_loss = F.smooth_l1_loss(
                bbox_pred[obj_mask.expand_as(bbox_pred)],
                bbox_t   [obj_mask.expand_as(bbox_t)])
            sq = obj_mask.squeeze(-1)
            ct = torch.clamp(cls_t[sq], 0, num_classes - 1)
            cls_loss = F.cross_entropy(class_pred[sq], ct)
        else:
            bbox_loss = cls_loss = torch.tensor(0., device=self.device)

        loss = 2.0*obj_loss + 5.0*bbox_loss + 2.0*cls_loss
        return loss, {"obj": obj_loss.item(),
                      "bbox": bbox_loss.item(),
                      "cls": cls_loss.item()}

    @torch.no_grad()
    def evaluate_model(self):
        """Evaluate on held-out val loaders (built in train_model_core).

        Returns dict with det_loss / seg_loss / seg_miou (missing keys
        when the corresponding val set is empty).
        """
        out = {}
        probe = getattr(self, "probe", None)
        if probe is not None and getattr(self, "model", None) is None:
            try:
                return probe.evaluate(
                    list(getattr(self, "_probe_val_items", None) or []),
                    cancel_check=self._check_cancel)
            except Exception as e:
                ml_log(f"[eval] probe validation failed: {e}", force=True)
                return {}
        if self.model is None:
            return out
        was_training = self.model.training
        self.model.eval()
        num_classes = getattr(self.model, "num_classes", 2)
        det_val = getattr(self, "_det_val_loader", None)
        if det_val is not None:
            total, n = 0.0, 0
            for images, targets in det_val:
                self._check_cancel()
                images = images.to(self.device)
                loss, _ = self._detection_batch_loss(
                    images, targets, num_classes)
                total += loss.item()
                n += 1
            if n:
                out["det_loss"] = total / n
                out["n_val_det"] = n
        seg_sources = getattr(self, "_seg_val_sources", None)
        seg_val = getattr(self, "_seg_val_loader", None)
        if seg_sources and getattr(self, "tiling", None) is not None:
            out.update(self._evaluate_tiles(seg_sources, num_classes))
        elif seg_val is not None:
            total, n = 0.0, 0
            inter = torch.zeros(num_classes)
            union = torch.zeros(num_classes)
            for images, masks in seg_val:
                self._check_cancel()
                images = images.to(self.device)
                masks  = masks.to(self.device)
                _, _, _, seg_pred = self.model(images)
                if seg_pred is None:
                    continue
                total += F.cross_entropy(seg_pred, masks).item()
                n += 1
                pred = seg_pred.argmax(dim=1)
                valid = masks != TORCH_IGNORE
                for c in range(num_classes):
                    pc = (pred == c) & valid
                    mc = (masks == c)
                    inter[c] += (pc & mc).sum().cpu()
                    union[c] += (pc | mc).sum().cpu()
            if n:
                out["seg_loss"] = total / n
                out["n_val_seg"] = n
                out.update(LabelStats.iou_scores(
                    inter.tolist(), union.tolist(),
                    self.label_id_to_class.get(255)))
        if was_training:
            self.model.train()
        return out

    # ------------------------------------------------------------------
    # Collate
    # ------------------------------------------------------------------

    @staticmethod
    def detection_collate_fn(batch):
        images, targets = [], []
        for img, boxes, labels in batch:
            img = img.float() if isinstance(img, torch.Tensor) \
                  else torch.from_numpy(img).float()
            images.append(img)
            targets.append({
                "boxes":  boxes  if isinstance(boxes,  torch.Tensor) else torch.tensor(boxes,  dtype=torch.float32),
                "labels": labels if isinstance(labels, torch.Tensor) else torch.tensor(labels, dtype=torch.long),
            })
        return torch.stack(images, 0), targets

    # ------------------------------------------------------------------
    # Data collection
    # ------------------------------------------------------------------

    def _image_shapes(self, file_path):
        """(rectangles, ellipses, polygons) of an image, loaded or not.

        An image that is not loaded keeps the shapes read from the project
        files in left_* (moved into its ImageItem when it is loaded).
        """
        image_item = self.image_items.get(file_path)
        if image_item is not None:
            return (image_item.image_rectangles or [],
                    image_item.image_ellipses or [],
                    image_item.image_polygons or [])
        base = os.path.basename(file_path)
        return tuple(getattr(self, store, {}).get(base) or []
                     for store in ("left_rectangles", "left_ellipses",
                                   "left_polygons"))

    @staticmethod
    def _shape_label(shape):
        """Label id of a shape (ellipses keep it under "label")."""
        return shape.get('label_id', shape.get('label', 0))

    def collect_training_data(self, selected_paths=None, label_ids=None):
        """[(image path, [(x, y, w, h, label id)])]; with `label_ids`, only
        the shapes of those labels (and the images holding one)."""
        training_data = []
        paths = selected_paths if selected_paths is not None else self.file_paths

        for file_path in paths:
            rectangles, ellipses, polygons = self._image_shapes(file_path)
            annotations = []
            for r in rectangles:
                annotations.append((r.get('x',0), r.get('y',0),
                                     r.get('width',0), r.get('height',0),
                                     r.get('label_id',0)))
            for e in ellipses:
                annotations.append((e.get('x',0), e.get('y',0),
                                     e.get('width',0), e.get('height',0),
                                     e.get('label',0)))
            for p in polygons:
                pts = p.get('points', [])
                lid = p.get('label_id', 0)
                if pts:
                    xs = [pt['x'] for pt in pts]
                    ys = [pt['y'] for pt in pts]
                    annotations.append((min(xs), min(ys),
                                         max(xs)-min(xs), max(ys)-min(ys), lid))
            if label_ids is not None:
                annotations = [a for a in annotations if a[-1] in label_ids]
            if annotations:
                training_data.append((file_path, annotations))

        return training_data

    def _mask_files(self, file_path):
        """{label_id: mask path} of an image that is not loaded."""
        from PyImageLabeling.model.Masks import indexed_mask_key
        was_loaded = self.labeling_overview_was_loaded
        paths = self.labeling_overview_file_paths
        found = {}
        for label_id in self.label_items:
            key = indexed_mask_key(file_path, label_id, was_loaded, paths)
            if key is not None and key in paths:
                found[label_id] = paths[key]
        return found

    @staticmethod
    def _overlay_painted(overlay):
        """Painted pixels of a loaded overlay (boolean array), or None."""
        pix = overlay.labeling_overlay_pixmap
        if pix is None or pix.isNull():
            return None
        qimg = pix.toImage().convertToFormat(QImage.Format.Format_ARGB32)
        ptr  = qimg.bits()
        ptr.setsize(qimg.sizeInBytes())
        arr  = np.frombuffer(ptr, dtype=np.uint8).reshape(
                   (qimg.height(), qimg.width(), 4))
        return arr[:, :, 3] > 30

    def _painted_masks(self, file_path, label_ids=None):
        """[(label_id, painted boolean array)] of one image (with
        `label_ids`, of those labels only: the others are not read).

        A loaded image is read from its overlays (they hold the strokes
        that are not saved yet); any other image from its mask files, so
        that training does not have to load every image (and build a
        full-size ARGB overlay per label) just to read its masks.
        """
        image_item = self.image_items.get(file_path)
        if image_item is not None:
            if not hasattr(image_item, 'labeling_overlays'):
                return []
            return [(label_id, self._overlay_painted(overlay))
                    for label_id, overlay
                    in image_item.labeling_overlays.items()
                    if label_ids is None or label_id in label_ids]
        from PyImageLabeling.model.Masks import read_painted_mask
        return [(label_id, read_painted_mask(path))
                for label_id, path in self._mask_files(file_path).items()
                if label_ids is None or label_id in label_ids]

    def collect_segmentation_data(self, selected_paths=None, label_ids=None,
                                  ignored_ids=None):
        """[(image path, mask)]: per pixel, the label id painted there, or
        255 where nothing is painted.

        With `label_ids` (the labels learnt), only the images where one of
        them is painted are kept. The labels of `ignored_ids` are read too,
        their pixels set to IGNORED_LABEL (the loss leaves them out); any
        other label is not read: its pixels are background. Where a learnt
        label is painted over an ignored one, the learnt one wins.
        """
        segmentation_data = []
        paths = selected_paths if selected_paths is not None else self.file_paths
        ignored_ids = set(ignored_ids or ()) if label_ids is not None else set()
        wanted = (None if label_ids is None
                  else set(label_ids) | ignored_ids)
        ml_log("Collecting segmentation data")

        for file_path in paths:
            self._check_cancel()
            combined_mask = None
            learnt = False
            # ignored labels first: a learnt label painted over them wins
            masks = sorted(self._painted_masks(file_path, wanted),
                           key=lambda lp: lp[0] not in ignored_ids)
            for label_id, painted in masks:
                if painted is None:
                    continue
                if combined_mask is None:
                    combined_mask = np.full(painted.shape, 255, dtype=np.uint8)
                elif painted.shape != combined_mask.shape:
                    h, w = combined_mask.shape
                    painted = cv2.resize(
                        painted.astype(np.uint8) * 255,
                        (w, h), interpolation=cv2.INTER_NEAREST) > 0
                cnt = np.count_nonzero(painted)
                if cnt > 0:
                    if label_id in ignored_ids:
                        combined_mask[painted] = IGNORED_LABEL
                    else:
                        combined_mask[painted] = label_id
                        learnt = True
                    ml_log(f"  Label {label_id}: {cnt} painted pixels")
            if combined_mask is not None and learnt:
                segmentation_data.append((file_path, combined_mask))

        ml_log(f"Segmentation data: {len(segmentation_data)} images")
        return segmentation_data

    def ml_annotation_counts(self):
        """(annotated images, annotations) of the whole project.

        An annotation is a shape, or a label painted on an image. Loaded
        images are asked directly (unsaved strokes included); the others
        are counted from what the project files gave at load time (shapes,
        mask index), without decoding any mask: an image that is not loaded
        is not an unannotated one.
        """
        from PyImageLabeling.model.Masks import (
            IMAGE_EXTENSIONS, KEYWORD_SAVE_LABEL, image_base_from_mask_name)
        by_name, by_stem = {}, {}
        for key, loaded in self.labeling_overview_was_loaded.items():
            if loaded is not False or KEYWORD_SAVE_LABEL not in key:
                continue   # loaded masks are counted from their overlays
            left, _, right = key.rpartition(KEYWORD_SAVE_LABEL)
            try:
                label_id = int(right.split(".")[0])
            except ValueError:
                continue
            if label_id not in self.label_items:
                continue
            if left.lower().endswith(IMAGE_EXTENSIONS):
                by_name.setdefault(left, set()).add(label_id)
            else:
                by_stem.setdefault(image_base_from_mask_name(key),
                                   set()).add(label_id)

        images = total = 0
        for file_path in self.file_paths:
            count = sum(len(shapes) for shapes in self._image_shapes(file_path))
            image_item = self.image_items.get(file_path)
            if image_item is not None:
                count += self._painted_label_count(image_item)
            else:
                name = os.path.basename(file_path)
                stem = name.rsplit(".", 1)[0] if "." in name else name
                count += len(by_name.get(name) or by_stem.get(stem) or ())
            if count:
                images += 1
                total  += count
        return images, total

    def _painted_label_count(self, image_item):
        """Labels painted on a loaded image. A full pass over each overlay,
        so cached until the overlays of that image change."""
        stamp = tuple(
            (label_id, id(overlay.labeling_overlay_pixmap),
             overlay.get_is_edited(), overlay.get_is_undo_none())
            for label_id, overlay in image_item.labeling_overlays.items())
        cache = self.__dict__.setdefault("_ml_label_count_cache", {})
        hit = cache.get(image_item.path_image)
        if hit is not None and hit[0] == stamp:
            return hit[1]
        count = 0
        for overlay in image_item.labeling_overlays.values():
            painted = self._overlay_painted(overlay)
            if painted is not None and painted.any():
                count += 1
        cache[image_item.path_image] = (stamp, count)
        return count

    def ml_training_image_counts(self, selected_paths=None):
        """(images with shapes, images with painted pixels), cheaply: no
        mask is decoded (a mask file counts as painted). Only the labels
        the next training learns count (ML settings)."""
        paths = selected_paths if selected_paths is not None else self.file_paths
        chosen = self.ml_chosen_label_ids()
        n_det = n_seg = 0
        for file_path in paths:
            if any(chosen is None or self._shape_label(shape) in chosen
                   for shapes in self._image_shapes(file_path)
                   for shape in shapes):
                n_det += 1
            image_item = self.image_items.get(file_path)
            if image_item is None:
                files = self._mask_files(file_path)
                if chosen is not None:
                    files = set(files) & chosen
                if files:
                    n_seg += 1
                continue
            has_paint = getattr(self, "_has_painted_pixels", None)
            if has_paint is not None and chosen is None:
                painted = has_paint(image_item)
            else:
                painted = any(p is not None and p.any()
                              for _, p in self._painted_masks(file_path,
                                                              chosen))
            if painted:
                n_seg += 1
        return n_det, n_seg

    def ml_label_stat_sources(self, paths):
        """What the label statistics of `paths` are read from:
        ({path: {label id: mask file}}, {path: {label id: overlay}}).

        The overlays are those of loaded images holding strokes that are
        not saved (they must be read on the GUI thread); everything else
        comes from the mask files, which a thread can read.
        """
        files, overlays = {}, {}
        for path in paths:
            item = self.image_items.get(path)
            if item is None:
                found = self._mask_files(path)
                if found:
                    files[path] = found
                continue
            read_from = getattr(item, "mask_keys_read", {}) or {}
            for label_id, overlay in getattr(
                    item, "labeling_overlays", {}).items():
                key = read_from.get(label_id)
                mask_path = (self.labeling_overview_file_paths.get(key)
                             if key else None)
                if (not overlay.get_is_edited() and mask_path
                        and os.path.exists(mask_path)):
                    files.setdefault(path, {})[label_id] = mask_path
                elif overlay.get_is_edited() or not overlay.get_is_undo_none():
                    overlays.setdefault(path, {})[label_id] = overlay
        return files, overlays

    def ml_overlay_stats(self, overlay):
        """LabelStats.MaskStats of a loaded overlay (GUI thread), or None."""
        painted = self._overlay_painted(overlay)
        return None if painted is None else LabelStats.painted_stats(painted)

    def ml_chosen_label_ids(self):
        """Labels the next training learns, as chosen in the ML settings
        (those that still exist), or None: all of them."""
        chosen = getattr(self, "train_label_ids", None)
        if chosen is None:
            return None
        return {int(i) for i in chosen if int(i) in self.label_items}

    def _label_choice(self):
        """(learnt label ids or None, ignored label ids) of the next
        training, and its description for the log and the dialog."""
        chosen = self.ml_chosen_label_ids()
        if chosen is None:
            return None, set(), "all"
        if not chosen:
            raise RuntimeError(
                "No label is chosen in ML > Settings (Labels to Learn).")
        names = ", ".join(self._get_label_name(i) for i in sorted(chosen))
        others = set(self.label_items) - chosen
        ignored = set()
        if others and not getattr(self, "other_labels_as_background", True):
            if IGNORED_LABEL in self.label_items:
                raise RuntimeError(
                    f"Label id {IGNORED_LABEL} is reserved when the other "
                    f"labels are ignored: count them as background.")
            ignored = others
        if len(chosen) == 1:
            text = f"{names} against the background (binary)"
        else:
            text = names
        if others:
            text += (" · other labels: "
                     + ("ignored" if ignored else "background"))
        return chosen, ignored, text

    # ------------------------------------------------------------------
    # Label helpers
    # ------------------------------------------------------------------

    def _get_label_name(self, label_id):
        if label_id in self.label_items:
            return self.label_items[label_id].get_name()
        return f"label_{label_id}"

    def _get_label_by_name(self, label_name):
        if label_name is None:
            return None, None
        for lid, item in self.label_items.items():
            if item.get_name() == label_name:
                return lid, item.get_color()
        return None, None

    # ------------------------------------------------------------------
    # Training — core (runs in worker thread)
    # ------------------------------------------------------------------

    def train_model_core(self, selected_paths=None,
                         epoch_callback=None, log_callback=None,
                         status_callback=None, stats_callback=None,
                         cancel_event=None):
        """Train a model on the annotated images.

        `stats_callback`, when given, receives dicts for the training dialog:
        {"kind": "setup", ...} once the network is built (settings, classes,
        what the train images hold) and {"kind": "epoch", ...} after each
        epoch (losses, reference loss, accuracy and IoU on the training
        batches, tiles holding each class, time, GPU memory).

        Once `cancel_event` (a threading.Event) is set, the training stops
        at its next batch or image by raising TrainingCancelled; the caller
        then drops what was trained (ml_clear_trained_state).
        """
        self._cancel_event = cancel_event
        try:
            self._train(selected_paths, epoch_callback, log_callback,
                        status_callback, stats_callback)
        finally:
            # evaluate_model() and the data readers also run outside a
            # training: they must not see this one's cancellation
            self._cancel_event = None

    def _check_cancel(self):
        """Stop the training here if the user has cancelled it."""
        event = getattr(self, "_cancel_event", None)
        if event is not None and event.is_set():
            raise TrainingCancelled()

    def _train(self, selected_paths, epoch_callback, log_callback,
               status_callback, stats_callback):
        self._stats_callback = stats_callback

        def log(msg):
            # console echo goes through logging (DEBUG); the progress
            # dialog keeps its own log_callback
            ml_log(msg)
            if log_callback:
                log_callback(msg)

        def status(msg):
            # what the progress dialog shows before the first epoch
            if status_callback:
                status_callback(msg)

        self.tiling = None
        status("Reading the annotations…")
        # FIX: collect once, with the same selected_paths throughout. A head
        # disabled in the ML settings gets no data, so it is not trained.
        use_detection    = getattr(self, "enable_detection", True)
        use_segmentation = getattr(self, "enable_segmentation", True)
        label_ids, ignored_ids, self._labels_text = self._label_choice()
        if label_ids is not None:
            log(f"Labels learnt: {self._labels_text}")
        detection_data    = (self.collect_training_data(selected_paths,
                                                        label_ids)
                             if use_detection else [])
        segmentation_data = (self.collect_segmentation_data(
                                 selected_paths, label_ids, ignored_ids)
                             if use_segmentation else [])
        if not use_detection:
            log("Detection head disabled in the settings: shapes ignored")
        if not use_segmentation:
            log("Segmentation head disabled in the settings: painted "
                "pixels ignored")

        has_detection    = len(detection_data)    > 0
        has_segmentation = len(segmentation_data) > 0

        log(f"Detection annotations:    {len(detection_data)} images")
        log(f"Segmentation annotations: {len(segmentation_data)} images")

        if has_detection and has_segmentation:
            self.training_mode = "both"
        elif has_detection:
            self.training_mode = "detection"
        elif has_segmentation:
            self.training_mode = "segmentation"
        elif label_ids is not None:
            raise RuntimeError(
                "No training data available: none of the labels chosen in "
                "ML > Settings is annotated on the selected images.")
        else:
            raise RuntimeError(
                "No training data available. Please annotate at least 1 image.")

        log(f"Training mode: {self.training_mode.upper()}")

        # ---- build label mapping ----------------------------------------
        all_label_ids = set()
        for _, anns in detection_data:
            for *_, label_id in anns:
                all_label_ids.add(label_id)
        for _, mask in segmentation_data:
            for lid in np.unique(mask).tolist():
                if ignored_ids and lid == IGNORED_LABEL:
                    continue        # no class: left out of the loss
                all_label_ids.add(int(lid))

        if not all_label_ids:
            raise RuntimeError(
                "No labels found in annotations. Please annotate with at least one label.")

        sorted_ids = sorted(all_label_ids)
        self.label_id_to_class = {}
        self.class_to_label_id = {}
        # Reserve class-0 for background (label_id=255)
        self.label_id_to_class[255] = 0
        self.class_to_label_id[0]   = 255
        for idx, orig_id in enumerate(sorted_ids):
            self.label_id_to_class[orig_id] = idx
            self.class_to_label_id[idx]     = orig_id

        num_classes = len(sorted_ids)
        log(f"Training with {num_classes} classes")
        for orig, cls in sorted(self.label_id_to_class.items()):
            name = self.label_items[orig].get_name() \
                   if orig in self.label_items else "background"
            log(f"  {orig} ('{name}') → class {cls}")

        max_cls = max(self.label_id_to_class.values())
        if max_cls >= num_classes:
            raise ValueError(
                f"Class ID {max_cls} exceeds num_classes {num_classes}")

        # ---- dataloaders (train + held-out val, no augmentation) -----
        det_train, det_val = self._split_train_val(detection_data)
        seg_train, seg_val = self._split_train_val(segmentation_data)
        log(f"Train: {len(det_train)} det + {len(seg_train)} seg | "
            f"Val: {len(det_val)} det + {len(seg_val)} seg")
        self._train_summary = self._data_summary(
            num_classes, det_train, det_val, seg_train, seg_val, status)

        self._old_dinov2_setting(log)

        detection_loader = None
        if det_train:
            ds = ObjectDetectionDataset(
                [p for p, _ in det_train],
                [a for _, a in det_train],
                self.label_id_to_class,
                self.image_size, augment=True)
            detection_loader = DataLoader(
                ds, batch_size=self.batch_size, shuffle=True,
                num_workers=0, collate_fn=MLPredictor.detection_collate_fn)
            log(f"Detection dataloader: {len(detection_loader)} batches")

        self._det_val_loader = None
        if det_val:
            ds = ObjectDetectionDataset(
                [p for p, _ in det_val],
                [a for _, a in det_val],
                self.label_id_to_class,
                self.image_size, augment=False)
            self._det_val_loader = DataLoader(
                ds, batch_size=self.batch_size, shuffle=False,
                num_workers=0, collate_fn=MLPredictor.detection_collate_fn)

        # ---- segmentation: whole images resized, or tiles of them -------
        self.tiling = (self._resolve_tiling(segmentation_data, log)
                       if has_segmentation else None)
        segmentation_loader   = None
        seg_ignore            = -100      # F.cross_entropy's default
        tile_cache            = None
        self._seg_val_loader  = None
        self._seg_val_sources = None
        try:
            if self.tiling is not None:
                tile_cache = Tiling.TileCache(self.tiling["scale"])
                segmentation_loader, self._seg_val_sources = \
                    self._tile_loaders(tile_cache, seg_train, seg_val,
                                       log, status)
                seg_ignore = Tiling.IGNORE_INDEX
                # the masks are in the cache now: do not keep them in RAM
                # (about 50 MB per 8192 px image) for the whole training
                segmentation_data = seg_train = seg_val = None
            else:
                if seg_train:
                    ds = SegmentationDataset(
                        [p for p, _ in seg_train],
                        [m for _, m in seg_train],
                        self.label_id_to_class,
                        self.image_size, augment=True)
                    segmentation_loader = DataLoader(
                        ds, batch_size=self.batch_size, shuffle=True,
                        num_workers=0)
                    log(f"Segmentation dataloader: "
                        f"{len(segmentation_loader)} batches")
                if seg_val:
                    ds = SegmentationDataset(
                        [p for p, _ in seg_val],
                        [m for _, m in seg_val],
                        self.label_id_to_class,
                        self.image_size, augment=False)
                    self._seg_val_loader = DataLoader(
                        ds, batch_size=self.batch_size, shuffle=False,
                        num_workers=0)

            self._train_network(
                num_classes, has_segmentation, detection_loader,
                segmentation_loader, seg_ignore, log, status,
                epoch_callback)
        finally:
            self._seg_val_sources = None
            if tile_cache is not None:
                tile_cache.close()

    def _train_network(self, num_classes, has_segmentation, detection_loader,
                       segmentation_loader, seg_ignore, log, status,
                       epoch_callback):
        """Build the network, train it, evaluate it on the val split."""
        # ---- model ------------------------------------------------------
        backbone   = getattr(self, 'backbone_name',  DEFAULT_BACKBONE)
        pretrained = getattr(self, 'use_pretrained', True)
        decoder    = getattr(self, 'seg_decoder', DEFAULT_SEG_DECODER)
        finetune   = getattr(self, 'finetune_blocks', 0)
        log(f"Backbone: {backbone} | Pretrained: {pretrained}"
            + (f" | Decoder: {SEG_DECODER_NAMES[decoder]}"
               if has_segmentation else ""))
        self.model = FastObjectDetectorWithSegmentation(
            num_classes=num_classes,
            pretrained=pretrained,
            enable_segmentation=has_segmentation,
            backbone_name=backbone,
            seg_decoder=decoder)
        self.model = self.model.to(self.device)
        self._check_cancel()        # loading the weights takes a moment
        if self.tiling is not None:
            self._check_tile_size(self.tiling["tile_size"])

        optimizer = torch.optim.AdamW(
            self._param_groups(finetune, pretrained, log),
            lr=getattr(self, 'learning_rate', 0.001))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.num_epochs)

        log(f"Device: {self.device} | Epochs: {self.num_epochs} | "
            f"Batch: {self.batch_size} | LR: {optimizer.param_groups[0]['lr']}")
        stopper = _EarlyStopping(self._patience(log))
        status(f"Training…\nepoch 1/{self.num_epochs}")
        self._emit_stats(dict(
            getattr(self, "_train_summary", None) or {},
            kind="setup",
            input=self._input_description(),
            unit="tiles" if self.tiling is not None else "images",
            tiles_per_epoch=(len(segmentation_loader.dataset)
                             if segmentation_loader is not None else None),
            labels=getattr(self, "_labels_text", "all"),
            loss=self._loss_description(),
            backbone=self._network_description(),
            pretrained=pretrained,
            device=str(self.device), epochs=self.num_epochs,
            patience=stopper.patience,
            batch=self.batch_size,
            lr=optimizer.param_groups[0]['lr']))

        self.model.train()
        best_loss = float('inf')

        for epoch in range(self.num_epochs):
            total_loss = num_batches = 0
            avg_obj = avg_bbox = avg_cls = 0.0
            started = time.monotonic()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            det_loss = seg_loss = None
            seg_acc = None

            # -- detection batches --
            if detection_loader:
                total_obj = total_bbox = total_cls = 0.0
                for images, targets in detection_loader:
                    self._check_cancel()
                    images = images.to(self.device)
                    optimizer.zero_grad()

                    loss, info = self._detection_batch_loss(
                        images, targets, num_classes)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
                    optimizer.step()

                    total_loss += loss.item()
                    total_obj  += info["obj"]
                    total_bbox += info["bbox"]
                    total_cls  += info["cls"]
                    num_batches += 1

                n = len(detection_loader)
                avg_obj  = total_obj  / n
                avg_bbox = total_bbox / n
                avg_cls  = total_cls  / n
                det_loss = (total_loss / num_batches) if num_batches else None

            # -- segmentation batches --
            if segmentation_loader:
                seg_acc = {}
                loss_sum, steps, fitted = self._seg_epoch(
                    segmentation_loader, optimizer, seg_ignore, seg_acc)
                total_loss  += loss_sum
                num_batches += steps
                seg_loss = loss_sum / steps if steps else None
                if fitted is not None:
                    log(f"GPU out of memory with batches of "
                        f"{segmentation_loader.batch_size}: going on with "
                        f"batches of {fitted}")
                    segmentation_loader = DataLoader(
                        segmentation_loader.dataset, batch_size=fitted,
                        shuffle=True, num_workers=0)

            scheduler.step()

            avg_loss = total_loss / num_batches if num_batches else 0.0
            if avg_loss < best_loss:
                best_loss = avg_loss

            if stopper.patience:
                status(f"Epoch {epoch + 1}/{self.num_epochs}: "
                       f"validation…")
                stopper.update(epoch + 1, self.evaluate_model(), self.model)

            if epoch_callback:
                epoch_callback(epoch + 1, self.num_epochs, avg_loss)
            stats = self._epoch_stats(
                epoch + 1, avg_loss, det_loss, seg_loss, seg_acc,
                time.monotonic() - started,
                segmentation_loader.batch_size if segmentation_loader
                else None)
            stats.update(stopper.stats())
            self._emit_stats(stats)

            if (epoch + 1) % 10 == 0 or epoch == 0:
                log(f"Epoch [{epoch+1}/{self.num_epochs}] "
                    f"Loss: {avg_loss:.4f} | Obj: {avg_obj:.4f} | "
                    f"BBox: {avg_bbox:.4f} | Cls: {avg_cls:.4f}")
            if stopper.patience and stopper.metrics is not None:
                log(f"  validation {stopper.describe()}")
            if stopper.should_stop():
                log(f"Early stop at epoch {epoch + 1}: no progress on the "
                    f"validation for {stopper.patience} epochs")
                break

        if stopper.restore(self.model):
            log(f"Weights of epoch {stopper.best_epoch} kept (best "
                f"validation: {stopper.describe(best=True)})")
            self._emit_stats({"kind": "stopped",
                              "epoch": stopper.last_epoch,
                              "best_epoch": stopper.best_epoch,
                              "total": self.num_epochs,
                              "patience": stopper.patience})

        self.trained = True
        # trained in this session, so it exists in memory only
        self._model_origin = "trained"
        self._model_saved  = False
        self._model_path   = None
        self._model_card   = None
        log(f"TRAINING COMPLETE! Best loss: {best_loss:.4f}")

        # ---- held-out evaluation --------------------------------------
        status("Evaluating on the validation images…")
        try:
            # with a patience, the kept weights are already evaluated
            self.val_metrics = (dict(stopper.best_metrics)
                                if stopper.best_metrics is not None
                                else self.evaluate_model())
        except Exception as e:
            ml_log(f"[eval] validation failed: {e}", force=True)
            self.val_metrics = {}
        if self.val_metrics:
            parts = []
            if "det_loss" in self.val_metrics:
                parts.append(
                    f"det loss={self.val_metrics['det_loss']:.4f}")
            if "seg_loss" in self.val_metrics:
                parts.append(
                    f"seg loss={self.val_metrics['seg_loss']:.4f}")
            if "seg_miou" in self.val_metrics:
                parts.append(
                    f"mIoU (labels)={self.val_metrics['seg_miou']:.3f}")
            if "seg_miou_all" in self.val_metrics:
                parts.append(f"mIoU (with background)="
                             f"{self.val_metrics['seg_miou_all']:.3f}")
            log("VAL: " + (" | ".join(parts) if parts else "n/a"))
        else:
            log("VAL: skipped (need ≥5 annotated images for a val split)")

    def _patience(self, log):
        """Patience of this training: 0 when off, or when there is no
        validation to watch."""
        try:
            patience = max(0, int(getattr(self, "patience", 0) or 0))
        except (TypeError, ValueError):
            patience = 0
        if not patience:
            return 0
        if not (getattr(self, "_seg_val_sources", None)
                or getattr(self, "_seg_val_loader", None) is not None
                or getattr(self, "_det_val_loader", None) is not None):
            log("Patience ignored: no validation images (at least 5 "
                "annotated images are needed to keep some aside)")
            return 0
        log(f"Patience: {patience} epochs (validation at every epoch)")
        return patience

    def _old_dinov2_setting(self, log=None):
        """The former "DINOv2-linear" segmentation head (seg_backbone =
        "dinov2": frozen DINOv2-S, 1x1 conv on the whole image squeezed to
        448 px) is now a case of the network: a DINOv2 backbone, frozen,
        with the linear decoder."""
        if getattr(self, "seg_backbone", "resnet") != "dinov2":
            return
        if not DinoBackbone.is_dinov2(getattr(self, "backbone_name", "")):
            self.backbone_name = DinoBackbone.DEFAULT_DINOV2
        self.seg_decoder = SEG_DECODER_LINEAR
        self.finetune_blocks = 0
        self.seg_backbone = "resnet"
        if log:
            log(f"DINOv2-linear setting: {self.backbone_name} backbone, "
                f"frozen, linear decoder")

    def _param_groups(self, finetune, pretrained, log):
        """Parameters of the optimizer. A DINOv2 encoder is frozen but its
        last `finetune` blocks, trained at a lower rate (all of them,
        without the pretrained weights: random features are no use)."""
        ext = self.model.backbone
        if not hasattr(ext, "set_trainable_blocks"):
            return self.model.parameters()
        if not pretrained:
            finetune = len(ext.dino.encoder.layer)
            log("DINOv2 without its pretrained weights: the whole encoder "
                "is trained")
        n = ext.set_trainable_blocks(finetune)
        encoder = ext.encoder_parameters()
        ids = {id(p) for p in encoder}
        rest = [p for p in self.model.parameters()
                if p.requires_grad and id(p) not in ids]
        lr = getattr(self, 'learning_rate', 0.001)
        log("DINOv2 encoder: frozen" if n == 0 else
            f"DINOv2 encoder: last {n} block(s) fine-tuned at "
            f"lr {lr * DinoBackbone.FINETUNE_LR_FACTOR:g}")
        groups = [{"params": rest}]
        if encoder:
            groups.append({"params": encoder,
                           "lr": lr * DinoBackbone.FINETUNE_LR_FACTOR})
        return groups

    def _network_description(self):
        """Backbone and decoder of the live network, in words."""
        net = self.model
        text = getattr(net, "backbone_name", DEFAULT_BACKBONE)
        blocks = getattr(net.backbone, "trainable_blocks", None)
        if blocks is not None:
            text += (", frozen" if blocks == 0
                     else f", last {blocks} block(s) fine-tuned")
        if net.enable_segmentation:
            text += f", {SEG_DECODER_NAMES[net.seg_decoder]} decoder"
        return text

    # ------------------------------------------------------------------
    # Figures for the training dialog
    # ------------------------------------------------------------------

    def _emit_stats(self, stats):
        callback = getattr(self, "_stats_callback", None)
        if callback is None or not stats:
            return
        try:
            callback(stats)
        except Exception as e:
            ml_log(f"[train] stats callback failed: {e}")

    def _data_summary(self, num_classes, det_train, det_val, seg_train,
                      seg_val, status):
        """Classes of the training (name, colour) and what the training
        images hold: number of images and of pixels of each class."""
        classes = []
        for c in range(num_classes):
            orig = self.class_to_label_id.get(c)
            item = self.label_items.get(orig) if orig is not None else None
            if item is not None:
                color = item.get_color()
                classes.append({"cls": c, "name": item.get_name(),
                                "color": (color.red(), color.green(),
                                          color.blue())})
            else:
                classes.append({"cls": c, "name": "Background",
                                "color": None})
        images, pixels = {}, {}
        ignored = 0
        if seg_train:
            status("Counting the annotated pixels…")
            lut = np.full(256, -1, dtype=np.int64)
            for orig, c in self.label_id_to_class.items():
                lut[int(orig)] = c
            for _, mask in seg_train:
                self._check_cancel()
                counts = np.bincount(np.asarray(mask).ravel(), minlength=256)
                for orig in np.nonzero(counts)[0]:
                    c = int(lut[orig])
                    if c < 0:
                        if orig == IGNORED_LABEL:
                            ignored += int(counts[orig])
                        continue
                    images[c] = images.get(c, 0) + 1
                    pixels[c] = pixels.get(c, 0) + int(counts[orig])
        return {"classes": classes,
                "train_images": len(seg_train) + len(det_train),
                "val_images": len(seg_val) + len(det_val),
                "images_per_class": images, "pixels_per_class": pixels,
                "ignored_pixels": ignored}

    def _input_description(self):
        """How the network sees the images, in words."""
        t = getattr(self, "tiling", None)
        if t is not None:
            scale = {1.0: "full resolution", 0.5: "half resolution",
                     0.25: "quarter resolution"}.get(
                         t["scale"], f"scale {t['scale']:g}")
            text = (f"tiles of {t['tile_size']} px, overlap "
                    f"{t['overlap']} px, {scale}; "
                    f"{self._sampling_description()}")
        else:
            text = f"whole images resized to {self.image_size} px"
        if getattr(self, "training_mode", "") == "both" and t is not None:
            text += (f" (detection: whole images resized to "
                     f"{self.image_size} px)")
        return text

    def _sampling_description(self):
        sampling = Tiling.normalize_sampling(
            getattr(self, "tile_sampling", Tiling.DEFAULT_SAMPLING))
        if sampling == Tiling.SAMPLING_RANDOM:
            return "tiles drawn anywhere"
        share = Tiling.normalize_share(
            getattr(self, "labelled_share", Tiling.LABELLED_SHARE))
        text = f"{100 * share:.0f} % of them centred on a label"
        if sampling == Tiling.SAMPLING_BALANCED:
            text += ", labels balanced"
        return text

    def _loss_description(self):
        if getattr(self, "seg_loss", SEG_LOSS_CE) == SEG_LOSS_CE_DICE:
            return "cross-entropy + Dice"
        return "cross-entropy"

    def _epoch_stats(self, epoch, loss, det_loss, seg_loss, acc, seconds,
                     batch):
        """Figures of an epoch. The reference loss is the cross-entropy of a
        model that answers the class proportions of the epoch's pixels for
        every pixel, without looking at the image (their entropy)."""
        out = {"kind": "epoch", "epoch": epoch, "total": self.num_epochs,
               "loss": loss, "det_loss": det_loss, "seg_loss": seg_loss,
               "seconds": seconds, "batch": batch}
        if torch.cuda.is_available():
            out["gpu_bytes"] = int(torch.cuda.max_memory_allocated())
        if acc and "conf" in acc:
            conf = acc["conf"].double().cpu().numpy()
            per_class = conf.sum(axis=1)
            total = per_class.sum()
            if total > 0:
                p = per_class[per_class > 0] / total
                out["reference"] = float(-(p * np.log(p)).sum())
                diag = np.diag(conf)
                out["pixel_accuracy"] = float(diag.sum() / total)
                union = conf.sum(axis=0) + per_class - diag
                out["train_iou"] = {c: float(diag[c] / union[c])
                                    for c in range(len(diag)) if union[c] > 0}
                # what the network learnt from (after the tile sampling)
                out["seen"] = {c: float(per_class[c] / total)
                               for c in range(len(per_class))}
            out["present"] = [int(n) for n in acc["present"].cpu().tolist()]
            out["inputs"] = int(acc["inputs"])
        if acc and acc.get("loss_steps") and "dice_sum" in acc:
            # the reference is a cross-entropy: compare it with that part
            out["ce"] = acc["ce_sum"] / acc["loss_steps"]
            out["dice"] = acc["dice_sum"] / acc["loss_steps"]
        return out

    # ------------------------------------------------------------------
    # Tiles (segmentation on large images)
    # ------------------------------------------------------------------

    def _resolve_tiling(self, segmentation_data, log):
        """Tiling of the coming training, as chosen in the settings: None
        (whole images resized) or {"tile_size", "overlap", "scale"}."""
        if not segmentation_data:
            return None
        if str(getattr(self, "tiling_mode", "off")).lower() != "on":
            log(f"Segmentation input: whole images resized to "
                f"{self.image_size} px")
            return None
        tile = Tiling.normalize_tile_size(
            getattr(self, "tile_size", Tiling.DEFAULT_TILE_SIZE))
        backbone = getattr(self, "backbone_name", DEFAULT_BACKBONE)
        if backbone.startswith("ViT") and tile != 224:
            log(f"{backbone} only takes 224 px inputs: tiles of 224 px")
            tile = 224
        overlap = Tiling.normalize_overlap(
            getattr(self, "tile_overlap", Tiling.DEFAULT_OVERLAP), tile)
        scale = Tiling.normalize_scale(getattr(self, "tile_scale", 1.0))
        return {"tile_size": tile, "overlap": overlap, "scale": scale}

    def _tile_loaders(self, cache, seg_train, seg_val, log, status):
        """Decode the annotated images into `cache`. Returns (training
        DataLoader of random tiles, validation TileSources)."""
        # a value with no class (IGNORED_LABEL) is left out of the loss
        lut = np.full(256, Tiling.IGNORE_INDEX, dtype=np.uint8)
        for orig_id, class_id in self.label_id_to_class.items():
            lut[int(orig_id)] = class_id
        background = self.label_id_to_class.get(255)
        point_classes = sorted(c for c in set(self.label_id_to_class.values())
                               if c != background)

        items = list(seg_train) + list(seg_val)
        sources = []
        for i, (path, mask) in enumerate(items):
            self._check_cancel()
            status(f"Preparing the tiles…\nimage {i + 1}/{len(items)}")
            source = cache.add(path, lut[mask], point_classes)
            if source is None:
                log(f"  cannot read {os.path.basename(path)}: skipped")
            sources.append(source)
        train = [s for s in sources[:len(seg_train)] if s is not None]
        val   = [s for s in sources[len(seg_train):] if s is not None]
        if not train:
            raise RuntimeError("None of the annotated images could be read.")

        t = self.tiling
        ds = TileDataset(train, t["tile_size"], augment=True,
                         sampling=getattr(self, "tile_sampling",
                                          Tiling.DEFAULT_SAMPLING),
                         labelled_share=getattr(self, "labelled_share",
                                                Tiling.LABELLED_SHARE))
        log(f"Tiles: {t['tile_size']} px, overlap {t['overlap']} px, "
            f"scale {t['scale']:g} | {len(ds)} tiles per epoch | "
            f"{self._sampling_description()}")
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True,
                            num_workers=0)
        return loader, val

    def _check_tile_size(self, tile):
        """Fail early, and clearly, when the backbone refuses the tiles."""
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                self.model(torch.zeros(1, 3, tile, tile, device=self.device))
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as e:
            raise RuntimeError(
                f"The {self.model.backbone_name} backbone does not take "
                f"tiles of {tile} px ({e}). Choose another tile size in the "
                f"ML settings.") from e
        finally:
            self.model.train(was_training)

    def _seg_train_step(self, images, masks, optimizer, ignore_index,
                        acc=None):
        optimizer.zero_grad()
        _, _, _, seg_pred = self.model(images)
        if seg_pred is None:
            return None
        ce = F.cross_entropy(seg_pred, masks, ignore_index=ignore_index)
        loss, dice = ce, None
        if getattr(self, "seg_loss", SEG_LOSS_CE) == SEG_LOSS_CE_DICE:
            dice = dice_loss(seg_pred, masks, ignore_index,
                             self.label_id_to_class.get(255))
            loss = ce + dice
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
        optimizer.step()
        if acc is not None:
            self._accumulate_seg_stats(acc, seg_pred.detach(), masks,
                                       ignore_index)
            acc["ce_sum"] = acc.get("ce_sum", 0.0) + ce.item()
            acc["loss_steps"] = acc.get("loss_steps", 0) + 1
            if dice is not None:
                acc["dice_sum"] = acc.get("dice_sum", 0.0) + dice.item()
        return loss.item()

    @staticmethod
    @torch.no_grad()
    def _accumulate_seg_stats(acc, logits, masks, ignore_index):
        """Add a training batch to `acc`: confusion matrix (target × pred,
        pixels), number of inputs holding each class, number of inputs."""
        c = logits.shape[1]
        pred = logits.argmax(dim=1)
        valid = (masks != ignore_index) & (masks >= 0) & (masks < c)
        conf = torch.bincount(masks[valid] * c + pred[valid],
                              minlength=c * c).reshape(c, c)
        present = torch.stack([((masks == k) & valid).flatten(1).any(1).sum()
                               for k in range(c)])
        if "conf" in acc:
            acc["conf"] += conf
            acc["present"] += present
        else:
            acc["conf"], acc["present"] = conf, present
        acc["inputs"] = acc.get("inputs", 0) + masks.size(0)

    def _seg_steps(self, images, masks, optimizer, ignore_index, acc=None):
        """Train on one batch; when the GPU runs out of memory, on its two
        halves instead (recursively).

        Returns (sum of the losses, number of steps, size of the largest
        part that fitted).
        """
        try:
            loss = self._seg_train_step(images, masks, optimizer,
                                        ignore_index, acc)
            return (0.0, 0, images.size(0)) if loss is None \
                else (loss, 1, images.size(0))
        except torch.cuda.OutOfMemoryError:
            if images.size(0) <= 1:
                raise
        # out of the except block: its traceback, which holds the graph of
        # the failed step, is gone before the retry
        optimizer.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        half = images.size(0) // 2
        l1, n1, f1 = self._seg_steps(images[:half], masks[:half],
                                     optimizer, ignore_index, acc)
        l2, n2, f2 = self._seg_steps(images[half:], masks[half:],
                                     optimizer, ignore_index, acc)
        return l1 + l2, n1 + n2, min(f1, f2)

    def _seg_epoch(self, loader, optimizer, ignore_index, acc=None):
        """One pass over the segmentation batches.

        Returns (sum of the losses, number of steps, batch size to use from
        now on, or None when every batch fitted in GPU memory).
        """
        total, steps, fitted = 0.0, 0, None
        for images, masks in loader:
            self._check_cancel()
            images = images.to(self.device)
            masks  = masks.to(self.device)
            loss, n, fit = self._seg_steps(images, masks, optimizer,
                                           ignore_index, acc)
            total += loss
            steps += n
            if fit < images.size(0):
                fitted = fit if fitted is None else min(fitted, fit)
        return total, steps, fitted

    def _seg_logits(self, tiles):
        """Segmentation logits [B, C, t, t] of uint8 RGB tiles [B, t, t, 3],
        split in halves when the GPU runs out of memory."""
        try:
            x = torch.from_numpy(np.ascontiguousarray(tiles)).to(self.device)
            x = x.permute(0, 3, 1, 2).float().div_(255.0)
            mean = torch.from_numpy(IMAGENET_MEAN).to(self.device)
            std  = torch.from_numpy(IMAGENET_STD).to(self.device)
            x = (x - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)
            _, _, _, seg = self.model(self._net_input(x))
            return seg.float() if seg is not None else seg
        except torch.cuda.OutOfMemoryError:
            if len(tiles) <= 1:
                raise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        half = len(tiles) // 2
        return torch.cat([self._seg_logits(tiles[:half]),
                          self._seg_logits(tiles[half:])])

    def _tile_batches(self, image, grid, fill=0):
        """(tiles of the grid as a uint8 batch, their grid entries)."""
        tile = self.tiling["tile_size"]
        size = max(1, int(self.batch_size))
        for i in range(0, len(grid), size):
            batch = grid[i:i + size]
            yield (np.stack([Tiling.crop(image, y0, x0, tile, fill)
                             for y0, x0, _, _ in batch]), batch)

    def _prediction_progress(self, done, total):
        """Tell the progress callback (ml_progress, set by the controller
        around a prediction) how many tiles are done; it may raise
        PredictionCancelled."""
        callback = getattr(self, "ml_progress", None)
        if callback is not None:
            callback(done, total)

    @torch.no_grad()
    def _predict_seg_tiled(self, image_rgb):
        """(classes, confidences) of a whole image, at its size, by a
        sliding window of overlapping tiles."""
        t = self.tiling
        h0, w0 = image_rgb.shape[:2]
        image = Tiling.rescale(image_rgb, t["scale"])
        h, w = image.shape[:2]
        seg_cls  = np.zeros((h, w), dtype=np.uint8)
        seg_conf = np.zeros((h, w), dtype=np.float32)
        grid = Tiling.tile_grid(h, w, t["tile_size"], t["overlap"])
        done = 0
        self._prediction_progress(0, len(grid))
        for tiles, batch in self._tile_batches(image, grid):
            probs = torch.softmax(self._seg_logits(tiles), dim=1)
            done += len(batch)
            self._prediction_progress(done, len(grid))
            conf, cls = torch.max(probs, dim=1)
            conf = conf.cpu().numpy()
            cls  = cls.to(torch.uint8).cpu().numpy()
            for j, (y0, x0, (ky0, ky1), (kx0, kx1)) in enumerate(batch):
                part = (j, slice(ky0 - y0, ky1 - y0), slice(kx0 - x0, kx1 - x0))
                seg_cls[ky0:ky1, kx0:kx1]  = cls[part]
                seg_conf[ky0:ky1, kx0:kx1] = conf[part]
        if (h, w) != (h0, w0):
            seg_cls  = cv2.resize(seg_cls, (w0, h0),
                                  interpolation=cv2.INTER_NEAREST)
            seg_conf = cv2.resize(seg_conf, (w0, h0),
                                  interpolation=cv2.INTER_LINEAR)
        return seg_cls, seg_conf

    @torch.no_grad()
    def _evaluate_tiles(self, sources, num_classes):
        """Validation through the same sliding window as the prediction:
        seg_loss (per pixel) and mIoU on the whole val images."""
        t = self.tiling
        ignore = Tiling.IGNORE_INDEX
        inter = torch.zeros(num_classes, dtype=torch.float64)
        union = torch.zeros(num_classes, dtype=torch.float64)
        total, pixels = 0.0, 0
        for source in sources:
            h, w = source.shape
            grid = Tiling.tile_grid(h, w, t["tile_size"], t["overlap"])
            for tiles, batch in self._tile_batches(source.image, grid):
                self._check_cancel()
                logits = self._seg_logits(tiles)
                target = np.stack([
                    Tiling.crop(source.mask, y0, x0, t["tile_size"], ignore)
                    for y0, x0, _, _ in batch]).astype(np.int64)
                kept = np.zeros(target.shape, dtype=bool)
                for j, (y0, x0, (ky0, ky1), (kx0, kx1)) in enumerate(batch):
                    kept[j, ky0 - y0:ky1 - y0, kx0 - x0:kx1 - x0] = True
                target[~kept] = ignore
                target = torch.from_numpy(target).to(self.device)
                valid = target != ignore
                total += F.cross_entropy(logits, target, ignore_index=ignore,
                                         reduction="sum").item()
                pixels += int(valid.sum().item())
                pred = logits.argmax(dim=1)
                for c in range(num_classes):
                    pc = (pred == c) & valid
                    mc = target == c
                    inter[c] += (pc & mc).sum().item()
                    union[c] += (pc | mc).sum().item()
        out = {}
        if pixels:
            out["seg_loss"] = total / pixels
            out["n_val_seg"] = len(sources)
            out.update(LabelStats.iou_scores(
                inter.tolist(), union.tolist(),
                self.label_id_to_class.get(255)))
        return out

    @torch.no_grad()
    def _al_tiled_entropy(self, image_path):
        """Normalized mean entropy of the segmentation over (at most
        AL_MAX_TILES) tiles spread over the image, or None."""
        import math
        bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        t = self.tiling
        image = Tiling.rescale(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                               t["scale"])
        h, w = image.shape[:2]
        grid = Tiling.evenly_spaced(
            Tiling.tile_grid(h, w, t["tile_size"], t["overlap"]),
            AL_MAX_TILES)
        total, count, n_cls = 0.0, 0, 2
        for tiles, batch in self._tile_batches(image, grid):
            probs = torch.softmax(self._seg_logits(tiles), dim=1)
            ent = -(probs * torch.log(probs + 1e-6)).sum(dim=1)
            total += ent.mean().item() * len(batch)
            count += len(batch)
            n_cls = max(probs.shape[1], 2)
        if not count:
            return None
        return (total / count) / math.log(n_cls)

    # ------------------------------------------------------------------
    # Training — public entry point (shows modal progress dialog)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Apply persisted ML settings → instance attributes
    # ------------------------------------------------------------------

    def _apply_ml_params(self):
        """Sync instance attributes from Utils.load_parameters() before training."""
        from PyImageLabeling.model.Utils import Utils
        params    = Utils.load_parameters()
        ml        = params.get("ml", {})

        self.num_epochs          = ml.get("num_epochs",           self.num_epochs)
        self.batch_size          = ml.get("batch_size",           self.batch_size)
        self.learning_rate       = ml.get("learning_rate",        self.learning_rate)
        self.image_size          = ml.get("image_size",           self.image_size)
        self.enable_segmentation = ml.get("enable_segmentation",  self.enable_segmentation)
        self.enable_detection    = ml.get("enable_detection",     self.enable_detection)
        self.confidence_threshold = ml.get("confidence_threshold", self.confidence_threshold)
        self.nms_threshold        = ml.get("nms_threshold",        self.nms_threshold)
        self.use_pretrained       = ml.get("pretrained",           True)
        seg = ml.get("seg_backbone", "resnet")
        self.seg_backbone = seg if seg in ("resnet", "dinov2") else "resnet"
        self.other_labels_as_background = bool(
            ml.get("other_labels_background", True))
        # "on" = tiles; anything else (also "auto", an early value of this
        # setting) = whole images, the default
        self.tiling_mode  = ("on" if str(ml.get("tiling", "off")).lower()
                             == "on" else "off")
        self.tile_size    = Tiling.normalize_tile_size(
            ml.get("tile_size", Tiling.DEFAULT_TILE_SIZE))
        self.tile_overlap = Tiling.normalize_overlap(
            ml.get("tile_overlap", Tiling.DEFAULT_OVERLAP), self.tile_size)
        self.tile_scale   = Tiling.normalize_scale(ml.get("tile_scale", 1.0))
        self.tile_sampling  = Tiling.normalize_sampling(
            ml.get("tile_sampling", Tiling.DEFAULT_SAMPLING))
        self.labelled_share = Tiling.normalize_share(
            ml.get("labelled_share", Tiling.LABELLED_SHARE))
        decoder = ml.get("seg_decoder", DEFAULT_SEG_DECODER)
        self.seg_decoder = (decoder if decoder in SEG_DECODERS
                            else DEFAULT_SEG_DECODER)
        try:
            self.finetune_blocks = max(0, int(ml.get("finetune_blocks", 0)))
        except (TypeError, ValueError):
            self.finetune_blocks = 0
        try:
            self.patience = max(0, int(ml.get("patience", 0)))
        except (TypeError, ValueError):
            self.patience = 0
        seg_loss = ml.get("seg_loss", SEG_LOSS_CE)
        self.seg_loss = seg_loss if seg_loss in SEG_LOSSES else SEG_LOSS_CE
        backbone = ml.get("backbone_name", DEFAULT_BACKBONE)
        if backbone not in BACKBONE_NAMES:
            log.warning(f"[MLPredictor] Unknown backbone '{backbone}', using {DEFAULT_BACKBONE}")
            backbone = DEFAULT_BACKBONE
        self.backbone_name = backbone
        self._old_dinov2_setting()
        log.info(f"[MLPredictor] Params applied — backbone={self.backbone_name}, "
               f"seg_backbone={self.seg_backbone}, "
               f"epochs={self.num_epochs}, lr={self.learning_rate}, "
               f"img_size={self.image_size}, pretrained={self.use_pretrained}, "
               f"tiles={self.tiling_mode} {self.tile_size}px "
               f"overlap={self.tile_overlap}px scale={self.tile_scale:g}")

    def train_model(self, selected_paths=None):
        self._apply_ml_params()
        n_images = len(selected_paths) if selected_paths else len(self.file_paths)
        from PyImageLabeling.view.TrainingDialog import TrainingDialog
        self._progress_dialog = TrainingDialog(n_images)
        self._progress_dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
        self._progress_dialog.show()

        self._training_worker = TrainingWorker(self, selected_paths)
        self._training_worker.epoch_done.connect(self._on_epoch_done)
        self._training_worker.stats.connect(self._progress_dialog.on_stats)
        self._training_worker.progress.connect(self._on_training_log)
        self._training_worker.status.connect(self._on_training_status)
        self._training_worker.finished.connect(self._on_training_finished)
        self._training_worker.cancelled.connect(self._on_training_cancelled)
        self._training_worker.error.connect(self._on_training_error)
        self._progress_dialog.cancel_requested.connect(
            self._training_worker.cancel)
        self._training_worker.start()

    def _on_epoch_done(self, current, total, loss):
        self._progress_dialog.on_epoch(current, total, loss)

    def _on_training_log(self, message):
        log.info(message)
        self._progress_dialog.add_log(message)

    def _on_training_status(self, message):
        self._progress_dialog.set_status(message)

    def _on_training_finished(self):
        # The model just replaced whatever was loaded/trained before, and it
        # only exists in memory: say so, so nobody mistakes it for the file
        # they loaded at startup.
        self._model_origin = "trained"
        self._model_saved  = False
        self._model_path   = None
        self._model_card   = None
        try:
            # the new model joins the model list (it replaces the previous
            # unsaved one)
            self.controller.ml_models_trained()
        except Exception:
            log.exception("Could not add the trained model to the list")
        try:
            self.controller.ml_update_status()
        except Exception:
            pass
        # (training reads the masks of the images that are not loaded from
        # their files: there are no ImageItems to release afterwards)
        # the dialog stays open with the results, until the user closes it
        self._progress_dialog.finish(getattr(self, "val_metrics", {}) or {},
                                     self.training_mode,
                                     self._display_num_classes())

    def _display_num_classes(self):
        if getattr(self, "model", None) is not None:
            return self.model.num_classes
        probe = getattr(self, "probe", None)
        if probe is not None:
            return probe.num_classes
        return "?"

    def _on_training_cancelled(self):
        # nothing of a cancelled training is kept (the previous model was
        # already dropped when it started); frees its GPU memory too
        self.ml_clear_trained_state()
        try:
            self.controller.ml_update_status()
        except Exception:
            pass
        self._progress_dialog.cancelled()
        try:
            self.controller.view.statusBar().showMessage(
                "Training cancelled", 5000)
        except Exception:
            pass

    def _on_training_error(self, error_msg):
        self._progress_dialog.fail()
        # the previous model was already dropped when training started
        try:
            self.controller.ml_update_status()
        except Exception:
            pass
        QMessageBox.critical(
            None, "Training Failed",
            f"Error during training:\n{error_msg}")

    # ------------------------------------------------------------------
    # Prediction — detection
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict_image(self, image_path, confidence_threshold=None):
        if not self.trained or self.model is None:
            return []
        # Only run if model was trained on detection data
        if self.training_mode not in ("detection", "both"):
            return []

        if confidence_threshold is None:
            confidence_threshold = self.confidence_threshold

        image = cv2.imread(image_path)
        if image is None:
            return []

        original_h, original_w = image.shape[:2]
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        img_r = cv2.resize(image_rgb, (self.image_size, self.image_size))
        img_n = (img_r.astype(np.float32)/255.0
                 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        tensor = (torch.from_numpy(img_n)
                  .permute(2,0,1).float().unsqueeze(0).to(self.device))

        self.model.eval()
        objectness, bbox_pred, class_pred, _ = self.model(tensor)

        boxes_l, scores_l, classes_l = self.model.predict_boxes(
            objectness, bbox_pred, class_pred,
            image_size=self.image_size, conf_threshold=confidence_threshold)

        sx = original_w / self.image_size
        sy = original_h / self.image_size
        predictions = []

        for box, score, class_id in zip(boxes_l[0], scores_l[0], classes_l[0]):
            x1, y1, x2, y2 = box
            x1, y1 = int(x1*sx), int(y1*sy)
            x2, y2 = int(x2*sx), int(y2*sy)
            orig_lid   = self.class_to_label_id.get(int(class_id), 0)
            label_name = (self.label_items[orig_lid].get_name()
                          if orig_lid in self.label_items
                          else f"label_{orig_lid}")
            predictions.append((x1, y1, x2-x1, y2-y1, float(score), label_name))

        return predictions

    # ------------------------------------------------------------------
    # Prediction — segmentation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict_segmentation(self, image_path, confidence_threshold=None):
        probe = getattr(self, "probe", None)
        if probe is not None and self.trained:
            return self._predict_segmentation_probe(
                image_path, confidence_threshold)
        if not self.trained or self.model is None:
            return None
        # Only run if model was trained on segmentation data
        if self.training_mode not in ("segmentation", "both"):
            return None

        if confidence_threshold is None:
            confidence_threshold = self.segmentation_threshold

        image = cv2.imread(image_path)
        if image is None:
            return None

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        del image
        self.model.eval()
        if getattr(self, "tiling", None) is not None:
            seg_cls, seg_conf = self._predict_seg_tiled(image_rgb)
        else:
            seg_cls, seg_conf = self._predict_seg_resized(image_rgb)
            if seg_cls is None:
                return None
        return self._seg_predictions(seg_cls, seg_conf, confidence_threshold)

    @torch.no_grad()
    def _predict_seg_resized(self, image_rgb):
        """(classes, confidences) of the whole image resized to image_size,
        brought back to the image size; (None, None) without a seg head."""
        original_h, original_w = image_rgb.shape[:2]
        img_r = cv2.resize(image_rgb, (self.image_size, self.image_size))
        img_n = (img_r.astype(np.float32)/255.0
                 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        tensor = (torch.from_numpy(img_n)
                  .permute(2,0,1).float().unsqueeze(0).to(self.device))

        _, _, _, seg_pred = self.model(self._net_input(tensor))
        if seg_pred is None:
            return None, None
        seg_pred = seg_pred.float()

        seg_probs  = torch.softmax(seg_pred, dim=1)
        seg_cls    = torch.argmax(seg_probs, dim=1).squeeze(0).cpu().numpy()
        seg_conf   = torch.max(seg_probs,    dim=1)[0].squeeze(0).cpu().numpy()

        seg_cls  = cv2.resize(seg_cls.astype(np.uint8),
                              (original_w, original_h),
                              interpolation=cv2.INTER_NEAREST)
        seg_conf = cv2.resize(seg_conf,
                              (original_w, original_h),
                              interpolation=cv2.INTER_LINEAR)
        return seg_cls, seg_conf

    def _seg_predictions(self, seg_cls, seg_conf, confidence_threshold):
        """{label id: binary mask (0/255)} of the pixels predicted with at
        least `confidence_threshold`. The background (255) is left out:
        nothing can be drawn or accepted with it."""
        high_conf = seg_conf >= confidence_threshold
        original_h, original_w = seg_cls.shape
        predictions_by_label = {}

        for class_id, orig_lid in self.class_to_label_id.items():
            if orig_lid == 255:
                continue
            class_mask  = (seg_cls == class_id) & high_conf
            pixel_count = np.count_nonzero(class_mask)
            if pixel_count > 0:
                binary = np.zeros((original_h, original_w), dtype=np.uint8)
                binary[class_mask] = 255
                predictions_by_label[orig_lid] = binary
                ml_log(f"  Predicted label {orig_lid} "
                      f"('{self._get_label_name(orig_lid)}'): "
                      f"{pixel_count} pixels above {confidence_threshold:.2f}")

        return predictions_by_label

    @torch.no_grad()
    def _predict_segmentation_probe(self, image_path,
                                    confidence_threshold=None):
        """Same {orig_label_id: binary mask} contract, via the DINO probe."""
        if confidence_threshold is None:
            confidence_threshold = self.segmentation_threshold
        try:
            seg_cls, seg_conf = self.probe.predict(image_path)
        except Exception:
            return None
        high_conf = seg_conf >= confidence_threshold
        predictions_by_label = {}
        for class_id, orig_lid in self.probe.class_to_label_id.items():
            class_id = int(class_id)
            orig_lid = int(orig_lid)
            class_mask = (seg_cls == class_id) & high_conf
            pixel_count = int(np.count_nonzero(class_mask))
            if pixel_count > 0:
                binary = np.zeros_like(seg_cls, dtype=np.uint8)
                binary[class_mask] = 255
                predictions_by_label[orig_lid] = binary
                ml_log(f"  Predicted label {orig_lid} "
                       f"('{self._get_label_name(orig_lid)}'): "
                       f"{pixel_count} pixels above "
                       f"{confidence_threshold:.2f}")
        return predictions_by_label

    # ------------------------------------------------------------------
    # Visualisation
    # ------------------------------------------------------------------

    def ml_visualize_predictions(self, predictions):
        self.ml_clear_predictions_visual()
        if not predictions:
            return

        for pred in predictions:
            if len(pred) == 6:
                x, y, w, h, confidence, label_name = pred
            elif len(pred) == 5:
                x, y, w, h, confidence = pred
                label_name = None
            else:
                continue

            _, color = self._get_label_by_name(label_name)
            if color is None:
                color = QColor(0, 100, 255, 180)
            else:
                color = QColor(color.red(), color.green(), color.blue(), 180)

            rect_item = QGraphicsRectItem(x, y, w, h)
            pen = QPen(color)
            pen.setWidth(2)
            pen.setStyle(Qt.PenStyle.DashLine)
            rect_item.setPen(pen)
            rect_item.setBrush(QBrush(Qt.BrushStyle.NoBrush))
            rect_item.setZValue(10)
            self.zoomable_graphics_view.scene.addItem(rect_item)
            self.ml_prediction_items.append(rect_item)

            label_text = f"{label_name}: {confidence:.2f}" if label_name \
                         else f"{confidence:.2f}"
            text_item = QGraphicsTextItem(label_text)
            text_item.setPos(x + 5, y - 20)
            text_item.setDefaultTextColor(color)
            text_item.setZValue(10)
            self.zoomable_graphics_view.scene.addItem(text_item)
            self.ml_prediction_items.append(text_item)

    def ml_visualize_segmentation(self, predictions_by_label):
        if not predictions_by_label:
            ml_log("No segmentation predictions to visualize")
            return

        self.ml_segmentation_predictions = predictions_by_label

        for label_id, mask in predictions_by_label.items():
            if not isinstance(mask, np.ndarray) or label_id == 255:
                continue

            h, w = mask.shape
            rgba = np.zeros((h, w, 4), dtype=np.uint8)

            if label_id in self.label_items:
                c = self.label_items[label_id].get_color()
                color = np.array([c.red(), c.green(), c.blue(), 120], dtype=np.uint8)
                label_name = self.label_items[label_id].get_name()
            else:
                color = np.array([255, 0, 0, 120], dtype=np.uint8)
                label_name = f"label_{label_id}"

            rgba[mask > 0] = color
            ml_log(f"  Label {label_id} ('{label_name}'): "
                   f"{np.count_nonzero(mask > 0)} pixels (preview)")

            qimg    = QImage(rgba.data, w, h, w*4,
                             QImage.Format.Format_RGBA8888).copy()
            pixmap  = QPixmap.fromImage(qimg)
            item    = QGraphicsPixmapItem(pixmap)
            item.setZValue(9)
            self.zoomable_graphics_view.scene.addItem(item)
            self.ml_prediction_items.append(item)

    def ml_clear_predictions_visual(self):
        for item in self.ml_prediction_items[:]:
            try:
                if item.scene() is not None:
                    self.zoomable_graphics_view.scene.removeItem(item)
            except (RuntimeError, AttributeError):
                pass
        self.ml_prediction_items.clear()

    def ml_forget_predictions(self):
        """Drop the segmentation predicted last, not only its picture:
        Accept painted it afterwards, after Clear or on another image."""
        self.ml_segmentation_predictions = None
        self.ml_predictions_image = None
        self.ml_clear_predictions_visual()

    def ml_predictions_are_current(self):
        """True when the predictions in memory were made on the image
        shown now."""
        current = self.current_image_item
        return (current is not None
                and self.ml_predictions_image is not None
                and current.path_image == self.ml_predictions_image)

    # ------------------------------------------------------------------
    # Accept predictions
    # ------------------------------------------------------------------

    def ml_accept_predictions(self, ml_predictions_current):
        """Convert bbox predictions into rectangle annotations."""
        if not ml_predictions_current:
            return 0

        current_image = self.current_image_item
        if current_image is None:
            return 0

        count = skipped = 0

        for pred in ml_predictions_current:
            if len(pred) == 6:
                x, y, w, h, confidence, label_name = pred
            elif len(pred) == 5:
                x, y, w, h, confidence = pred
                label_name = None
            else:
                continue

            predicted_label_id, predicted_color = self._get_label_by_name(label_name)
            if predicted_label_id is None or predicted_color is None:
                ml_log(f"Warning: label '{label_name}' not found, skipping")
                skipped += 1
                continue

            rect_data = {
                "x": int(x), "y": int(y),
                "width": int(w), "height": int(h),
                "label_id": predicted_label_id,
            }
            current_image.image_rectangles.append(rect_data)

            rect_item = RectangleItem(
                rect_data["x"], rect_data["y"],
                rect_data["width"], rect_data["height"],
                predicted_color)
            rect_item.setZValue(2)
            rect_item.model_ref = rect_data
            rect_item.label_id  = predicted_label_id
            self.zoomable_graphics_view.scene.addItem(rect_item)
            count += 1

        ml_log(f"Accepted {count} predictions"
               + (f", skipped {skipped}" if skipped else ""))

        current_image.update_labeling_overlay()
        self.controller.ml_update_stats()
        # FIX: clear the visual only after successfully writing annotations
        self.ml_clear_predictions_visual()

        return count

    def ml_accept_segmentation(self):
        """Paint segmentation predictions into their respective overlays."""
        preds = getattr(self, 'ml_segmentation_predictions', None)
        if not preds:
            ml_log("No segmentation predictions to accept")
            return False

        current_image = self.current_image_item
        if current_image is None:
            ml_log("No current image", force=True)
            return False
        if not self.ml_predictions_are_current():
            # predicted on another image (the scene was cleared since)
            ml_log("Segmentation predicted on another image: not accepted")
            self.ml_forget_predictions()
            return False

        ml_log(f"Accepting segmentation for {len(preds)} label(s)")

        for label_id, mask in preds.items():
            # overlays are lazy: create the one of a label with no paint yet
            if current_image.ensure_labeling_overlay(label_id) is None:
                ml_log(f"ERROR: No overlay for label {label_id}", force=True)
                continue

            overlay = current_image.labeling_overlays[label_id]
            if overlay.labeling_overlay_pixmap is None:
                ml_log(f"ERROR: No pixmap for label {label_id}", force=True)
                continue

            if label_id not in self.label_items:
                ml_log(f"ERROR: Label {label_id} not in label_items", force=True)
                continue

            c     = self.label_items[label_id].get_color()
            color = QColor(c.red(), c.green(), c.blue(), 255)

            h, w      = mask.shape
            painted   = mask > 0
            pix_count = np.count_nonzero(painted)
            if pix_count == 0:
                continue

            rgba = np.zeros((h, w, 4), dtype=np.uint8)
            rgba[painted] = [color.red(), color.green(), color.blue(), 255]

            qimg   = QImage(rgba.data, w, h, w*4,
                            QImage.Format.Format_RGBA8888).copy()
            pixmap = QPixmap.fromImage(qimg)

            painter = overlay.get_painter()
            painter.drawPixmap(0, 0, pixmap)
            # refresh THIS overlay (display, "edited" flag, undo): the
            # image's update_labeling_overlay() only refreshes the overlay
            # of the selected label, so the other labels were drawn in
            # their pixmap but never shown nor saved
            overlay.update()
            ml_log(f"  Painted {pix_count} pixels → label {label_id} "
                  f"('{self._get_label_name(label_id)}')")

        current_image.update_icon_file()
        try:
            self.ml_invalidate_caches(current_image.path_image)
        except AttributeError:
            pass
        self.ml_forget_predictions()
        return True

    # ------------------------------------------------------------------
    # Active learning — uncertainty sampling
    # ------------------------------------------------------------------

    def _al_preprocess(self, image_path):
        """Shared preprocessing (same as predict_*). Returns tensor or None."""
        image = cv2.imread(image_path)
        if image is None:
            return None
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img_r = cv2.resize(image_rgb, (self.image_size, self.image_size))
        img_n = (img_r.astype(np.float32)/255.0
                 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        return (torch.from_numpy(img_n)
                .permute(2, 0, 1).float().unsqueeze(0).to(self.device))

    @staticmethod
    def _binary_entropy(p):
        eps = 1e-6
        p = torch.clamp(p, eps, 1.0 - eps)
        return -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))

    @torch.no_grad()
    def al_uncertainty(self, image_path):
        """Uncertainty score in [0, 1] (higher = label me first).

        Mean of normalized entropies of the trained heads:
        detection objectness map and/or segmentation softmax.
        Returns 0.0 when nothing can be scored.
        """
        if not self.trained or self.model is None:
            return 0.0
        segmenting = self.training_mode in ("segmentation", "both")
        detecting  = self.training_mode in ("detection", "both")
        # with tiles, the segmentation is scored on tiles of the image
        tiled = segmenting and getattr(self, "tiling", None) is not None
        tensor = None
        if detecting or not tiled:
            tensor = self._al_preprocess(image_path)
            if tensor is None:
                return 0.0
        was_training = self.model.training
        self.model.eval()
        try:
            import math
            scores = []
            if tensor is not None:
                objectness, _, _, seg_pred = self.model(tensor)
                if detecting:
                    ent = self._binary_entropy(objectness).mean().item()
                    scores.append(ent / math.log(2))
                if segmenting and not tiled and seg_pred is not None:
                    probs = torch.softmax(seg_pred, dim=1)
                    ent = -(probs * torch.log(probs + 1e-6)).sum(dim=1).mean()
                    n_cls = max(seg_pred.shape[1], 2)
                    scores.append(ent.item() / math.log(n_cls))
            if tiled:
                score = self._al_tiled_entropy(image_path)
                if score is not None:
                    scores.append(score)
            if not scores:
                return 0.0
            return float(max(0.0, min(1.0, sum(scores) / len(scores))))
        finally:
            if was_training:
                self.model.train()

    def al_rank_unlabeled(self, progress_cb=None, cancel_cb=None):
        """Rank unlabeled images by uncertainty, descending.

        Returns [(file_path, score)]. progress_cb(done, total) is called
        per image; cancel_cb() returning True aborts (partial ranking).
        """
        paths = self.ml_get_unlabeled_images()
        ranked = []
        for i, path in enumerate(paths):
            if cancel_cb is not None:
                try:
                    if cancel_cb():
                        break
                except Exception:
                    pass
            try:
                score = self.al_uncertainty(path)
            except Exception as e:
                ml_log(f"[active-learning] {path}: {e}", force=True)
                score = 0.0
            ranked.append((path, score))
            if progress_cb is not None:
                try:
                    progress_cb(i + 1, len(paths))
                except Exception:
                    pass
        ranked.sort(key=lambda t: -t[1])
        return ranked

    # ------------------------------------------------------------------
    # Save / load
    # ------------------------------------------------------------------

    def save_model_file(self, directory, model_name="ml_model"):

        model_name = re.sub(r'[<>:"/\\|?*]', '_', model_name)

        filename = f"{model_name}.pth"
        path = os.path.join(directory, filename)
        probe = getattr(self, "probe", None)

        if self.model is not None:
            num_classes = self.model.num_classes
            backbone_name = getattr(self.model, "backbone_name", "resnet18")
            enable_seg = self.model.enable_segmentation
            enable_det = getattr(self.model, "enable_detection", True)
            seg_decoder = getattr(self.model, "seg_decoder",
                                  SEG_DECODER_SIMPLE)
            state = self.model.state_dict()
        elif probe is not None:
            num_classes = probe.num_classes
            backbone_name = "dinov2-linear"
            enable_seg = True
            enable_det = False
            seg_decoder = None
            state = None
        else:
            raise RuntimeError("nothing trained to save")

        torch.save({
            'model_state_dict': state,

            'num_classes': num_classes,
            'backbone_name': backbone_name,
            'enable_segmentation': enable_seg,
            'enable_detection': enable_det,
            'seg_decoder': seg_decoder,
            'seg_backbone': getattr(self, "seg_backbone", "resnet"),
            'probe': probe.save_dict() if probe is not None else None,

            'label_id_to_class': self.label_id_to_class,
            'class_to_label_id': self.class_to_label_id,

            'training_mode': self.training_mode,
            'image_size': self.image_size,
            'tiling': getattr(self, "tiling", None),
            'confidence_threshold': self.confidence_threshold,
            'nms_threshold': self.nms_threshold,
            'segmentation_threshold': self.segmentation_threshold,
            'val_metrics': getattr(self, "val_metrics", {}),

        }, path)

        log.info(f"ML model saved to {path}")
        self.ml_mark_model_saved(path)

        # the card names the labels: without it the file only knows their
        # numbers in this project
        card = ModelCard.build_card(
            self.ml_card_labels(),
            training=ModelCard.training_summary(self))
        card_error = None
        try:
            ModelCard.write_card(path, card)
            self._model_card = card
        except OSError as e:
            log.error(f"Model saved, but its card could not be written: {e}")
            card_error = str(e)
        return {"path": path, "card_error": card_error}

    def load_model_file(self, file_path):
        self.ml_load_error = None
        if not os.path.exists(file_path):
            log.error(f"Model file not found: {file_path}")
            return False

        try:
            # weights_only=True: refuse any pickle'd custom object / code
            # path. The checkpoints we write are plain dicts (tensors,
            # numbers, strings, lists, dicts), so this stays compatible
            # while pinning the safe default on torch < 2.6 too.
            # read in RAM: on the GPU the file and the network would both
            # take room (a large encoder would not fit twice)
            ck = torch.load(file_path, map_location="cpu",
                            weights_only=True)

            # 🔑 Récupérer les paramètres EXACTS du modèle sauvegardé
            num_classes = ck.get('num_classes', 2)
            backbone = ck.get('backbone_name', 'resnet18')
            enable_seg = ck.get('enable_segmentation', True)
            enable_det = ck.get('enable_detection', True)

            ml_log("=== LOADING MODEL ===")
            ml_log(f"Path: {file_path}")
            ml_log(f"Backbone: {backbone}")
            ml_log(f"Num classes: {num_classes}")
            ml_log(f"Segmentation: {enable_seg}")
            ml_log(f"Detection: {enable_det}")

            if ck.get("probe") is not None:
                from PyImageLabeling.model.ML.DinoProbe import DinoLinearProbe
                self.probe = DinoLinearProbe.from_dict(
                    ck["probe"], device=self.device)
                self.model = None
                self._probe_val_items = None
            else:
                self.probe = None
                self._probe_val_items = None
                # 🔥 Reconstruire le modèle EXACTEMENT comme à l'entraînement
                self.model = FastObjectDetectorWithSegmentation(
                    num_classes=num_classes,
                    pretrained=False,
                    enable_segmentation=enable_seg,
                    enable_detection=enable_det,
                    backbone_name=backbone,
                    # saved before the FPN head: the last-layer head
                    seg_decoder=ck.get('seg_decoder') or SEG_DECODER_SIMPLE,
                )

                # Charger les poids
                self.model.load_state_dict(ck['model_state_dict'])
                ck['model_state_dict'] = None

                # Device + eval
                self.model.eval()
                self._model_to_device(self.model, reduce=True)

            # Restaurer les métadonnées
            self.label_id_to_class = ck.get('label_id_to_class', {})
            self.class_to_label_id = ck.get('class_to_label_id', {})

            self.image_size = ck.get('image_size', 416)
            # models saved before tiles: whole image, as they were trained
            self.tiling = self._checked_tiling(ck.get('tiling'))
            self.confidence_threshold = ck.get('confidence_threshold', 0.3)
            self.nms_threshold = ck.get('nms_threshold', 0.4)
            self.segmentation_threshold = ck.get('segmentation_threshold', 0.5)
            self.training_mode = ck.get('training_mode', None)
            self.val_metrics = ck.get('val_metrics', {})
            self.seg_backbone = ck.get('seg_backbone', 'resnet')
            self._det_val_loader = None
            self._seg_val_loader = None

            self.trained = True
            self._model_origin = "loaded"
            self._model_saved  = True
            self._model_path   = file_path
            # the labels are matched to the project by the model list
            # (ModelList, MLEvents.ml_models_add)
            self._model_card = ModelCard.read_card(
                file_path, self.ml_class_to_label_id())

            log.info(f"✅ Model loaded successfully from {file_path}")
            return True

        except Exception as e:
            log.error(f"❌ Error loading model: {e}")
            import traceback
            traceback.print_exc()
            self.ml_load_error = str(e)
            if isinstance(e, MemoryError):
                # the network stayed in RAM: not a usable live model
                self.model, self.trained = None, False
                self._empty_gpu_cache()
            return False

    @staticmethod
    def _checked_tiling(tiling):
        """Tiling read from a model file, or None (whole image)."""
        if not isinstance(tiling, dict):
            return None
        try:
            tile = Tiling.normalize_tile_size(tiling["tile_size"])
            return {"tile_size": tile,
                    "overlap": Tiling.normalize_overlap(
                        tiling.get("overlap", 0), tile),
                    "scale": Tiling.normalize_scale(tiling.get("scale", 1.0))}
        except (KeyError, TypeError, ValueError):
            return None

    def load_image_for_training(self, path_image):
        if self.image_items.get(path_image) is not None:
            return
        from PyImageLabeling.model.ImageItem import ImageItem
        image_item = ImageItem(
            self.view, self.controller, path_image,
            self.icon_button_files.get(path_image),
            self.labeling_overview_was_loaded,
            self.labeling_overview_file_paths,
        )
        self.image_items[path_image] = image_item

        base = os.path.basename(path_image)
        if base in self.left_rectangles:
            image_item.image_rectangles = self.left_rectangles.pop(base)
        if base in self.left_ellipses:
            image_item.image_ellipses   = self.left_ellipses.pop(base)
        if base in self.left_polygons:
            image_item.image_polygons   = self.left_polygons.pop(base)

        if self.label_items and self.current_label_item is not None:
            image_item.update_labeling_overlays(
                self.label_items,
                self.current_label_item.get_label_id())

        ml_log(f"[load_image_for_training] Loaded {base}")

    def is_trained(self):
        return self.trained

    # ------------------------------------------------------------------
    # Which model is live, and what can it actually do?
    #
    # Single source of truth for the UI. The status bar used to ask
    # hasattr(model, "enable_segmentation") on the *predictor*, where that
    # attribute never existed, and the prediction path asked
    # hasattr(model.model, ...) on the *net* — which is None for a DINO
    # probe. So a DINO model reported no segmentation and the UI silently
    # drew nothing, while a ResNet model worked.
    # ------------------------------------------------------------------

    def ml_model_info(self):
        """Describe the model that would predict right now."""
        probe = getattr(self, "probe", None)
        net   = getattr(self, "model", None)
        mode  = getattr(self, "training_mode", None)

        trained = bool(self.trained) and (net is not None or probe is not None)

        kind        = None
        can_detect  = False
        can_segment = False

        if probe is not None:
            kind        = "DINOv2 linear probe"
            can_segment = True
        elif net is not None:
            backbone = getattr(net, "backbone_name", DEFAULT_BACKBONE)
            kind     = f"ResNet head ({backbone})"
            if getattr(net, "enable_segmentation", False):
                decoder = getattr(net, "seg_decoder", SEG_DECODER_SIMPLE)
                kind = (f"ResNet head ({backbone}, "
                        f"{SEG_DECODER_NAMES[decoder]} decoder)")
            if DinoBackbone.is_dinov2(backbone):
                kind = kind.replace("ResNet head", "Network", 1)
            can_segment = (bool(getattr(net, "enable_segmentation", False))
                           and mode in ("segmentation", "both"))
            can_detect  = (bool(getattr(net, "enable_detection", False))
                           and mode in ("detection", "both"))

        origin = self._model_origin if trained else None
        return {
            "trained":     trained,
            "kind":        kind,
            "origin":      origin,            # "loaded" | "trained" | None
            "saved":       bool(self._model_saved),
            "path":        self._model_path,
            "can_detect":  can_detect,
            "can_segment": can_segment,
            # names of the project labels its predictions land on
            "labels":      ([self._label_name_or_number(lid)
                             for _, lid in self.ml_model_classes()]
                            if trained else []),
            "card":        bool(trained and self.ml_model_card()),
        }

    # ------------------------------------------------------------------
    # Labels of the live model, and its card (ModelCard)
    # ------------------------------------------------------------------

    def ml_class_to_label_id(self):
        """{class: label id} of the live model (the probe keeps its own)."""
        probe = getattr(self, "probe", None)
        if probe is not None:
            return dict(probe.class_to_label_id)
        return dict(self.class_to_label_id or {})

    def ml_model_classes(self):
        """[(class, label id)] the live model predicts, background left
        out."""
        return ModelCard.model_classes(self.ml_class_to_label_id())

    def ml_card_labels(self):
        """The labels of the live model as the card names them: the
        project's names and colours for the label ids it predicts."""
        metrics = getattr(self, "val_metrics", None) or {}
        ious = metrics.get("seg_iou") or {}
        out = []
        for cls, lid in self.ml_model_classes():
            item = (getattr(self, "label_items", None) or {}).get(lid)
            entry = {"class": cls, "label_id": lid,
                     "name": item.get_name() if item else f"label_{lid}",
                     "color": item.get_color() if item else None}
            if cls in ious:
                entry["validation_iou"] = round(float(ious[cls]), 4)
            out.append(entry)
        return out

    def _label_name_or_number(self, lid):
        item = (getattr(self, "label_items", None) or {}).get(lid)
        return item.get_name() if item else f"label {lid} (not in project)"

    def ml_model_card(self):
        return getattr(self, "_model_card", None)

    def ml_set_model_card(self, card):
        self._model_card = card

    def ml_apply_label_mapping(self, mapping):
        """Point the classes of the live model at project labels.

        mapping: {class: project label id}. Classes left out keep their id.
        From then on the predictions of a class land on that label.
        """
        mapping = {int(c): int(l) for c, l in mapping.items()}

        def remap(class_to_label_id):
            return {int(c): mapping.get(int(c), int(l))
                    for c, l in class_to_label_id.items()}

        probe = getattr(self, "probe", None)
        if probe is not None:
            probe.class_to_label_id = remap(probe.class_to_label_id)
        self.class_to_label_id = remap(self.class_to_label_id or {})
        self.label_id_to_class = {l: c for c, l
                                  in self.class_to_label_id.items()}

    # Everything that makes up "the live model". The model list (ModelList)
    # keeps one such state per model, and swaps them in to predict with
    # several models.
    _MODEL_STATE = (
        "model", "probe", "_probe_val_items", "trained",
        "label_id_to_class", "class_to_label_id", "image_size", "tiling",
        "confidence_threshold", "nms_threshold", "segmentation_threshold",
        "training_mode", "val_metrics", "seg_backbone", "_model_origin",
        "_model_saved", "_model_path", "_model_card", "_det_val_loader",
        "_seg_val_loader",
    )

    def ml_capture_model_state(self):
        """The live model, as a dict ml_restore_model_state takes back."""
        return {name: getattr(self, name, None) for name in self._MODEL_STATE}

    def ml_restore_model_state(self, state):
        for name, value in state.items():
            setattr(self, name, value)

    # a loaded model larger than this share of the GPU predicts in half
    # precision (bfloat16): a large encoder (1 billion parameters) and the
    # activations of a tile would not fit in full precision
    HALF_PRECISION_GPU_SHARE = 0.4

    def _net_input(self, x):
        """x in the precision of the network."""
        dtype = next(self.model.parameters()).dtype
        return x if x.dtype == dtype else x.to(dtype)

    def _reduced_precision(self, net):
        """Half precision for a network too large for the GPU: bfloat16
        (the range of float32) if the GPU has it, else float16."""
        if str(self.device) == "cpu" or not torch.cuda.is_available():
            return None
        size = sum(p.numel() * p.element_size() for p in net.parameters())
        total = torch.cuda.get_device_properties(self.device).total_memory
        if size <= self.HALF_PRECISION_GPU_SHARE * total:
            return None
        return (torch.bfloat16 if torch.cuda.is_bf16_supported()
                else torch.float16)

    def _model_to_device(self, net, reduce=False):
        """Move a network to the device; with reduce (a loaded model, which
        only predicts), in half precision if it is large for the GPU.
        Raises MemoryError if the GPU has not room for it (the network is
        then left in RAM)."""
        dtype = self._reduced_precision(net) if reduce else None
        if dtype is not None and next(net.parameters()).dtype != dtype:
            log.info(f"Model large for the GPU: predicting in {dtype}")
            net.to(dtype)
        try:
            net.to(self.device)
        except torch.cuda.OutOfMemoryError:
            net.to("cpu")
            self._empty_gpu_cache()
            raise MemoryError("not enough GPU memory for this model")

    @staticmethod
    def _empty_gpu_cache():
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def ml_park_model(self):
        """Move the live network to RAM: another model is about to predict
        and the GPU keeps room for one only."""
        if self.model is not None and str(self.device) != "cpu":
            self.model.to("cpu")
            self._empty_gpu_cache()

    def ml_unpark_model(self):
        """Back on the device. Raises MemoryError (see _model_to_device)."""
        if self.model is not None:
            self._model_to_device(
                self.model, reduce=self._model_origin == "loaded")

    def ml_mark_model_saved(self, path):
        """The in-memory model now has a file behind it."""
        self._model_saved = True
        self._model_path  = path

    def ml_clear_trained_state(self):
        """Drop the current model and free the GPU memory it held.

        Called before a new training so that a failed or aborted run cannot
        leave the previous model active and quietly answering predictions.
        """
        self.trained           = False
        self.model             = None
        self.probe             = None
        self._probe_val_items  = None
        self._model_origin     = None
        self._model_saved      = False
        self._model_path       = None
        self._model_card       = None
        self.label_id_to_class = {}
        self.class_to_label_id = {}
        self.val_metrics       = {}
        self.tiling            = None
        try:
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass