"""DINOv2 as a backbone of the segmentation network (by tiles or not).

DINOv2 is a Vision Transformer trained without labels: it turns an image
into a grid of features, one per 14 x 14 px patch, that already tell apart
the kinds of texture and structure. It has no head of its own: the
decoder of the network (FPN or linear) is trained on top of it.

The encoder is frozen by default, so only the decoder learns, and the last
blocks can be fine-tuned (`set_trainable_blocks`).

What the decoders get:
- `last_layers(x)`: the last 4 layers (as in the linear evaluation of the
  DINOv2 paper), all at 1/14 of the input.
- `pyramid(x)`: 4 levels at 1/3.5, 1/7, 1/14 and 1/28 for the FPN decoder,
  made from layers at 1/4, 1/2, 3/4 and the end of the depth (shallower
  layers keep more of the fine detail), upsampled by transposed
  convolutions or pooled (as in ViTDet and DPT). These adapters are
  trained with the decoder.
"""

import math
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

PATCH = 14

# name in the settings -> (Hugging Face repository, architecture)
DINOV2_BACKBONES = {
    "DINOv2-S/14": ("facebook/dinov2-small",
                    dict(hidden_size=384, num_attention_heads=6)),
    "DINOv2-B/14": ("facebook/dinov2-base",
                    dict(hidden_size=768, num_attention_heads=12)),
}
DINOV2_NAMES = list(DINOV2_BACKBONES)
DEFAULT_DINOV2 = "DINOv2-S/14"

IMAGENET_NORM = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

# Vision Transformers trained like DINOv2 on histology images. A model file
# trained with one of them (outside the app) can be loaded and predict: the
# architecture is built here, without download, and the weights come from
# the file. They are not offered for a new training (their pretrained
# weights need an access granted on Hugging Face). Each has registers and
# its own input normalization.
HISTOLOGY_BACKBONES = {
    # ViT-B/14 + 4 registers + SwiGLU (Hugging Face Dinov2WithRegisters)
    "Hibou-B": dict(
        kind="registers",
        arch=dict(hidden_size=768, num_attention_heads=12,
                  num_hidden_layers=12, num_register_tokens=4,
                  use_swiglu_ffn=True),
        norm=((0.7068, 0.5755, 0.722), (0.195, 0.2316, 0.1816))),
    # ViT-g/14 + 4 registers, 1.1 billion parameters (timm)
    "H-optimus-0": dict(
        kind="timm", arch="vit_giant_patch14_reg4_dinov2",
        norm=((0.707223, 0.578729, 0.703617),
              (0.211883, 0.230117, 0.177517))),
}
LOAD_ONLY_NAMES = list(HISTOLOGY_BACKBONES)

# learning rate of the fine-tuned blocks, relative to the decoder's: the
# full rate would wash out what the encoder learnt
FINETUNE_LR_FACTOR = 0.1


def is_dinov2(backbone_name):
    """DINOv2 or one of its kind (HISTOLOGY_BACKBONES)."""
    return (backbone_name in DINOV2_BACKBONES
            or backbone_name in HISTOLOGY_BACKBONES)


def _dinov2_model(backbone_name, pretrained):
    from transformers import Dinov2Config, Dinov2Model
    repo, arch = DINOV2_BACKBONES[backbone_name]
    if pretrained:
        return Dinov2Model.from_pretrained(repo)
    # the architecture alone (a model file brings the weights): no download
    return Dinov2Model(Dinov2Config(
        num_hidden_layers=12, patch_size=PATCH, image_size=518,
        mlp_ratio=4, layerscale_value=1.0, use_swiglu_ffn=False, **arch))


class _TimmViT(nn.Module):
    """A timm ViT with the attributes of a Dinov2Model the extractor reads
    (config, encoder.layer, layernorm) and its hidden states."""

    def __init__(self, vit):
        super().__init__()
        self.vit = vit
        self.layernorm = vit.norm
        self.config = SimpleNamespace(
            hidden_size=vit.embed_dim, num_hidden_layers=len(vit.blocks),
            patch_size=vit.patch_embed.patch_size[0],
            num_register_tokens=vit.num_prefix_tokens - 1)
        self.encoder = SimpleNamespace(layer=vit.blocks)

    def hidden_states(self, x):
        """[patch embeddings, block 1, …, block n], as Hugging Face."""
        v = self.vit
        x = v.norm_pre(v.patch_drop(v._pos_embed(v.patch_embed(x))))
        out = [x]
        for block in v.blocks:
            x = block(x)
            out.append(x)
        return out


def _histology_model(backbone_name, pretrained):
    """The encoder of a HISTOLOGY_BACKBONES entry, random weights."""
    if pretrained:
        raise ValueError(
            f"{backbone_name} is only loaded from a model file: its "
            "pretrained weights are not downloaded by PyImageLabeling")
    spec = HISTOLOGY_BACKBONES[backbone_name]
    if spec["kind"] == "timm":
        try:
            import timm
        except ImportError:
            raise ImportError(
                f"{backbone_name} needs the timm package "
                "(pip install timm)") from None
        return _TimmViT(timm.create_model(
            spec["arch"], pretrained=False, num_classes=0,
            global_pool="token", img_size=224, init_values=1e-5,
            dynamic_img_size=True))
    from transformers import (Dinov2WithRegistersConfig,
                              Dinov2WithRegistersModel)
    return Dinov2WithRegistersModel(Dinov2WithRegistersConfig(
        patch_size=PATCH, image_size=224, mlp_ratio=4,
        layerscale_value=1.0, layer_norm_eps=1e-6, qkv_bias=True,
        **spec["arch"]))


class DinoV2Extractor(nn.Module):
    """Backbone interface of MLPredictor (`forward`, `pyramid`,
    `last_layers`) around a Hugging Face Dinov2Model (or an encoder of
    HISTOLOGY_BACKBONES)."""

    def __init__(self, backbone_name, pretrained):
        super().__init__()
        spec = HISTOLOGY_BACKBONES.get(backbone_name)
        if spec is None:
            self.dino = _dinov2_model(backbone_name, pretrained)
            norm = IMAGENET_NORM
        else:
            self.dino = _histology_model(backbone_name, pretrained)
            norm = spec["norm"]
        config = self.dino.config
        self.patch = int(getattr(config, "patch_size", PATCH))
        # tokens before the patches: CLS and the registers
        self.prefix = 1 + int(getattr(config, "num_register_tokens", 0) or 0)
        # the network gets ImageNet-normalized tiles: (x - m) / s for the
        # normalization of the encoder is a * x + b
        self.renorm = norm != IMAGENET_NORM
        if self.renorm:
            m_in, s_in, m, s = (torch.tensor(v).view(1, 3, 1, 1)
                                for v in (*IMAGENET_NORM, *norm))
            self.register_buffer("renorm_a", s_in / s, persistent=False)
            self.register_buffer("renorm_b", (m_in - m) / s,
                                 persistent=False)
        d = self.dino.config.hidden_size
        n = self.dino.config.num_hidden_layers
        self.hidden_dim = d
        self.pyramid_layers = [n // 4, n // 2, 3 * n // 4, n]
        self.linear_layers = [n - 3, n - 2, n - 1, n]
        self.up4 = nn.Sequential(
            nn.ConvTranspose2d(d, d // 2, 2, stride=2),
            nn.BatchNorm2d(d // 2), nn.GELU(),
            nn.ConvTranspose2d(d // 2, d // 4, 2, stride=2))
        self.up8 = nn.ConvTranspose2d(d, d // 2, 2, stride=2)
        self.down32 = nn.MaxPool2d(2)
        self.trainable_blocks = 0
        self.set_trainable_blocks(0)

    # -- training -------------------------------------------------------

    def set_trainable_blocks(self, n):
        """Freeze the encoder but its last `n` transformer blocks (and the
        final norm when n > 0). Returns the number of trainable blocks."""
        blocks = self.dino.encoder.layer
        n = max(0, min(int(n or 0), len(blocks)))
        for p in self.dino.parameters():
            p.requires_grad_(False)
        for block in list(blocks)[len(blocks) - n:]:
            for p in block.parameters():
                p.requires_grad_(True)
        if n:
            for p in self.dino.layernorm.parameters():
                p.requires_grad_(True)
        self.trainable_blocks = n
        return n

    def encoder_parameters(self):
        """Trainable parameters of the encoder (its own learning rate)."""
        return [p for p in self.dino.parameters() if p.requires_grad]

    # -- features -------------------------------------------------------

    def _maps(self, x, layers):
        """Patch features of the given layers, [B, D, H/14, W/14] each
        (the input is resized to a multiple of the patch first)."""
        b, _, h, w = x.shape
        p = self.patch
        gh, gw = max(1, math.ceil(h / p)), max(1, math.ceil(w / p))
        if (gh * p, gw * p) != (h, w):
            x = F.interpolate(x, size=(gh * p, gw * p),
                              mode="bilinear", align_corners=False)
        if self.renorm:
            x = x * self.renorm_a + self.renorm_b
        frozen = self.trainable_blocks == 0 or not torch.is_grad_enabled()
        with torch.set_grad_enabled(not frozen):
            if isinstance(self.dino, _TimmViT):
                hidden = self.dino.hidden_states(x)
            else:
                hidden = self.dino(pixel_values=x,
                                   output_hidden_states=True).hidden_states
            maps = []
            for i in layers:
                # hidden[0] = the patch embeddings, hidden[i] = block i;
                # no CLS nor registers
                tokens = self.dino.layernorm(hidden[i])[:, self.prefix:]
                maps.append(tokens.transpose(1, 2)
                            .reshape(b, self.hidden_dim, gh, gw))
        return maps

    def forward(self, x):
        return self._maps(x, [self.dino.config.num_hidden_layers])[0]

    def last_layers(self, x):
        return self._maps(x, self.linear_layers)

    def pyramid(self, x):
        l1, l2, l3, l4 = self._maps(x, self.pyramid_layers)
        return [self.up4(l1), self.up8(l2), l3, self.down32(l4)]
