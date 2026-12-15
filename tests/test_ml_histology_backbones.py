"""Model files trained with a histology encoder (Hibou-B, H-optimus-0) are
loaded and predict: the architecture is built without download, the
weights come from the file. These encoders are not offered for a training.
"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from PyImageLabeling.model.ML import DinoBackbone
from PyImageLabeling.model.ML.MLPredictor import (
    BACKBONE_NAMES, LOADABLE_BACKBONES, _build_backbone, backbone_pyramid)


def test_load_only():
    for name in DinoBackbone.LOAD_ONLY_NAMES:
        assert name in LOADABLE_BACKBONES
        assert name not in BACKBONE_NAMES          # not in the settings
        assert DinoBackbone.is_dinov2(name)
    with pytest.raises(ValueError):
        DinoBackbone.DinoV2Extractor("Hibou-B", pretrained=True)


def test_hibou_b_features():
    ext, _ = _build_backbone("Hibou-B", False)
    assert ext.patch == 14 and ext.prefix == 5     # CLS + 4 registers
    assert ext.renorm
    ext.eval()
    with torch.no_grad():
        pyramid = backbone_pyramid(ext, torch.randn(1, 3, 224, 224))
    assert [f.shape[-1] for f in pyramid] == [64, 32, 16, 8]


def test_renormalization():
    """Tiles come ImageNet-normalized; the encoder sees its own
    normalization of the same pixels."""
    ext = DinoBackbone.DinoV2Extractor("Hibou-B", False)
    (m_in, s_in), (m, s) = (DinoBackbone.IMAGENET_NORM,
                            DinoBackbone.HISTOLOGY_BACKBONES["Hibou-B"]["norm"])
    pixels = torch.rand(1, 3, 2, 2)
    x = (pixels - torch.tensor(m_in).view(1, 3, 1, 1)) \
        / torch.tensor(s_in).view(1, 3, 1, 1)
    expected = (pixels - torch.tensor(m).view(1, 3, 1, 1)) \
        / torch.tensor(s).view(1, 3, 1, 1)
    assert torch.allclose(x * ext.renorm_a + ext.renorm_b, expected,
                          atol=1e-5)


def test_timm_encoder(monkeypatch):
    """The timm path (H-optimus-0), on a small ViT of the same family."""
    pytest.importorskip("timm")
    spec = dict(DinoBackbone.HISTOLOGY_BACKBONES["H-optimus-0"],
                arch="vit_small_patch14_reg4_dinov2")
    monkeypatch.setitem(DinoBackbone.HISTOLOGY_BACKBONES, "H-optimus-0", spec)
    ext, _ = _build_backbone("H-optimus-0", False)
    assert ext.patch == 14 and ext.prefix == 5
    ext.eval()
    with torch.no_grad():
        maps = ext.last_layers(torch.randn(1, 3, 140, 140))
    assert [tuple(m.shape) for m in maps] == [(1, 384, 10, 10)] * 4
    # the weights of a saved network go back in a new one
    again, _ = _build_backbone("H-optimus-0", False)
    again.load_state_dict(ext.state_dict(), strict=True)


def test_a_model_file_with_hibou_b_is_added_and_predicts(
        project, tmp_path, monkeypatch):
    from tests.test_model_card import _trained
    from tests.test_models_window import add
    controller, _, model, paths, = project[:4]
    _trained(model, {0: 0, 1: 255}, backbone="Hibou-B")
    path = model.save_model_file(str(tmp_path), "hibou")["path"]
    model.ml_clear_trained_state()
    lst = controller.ml_model_list
    lst.entries.clear()
    lst.current = None
    try:
        (entry,) = add(controller, monkeypatch, path)
        model.select_image(paths[0])
        controller.ml_predict_current()
        assert model.model.backbone_name == "Hibou-B"
        assert "hibou" in controller.view.statusBar().currentMessage()
    finally:
        lst.entries.clear()
        lst.current = None
        model.ml_clear_trained_state()


def test_a_model_too_large_for_the_gpu_predicts_in_half_precision(
        project, monkeypatch):
    """Over HALF_PRECISION_GPU_SHARE of the GPU, a loaded model predicts in
    bfloat16; the masks come out as before (float32 logits)."""
    from tests.test_model_card import _trained
    _, _, model, _ = project[:4]
    _trained(model, {0: 0, 1: 255})
    net = model.model
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(model, "device", torch.device("cuda"))
    small = SimpleNamespace(total_memory=1)            # any net is large
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: small)
    assert model._reduced_precision(net) == torch.bfloat16
    big = SimpleNamespace(total_memory=10**12)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: big)
    assert model._reduced_precision(net) is None
    monkeypatch.setattr(model, "device", torch.device("cpu"))
    assert model._reduced_precision(net) is None       # the CPU keeps fp32

    net.to(torch.bfloat16)
    model.tiling = {"tile_size": 64, "overlap": 16, "scale": 1.0}
    logits = model._seg_logits(np.zeros((1, 64, 64, 3), np.uint8))
    assert logits.dtype == torch.float32
    model.ml_clear_trained_state()
