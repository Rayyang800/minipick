"""模型載入(只載一次，之後重複用)。SAM2.1 hiera-small + Depth Anything V2 Small。"""
from __future__ import annotations

import os

from .. import config

_cache = {}


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def sam2_model():
    if "sam2" not in _cache:
        if os.path.isfile(config.SAM2_CHECKPOINT):
            from sam2.build_sam import build_sam2
            _cache["sam2"] = build_sam2(config.SAM2_CONFIG, config.SAM2_CHECKPOINT, device=device())
        else:   # 沒有本地 checkpoint：從 HuggingFace 下載(第一次約 180MB)
            from sam2.build_sam import build_sam2_hf
            _cache["sam2"] = build_sam2_hf(config.SAM2_HF_ID, device=device())
    return _cache["sam2"]


def sam2_predictor():
    if "pred" not in _cache:
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        _cache["pred"] = SAM2ImagePredictor(sam2_model())
    return _cache["pred"]


def sam2_auto():
    if "auto" not in _cache:
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        _cache["auto"] = SAM2AutomaticMaskGenerator(
            sam2_model(), points_per_side=config.SAM2_POINTS_PER_SIDE,
            pred_iou_thresh=0.86, stability_score_thresh=0.92, min_mask_region_area=500)
    return _cache["auto"]


def depth_pipe():
    if "depth" not in _cache:
        from transformers import pipeline
        _cache["depth"] = pipeline(task="depth-estimation", model=config.DEPTH_MODEL,
                                   device=0 if device() == "cuda" else -1)
    return _cache["depth"]


def unload():
    _cache.clear()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
