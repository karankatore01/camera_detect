# ===================== TORCH 2.6+ COMPATIBILITY PATCH =====================
import torch

_original_torch_load = torch.load

def patched_torch_load(*args, **kwargs):
    if "weights_only" not in kwargs:
        kwargs["weights_only"] = False
    return _original_torch_load(*args, **kwargs)

torch.load = patched_torch_load
# ========================================================================

# ===================== FIX FASTREID PATH =====================
import sys
import os

FASTREID_ROOT = r"D:\Assignment\practice\fast-reid"
if FASTREID_ROOT not in sys.path:
    sys.path.insert(0, FASTREID_ROOT)
# =============================================================

import torch
import cv2
import numpy as np

from fastreid.config import get_cfg
from fastreid.modeling.meta_arch import build_model
from fastreid.utils.checkpoint import Checkpointer


class FastReIDExtractor:
    def __init__(self, cfg_path, weights, device="cuda"):
        self.device = device
        cfg = get_cfg()
        cfg.merge_from_file(cfg_path)
        cfg.MODEL.WEIGHTS = weights
        cfg.MODEL.DEVICE = device
        cfg.freeze()

        self.model = build_model(cfg).to(device).eval()
        Checkpointer(self.model).load(weights)

        self.h, self.w = cfg.INPUT.SIZE_TEST
        self.mean = torch.tensor([0.485,0.456,0.406], device=device).view(3,1,1)
        self.std  = torch.tensor([0.229,0.224,0.225], device=device).view(3,1,1)

    def extract(self, frame, boxes):
        if not boxes:
            return np.empty((0, 2048))

        imgs = []
        for x1,y1,x2,y2 in boxes:
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            crop = cv2.resize(crop, (self.w, self.h))
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            t = torch.tensor(crop).permute(2,0,1).float().to(self.device)
            t = (t/255.0 - self.mean)/self.std
            imgs.append(t)

        if not imgs:
            return np.empty((0,2048))

        batch = torch.stack(imgs)
        with torch.no_grad():
            feats = self.model({"images": batch})
            feats = torch.nn.functional.normalize(feats, dim=1)
        return feats.cpu().numpy()
