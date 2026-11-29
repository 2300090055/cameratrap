"""Scene-quality envelope checks (NT-2: night / blur / occlusion). Machine-checkable, per image and per crop."""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage

from .config import PipelineConfig


def scene_quality(image: Image.Image, cfg: PipelineConfig) -> dict:
    a = np.asarray(image.convert("RGB"), dtype=np.float32)
    gray = a.mean(axis=2)
    brightness = float(gray.mean())
    chroma = float(np.abs(a - gray[..., None]).mean())
    lap_var = float(ndimage.laplace(ndimage.gaussian_filter(gray, 0.8)).var())
    flags = []
    if brightness < cfg.night_brightness or chroma < 2.0:
        flags.append("night")
    if lap_var < cfg.blur_laplacian_var:
        flags.append("blur")
    return {"brightness": round(brightness, 2), "chroma": round(chroma, 2), "sharpness": round(lap_var, 2),
            "flags": flags, "in_envelope": not flags}


def crop_occlusion(crop: Image.Image) -> float:
    """Fraction of the crop covered by a large uniform, low-texture region (foliage/obstruction proxy)."""
    a = np.asarray(crop.convert("RGB"), dtype=np.float32)
    if a.size == 0:
        return 0.0
    g = a.mean(axis=2)
    local_std = np.sqrt(np.maximum(ndimage.uniform_filter(g ** 2, 5) - ndimage.uniform_filter(g, 5) ** 2, 0))
    green = (a[..., 1] > a[..., 0] + 15) & (a[..., 1] > a[..., 2] + 15)
    flat = (local_std < 6.0) & green
    return float(flat.mean())
