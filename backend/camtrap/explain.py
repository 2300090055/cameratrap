"""Occlusion-sensitivity explanation for a species prediction (NT-4).

Explanations are *indicative, not causal*. Every explanation carries an `on_object_fraction`; when
most attribution mass falls outside the detected animal, it is labelled `unreliable` and never shown
as evidence for the label.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from .features import embed
from .geometry import crop_box, xywh_norm_to_xyxy_px

GRID = 8


def occlusion_map(img: Image.Image, bbox: list[float], classifier, target: str | None = None) -> dict:
    img = img.convert("RGB")
    W, H = img.size
    box = crop_box(bbox, W, H, pad=0.35)
    crop = img.crop(box)
    cw, ch = crop.size
    base = classifier.predict_proba(embed(crop, bbox, (W, H)))[0]
    ci = classifier.classes.index(target) if target in classifier.classes else int(np.argmax(base))
    fill = tuple(int(v) for v in np.asarray(crop).reshape(-1, 3).mean(0))
    heat = np.zeros((GRID, GRID))
    batch = []
    for i in range(GRID):
        for j in range(GRID):
            c2 = crop.copy()
            x0, y0 = int(j * cw / GRID), int(i * ch / GRID)
            x1, y1 = int((j + 1) * cw / GRID), int((i + 1) * ch / GRID)
            c2.paste(fill, (x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)))
            batch.append(embed(c2, bbox, (W, H)))
    p = classifier.predict_proba(np.stack(batch))[:, ci]
    heat = np.maximum(base[ci] - p, 0).reshape(GRID, GRID)
    # fraction of attribution inside the (unpadded) detected box
    bx0, by0, bx1, by1 = xywh_norm_to_xyxy_px(bbox, W, H)
    inside = np.zeros((GRID, GRID), bool)
    for i in range(GRID):
        for j in range(GRID):
            cx = box[0] + (j + 0.5) * cw / GRID
            cy = box[1] + (i + 0.5) * ch / GRID
            inside[i, j] = bx0 <= cx <= bx1 and by0 <= cy <= by1
    total = float(heat.sum())
    frac = float(heat[inside].sum() / total) if total > 1e-9 else 0.0
    reliable = total > 1e-3 and frac >= 0.5
    norm = (heat / heat.max()).round(3).tolist() if heat.max() > 0 else heat.tolist()
    return {"target": classifier.classes[ci], "base_prob": round(float(base[ci]), 4), "grid": GRID,
            "crop_box_px": box, "heat": norm, "attribution_mass": round(total, 4),
            "on_object_fraction": round(frac, 3),
            "status": "indicative" if reliable else "unreliable",
            "disclaimer": "Occlusion sensitivity is a correlational, model-internal signal - not causal evidence for the species label."}
