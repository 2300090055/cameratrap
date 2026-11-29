"""Deterministic synthetic camera-trap fixture generator.

Why synthetic: CP1 must run in a clean environment without multi-GB LILA BC downloads. The generator
reproduces the properties the charter cares about — static cameras per site, ~55% empty frames,
a long-tailed species distribution, and night / blur / occlusion conditions — with *known* ground
truth, which acts as the independent oracle (FR-2). Real LILA BC data can be ingested through
`camtrap.ingest` using the same manifest schema.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .config import CONDITIONS, SPECIES

W, H = 320, 240

SITES = {
    # site_id: (sky rgb, ground rgb, vegetation rgb, split)
    "S01": ((150, 185, 215), (150, 135, 90), (70, 100, 50), "train"),
    "S02": ((170, 190, 205), (170, 150, 105), (85, 110, 55), "train"),
    "S03": ((140, 170, 200), (125, 120, 80), (60, 95, 45), "train"),
    "S04": ((160, 180, 190), (160, 140, 110), (90, 105, 60), "train"),
    "S05": ((155, 175, 210), (140, 128, 95), (75, 105, 55), "val"),
    "S06": ((145, 165, 195), (135, 125, 85), (65, 90, 50), "test"),     # AC-3 reserved, unseen site
    "S07": ((165, 185, 200), (155, 138, 100), (80, 100, 58), "test"),   # AC-3 reserved, unseen site
}


def _site_background(site: str) -> Image.Image:
    sky, ground, veg, _ = SITES[site]
    rng = random.Random(f"bg-{site}")
    img = Image.new("RGB", (W, H), sky)
    d = ImageDraw.Draw(img)
    horizon = rng.randint(70, 100)
    d.rectangle([0, horizon, W, H], fill=ground)
    for _ in range(rng.randint(4, 7)):  # trees / bushes
        x = rng.randint(0, W)
        r = rng.randint(18, 40)
        y = horizon - rng.randint(0, 15)
        d.ellipse([x - r, y - r, x + r, y + r // 2], fill=veg)
        d.rectangle([x - 3, y, x + 3, y + 25], fill=(90, 70, 45))
    for _ in range(60):  # grass tufts
        x = rng.randint(0, W)
        y = rng.randint(horizon + 5, H)
        d.line([x, y, x + rng.randint(-3, 3), y - rng.randint(4, 10)], fill=veg, width=1)
    for _ in range(rng.randint(2, 4)):  # rocks
        x, y = rng.randint(0, W), rng.randint(horizon + 30, H)
        d.ellipse([x - 12, y - 7, x + 12, y + 7], fill=(115, 110, 105))
    return img


def _draw_animal(img: Image.Image, sp: dict, rng: random.Random) -> list[int]:
    """Draw one animal, return pixel bbox [x0,y0,x1,y1]."""
    base_h = int(38 * sp["size"] * rng.uniform(0.85, 1.15))
    bh = max(10, base_h)
    bw = int(bh * sp["aspect"])
    legs = int(bh * 0.6)
    if sp["name"] == "giraffe":
        legs = int(bh * 1.0)
    total_h = bh + legs + (int(bh * 0.9) if sp["name"] == "giraffe" else 0)
    x0 = rng.randint(5, max(6, W - bw - 30))
    y_feet = rng.randint(130, H - 8)
    y0 = y_feet - legs - bh
    facing = rng.choice([-1, 1])
    color = tuple(int(np.clip(c * rng.uniform(0.9, 1.1), 0, 255)) for c in sp["rgb"])
    dark = tuple(int(c * 0.35) for c in color)

    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    mask = Image.new("L", (W, H), 0)
    dl, dm = ImageDraw.Draw(layer), ImageDraw.Draw(mask)

    def shape(fn, box, **kw):
        getattr(dl, fn)(box, fill=color + (255,), **kw)
        getattr(dm, fn)(box, fill=255, **kw)

    shape("ellipse", [x0, y0, x0 + bw, y0 + bh])  # body
    for i in range(4):  # legs
        lx = x0 + int(bw * (0.12 + 0.22 * i))
        shape("rectangle", [lx, y0 + bh - 4, lx + max(3, bw // 14), y_feet])
    hs = int(bh * (0.55 if sp["name"] != "elephant" else 0.8))
    hx = x0 + bw - hs // 3 if facing > 0 else x0 - hs + hs // 3
    hy = y0 - hs // 3
    if sp["name"] == "giraffe":
        nx = x0 + bw - bw // 4 if facing > 0 else x0 + bw // 8
        shape("rectangle", [nx, y0 - int(bh * 0.9), nx + max(5, bw // 6), y0 + 5])
        hy = y0 - int(bh * 0.9) - hs // 2
        hx = nx - hs // 4
    shape("ellipse", [hx, hy, hx + hs, hy + hs])
    if sp["name"] == "elephant":  # trunk + ear
        tx = hx + hs - 6 if facing > 0 else hx
        shape("rectangle", [tx, hy + hs // 2, tx + 6, y_feet - 6])
    # pattern clipped to the body mask
    pat = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dp = ImageDraw.Draw(pat)
    p = sp["pattern"]
    if p == "stripes":
        for sx in range(x0 - bh, x0 + bw + bh, 7):
            dp.line([sx, y0 - hs, sx + 6, y_feet], fill=(25, 25, 25, 255), width=3)
    elif p == "spots":
        for _ in range(int(bw * bh / 40)):
            cx, cy = rng.randint(x0, x0 + bw), rng.randint(y0 - hs, y_feet)
            dp.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=dark + (255,))
    elif p == "patches":
        for _ in range(int(bw * bh / 120) + 2):
            cx, cy = rng.randint(x0, x0 + bw), rng.randint(y0 - hs, y_feet)
            r = rng.randint(3, 6)
            dp.polygon([(cx - r, cy), (cx, cy - r), (cx + r, cy), (cx, cy + r)], fill=dark + (255,))
    elif p == "scales":
        for sy in range(y0, y0 + bh, 5):
            for sx in range(x0, x0 + bw, 6):
                dp.arc([sx, sy, sx + 6, sy + 6], 0, 180, fill=dark + (255,), width=1)
    pat_alpha = Image.composite(pat, Image.new("RGBA", (W, H), (0, 0, 0, 0)), mask)
    layer = Image.alpha_composite(layer, pat_alpha)
    img.paste(layer, (0, 0), layer)
    bbox = mask.getbbox() or (x0, y0, x0 + bw, y_feet)
    return [int(v) for v in bbox]


def _apply_condition(img: Image.Image, cond: str, rng: random.Random, boxes: list[list[int]]) -> Image.Image:
    if cond == "night":
        g = np.asarray(img.convert("L"), dtype=np.float32)
        g = g * rng.uniform(0.18, 0.30) + rng.uniform(5, 15)
        g += np.random.default_rng(rng.randint(0, 10**6)).normal(0, 6, g.shape)
        g = np.clip(g, 0, 255).astype(np.uint8)
        return Image.fromarray(g).convert("RGB")
    if cond == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(2.5, 4.0)))
    if cond == "occlusion":
        d = ImageDraw.Draw(img)
        for b in boxes:
            bw, bh = b[2] - b[0], b[3] - b[1]
            frac = rng.uniform(0.35, 0.55)
            if rng.random() < 0.5:
                ox0 = b[0] if rng.random() < 0.5 else int(b[2] - bw * frac)
                d.rectangle([ox0, b[1] - 5, ox0 + int(bw * frac), b[3] + 5], fill=(55, 85, 40))
            else:
                d.rectangle([b[0] - 5, int(b[3] - bh * frac), b[2] + 5, b[3] + 5], fill=(55, 85, 40))
        return img
    return img


def _jitter(img: Image.Image, rng: random.Random) -> Image.Image:
    a = np.asarray(img, dtype=np.float32)
    a = a * rng.uniform(0.92, 1.08) + np.random.default_rng(rng.randint(0, 10**6)).normal(0, 3.0, a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def generate(out_dir: Path, n_per_site: int = 60, seed: int = 1337, empty_frac: float = 0.55) -> dict:
    """Generate the fixture corpus + COCO-camera-traps-style annotation file. Returns the annotation dict."""
    out_dir = Path(out_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    weights = [s["weight"] for s in SPECIES]
    images, annotations = [], []
    ann_id = 0
    for site, (_, _, _, split) in SITES.items():
        bg = _site_background(site)
        # guarantee every rare species appears at least twice on each test/val site (AC-3 coverage)
        forced = []
        if split in ("val", "test"):
            forced = [s for s in SPECIES if s["rare"] for _ in range(3)]
        else:
            forced = [s for s in SPECIES if s["rare"]]
        for i in range(n_per_site):
            img = bg.copy()
            night = rng.random() < 0.25
            hour = rng.choice([0, 1, 2, 3, 4, 5, 19, 20, 21, 22, 23]) if night else rng.randint(6, 18)
            is_empty = rng.random() < empty_frac and i >= len(forced)
            boxes, labels = [], []
            if not is_empty:
                sp = forced[i] if i < len(forced) else rng.choices(SPECIES, weights=weights)[0]
                n_animals = 2 if (rng.random() < 0.12 and not sp["rare"]) else 1
                for _ in range(n_animals):
                    boxes.append(_draw_animal(img, sp, rng))
                    labels.append(sp["name"])
            if night:
                cond = "night"
            else:
                cond = rng.choices(["day", "blur", "occlusion"], weights=[70, 15, 15])[0]
                if is_empty and cond == "occlusion":
                    cond = "day"
            img = _jitter(img, rng)
            img = _apply_condition(img, cond, rng, boxes)
            fname = f"{site}_{i:04d}.jpg"
            img.save(img_dir / fname, quality=92)
            image_id = f"{site}_{i:04d}"
            images.append({
                "id": image_id, "file_name": f"images/{fname}", "width": W, "height": H,
                "location": site, "split": split, "condition": cond,
                "datetime": f"2026-0{1 + (i % 6)}-{1 + (i % 27):02d} {hour:02d}:{rng.randint(0,59):02d}:00",
                "seq_id": f"{site}_seq{i // 3:03d}",
            })
            for b, lab in zip(boxes, labels):
                ann_id += 1
                annotations.append({
                    "id": ann_id, "image_id": image_id, "category": lab,
                    # MegaDetector convention: normalised [x_min, y_min, width, height]
                    "bbox": [b[0] / W, b[1] / H, (b[2] - b[0]) / W, (b[3] - b[1]) / H],
                })
    meta = {
        "info": {"name": "camtrap-synthetic-lila-style", "version": "1.0.0", "seed": seed,
                 "generator": "camtrap.synth", "licence": "CC0-1.0 (synthetic)",
                 "note": "Synthetic stand-in mirroring LILA BC COCO Camera Traps schema"},
        "categories": [{"name": s["name"], "rare": s["rare"]} for s in SPECIES],
        "sites": {k: v[3] for k, v in SITES.items()},
        "images": images, "annotations": annotations,
    }
    (out_dir / "annotations.json").write_text(json.dumps(meta, indent=1))
    return meta


def single_sample(species: str | None, condition: str = "day", site: str = "S06", seed: int = 0) -> tuple[Image.Image, list]:
    """Render one controlled sample (used by negative tests and the UI 'generate sample' button)."""
    rng = random.Random(seed)
    img = _site_background(site)
    boxes = []
    if species:
        sp = next(s for s in SPECIES if s["name"] == species)
        boxes.append(_draw_animal(img, sp, rng))
    img = _jitter(img, rng)
    img = _apply_condition(img, condition if condition in CONDITIONS else "day", rng, boxes)
    return img, boxes


def site_background(site: str) -> Image.Image:
    return _site_background(site)
