"""Hand-engineered crop embedding used by the CPU reference classifiers.

The embedding plays the role of a frozen backbone (as an ImageNet EfficientNet would on GPU): colour,
oriented-gradient, texture-frequency and geometry descriptors of the detected animal crop.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage

SIZE = 64
FEATURE_VERSION = "crop-embed-v1"


def _hog(g: np.ndarray, cells: int = 4, bins: int = 9) -> np.ndarray:
    gx, gy = ndimage.sobel(g, axis=1), ndimage.sobel(g, axis=0)
    mag = np.hypot(gx, gy)
    ang = (np.rad2deg(np.arctan2(gy, gx)) % 180) / (180 / bins)
    idx = np.minimum(ang.astype(int), bins - 1)
    step = SIZE // cells
    out = []
    for i in range(cells):
        for j in range(cells):
            sl = (slice(i * step, (i + 1) * step), slice(j * step, (j + 1) * step))
            h = np.bincount(idx[sl].ravel(), weights=mag[sl].ravel(), minlength=bins)
            out.append(h / (np.linalg.norm(h) + 1e-6))
    return np.concatenate(out)


def _fft_bands(g: np.ndarray, n: int = 8) -> np.ndarray:
    f = np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean())))
    yy, xx = np.indices(f.shape)
    r = np.hypot(yy - SIZE / 2, xx - SIZE / 2)
    edges = np.linspace(1, SIZE / 2, n + 1)
    e = np.array([f[(r >= edges[k]) & (r < edges[k + 1])].mean() for k in range(n)])
    return np.log1p(e) / 10.0


def embed(crop: Image.Image, box_xywh: list[float], frame_size: tuple[int, int]) -> np.ndarray:
    im = crop.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32) / 255.0
    g = a.mean(axis=2)
    # colour: chromaticity histogram (useless under IR, which the quality gate flags)
    s = a.sum(axis=2, keepdims=True) + 1e-6
    chrom = (a / s)[..., :2].reshape(-1, 2)
    ch, _, _ = np.histogram2d(chrom[:, 0], chrom[:, 1], bins=6, range=[[0.15, 0.55], [0.15, 0.55]])
    ch = ch.ravel() / chrom.shape[0]
    centre = a[16:48, 16:48].reshape(-1, 3)
    colour = np.concatenate([centre.mean(0), centre.std(0), a.reshape(-1, 3).mean(0)])
    ih = np.histogram(g, bins=8, range=(0, 1))[0] / g.size
    # texture
    hog = _hog(g)
    fft = _fft_bands(g)
    lap = np.abs(ndimage.laplace(g))
    tex = np.array([lap.mean() * 5, lap.std() * 5, g.std() * 3, float((lap > 0.15).mean())])
    # geometry: aspect ratio and apparent size are strongly species-informative
    W, H = frame_size
    _, _, bw, bh = box_xywh
    aspect = (bw * W) / max(1e-6, bh * H)
    geom = np.array([np.log(aspect), np.sqrt(bw * bh) * 3, bh * 2, bw * 2])
    return np.concatenate([ch, colour, ih, hog, fft, tex, geom]).astype(np.float32)


FEATURE_DIM = 36 + 9 + 8 + 16 * 9 + 8 + 4 + 4
