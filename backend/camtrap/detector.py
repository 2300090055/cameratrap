"""O1 empty-frame filter.

Two interchangeable backends behind one interface (`detect(image, background=None) -> list[Detection]`):

* MegaDetectorBackend  — wraps Microsoft's MegaDetector v5 (PyTorch/YOLOv5) through the `megadetector`
                         package when it is installed and weights are available.
* LightweightDetector  — CPU-only fallback: per-camera background subtraction (camera traps are
                         static, so the median of a camera's frames is a label-free background model)
                         with a colour-saliency path for single uploaded images.

Output follows the MegaDetector batch-output convention: category "1"=animal, normalised [x,y,w,h].
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage

from .config import PipelineConfig

log = logging.getLogger("camtrap.detector")


@dataclass
class Detection:
    category: str          # "1" animal, "2" person, "3" vehicle (MegaDetector convention)
    conf: float
    bbox: list[float]      # normalised [x_min, y_min, w, h]

    def to_dict(self) -> dict:
        return {"category": self.category, "conf": round(float(self.conf), 4), "bbox": [round(float(v), 5) for v in self.bbox]}


class LightweightDetector:
    name = "lightweight-bgsub-v1"

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg

    @staticmethod
    def illumination_mode(a: np.ndarray) -> str:
        """IR/night frames are (near-)greyscale; build a separate background for them."""
        chroma = float(np.abs(a - a.mean(axis=2, keepdims=True)).mean())
        return "ir" if chroma < 2.0 else "rgb"

    @classmethod
    def build_background(cls, images: list[Image.Image]) -> dict | None:
        """Per-illumination-mode median background of a static camera (needs >= 5 frames per mode)."""
        groups: dict[str, list[np.ndarray]] = {}
        for im in images[:120]:
            a = np.asarray(im.convert("RGB"), dtype=np.float32)
            groups.setdefault(cls.illumination_mode(a), []).append(a)
        bg = {k: ndimage.gaussian_filter(np.median(np.stack(v), axis=0), sigma=(2, 2, 0))
              for k, v in groups.items() if len(v) >= 5}
        return bg or None

    def _mask_from_background(self, a: np.ndarray, bg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Smooth both (suppresses sensor noise and makes blurred frames comparable) and
        # normalise global brightness (camera auto-exposure) before differencing.
        # Match defocus: if the frame is much softer than the background, soften the background too.
        lap = lambda x: float(ndimage.laplace(x.mean(axis=2)).var())
        a = ndimage.gaussian_filter(a, sigma=(2, 2, 0))
        ratio = lap(a) / (lap(bg) + 1e-6)
        if ratio < 0.6:
            bg = ndimage.gaussian_filter(bg, sigma=(2.5, 2.5, 0))
        scale = (bg.mean() + 1e-3) / (a.mean() + 1e-3)
        diff = np.abs(a * scale - bg).max(axis=2)
        # Adaptive threshold: night frames are low contrast, so scale threshold with frame contrast.
        noise = float(np.median(diff))
        thr = max(6.0, min(self.cfg.diff_threshold, 0.45 * float(np.std(bg))) + 3 * noise)
        return diff > thr, diff

    def _mask_from_saliency(self, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w, _ = a.shape
        border = np.concatenate([a[:4].reshape(-1, 3), a[-4:].reshape(-1, 3), a[:, :4].reshape(-1, 3), a[:, -4:].reshape(-1, 3)])
        smooth = ndimage.uniform_filter(a, size=(31, 31, 1))
        local = np.abs(a - smooth).max(axis=2)
        colour = np.abs(a - np.median(border, axis=0)).max(axis=2)
        sal = 0.6 * local + 0.4 * np.minimum(colour, local * 3)
        thr = max(25.0, float(np.percentile(sal, 97)))
        return sal > thr, sal

    def detect(self, image: Image.Image, background: np.ndarray | None = None) -> list[Detection]:
        a = np.asarray(image.convert("RGB"), dtype=np.float32)
        h, w, _ = a.shape
        bg = background.get(self.illumination_mode(a)) if isinstance(background, dict) else background
        if bg is not None and bg.shape == a.shape:
            mask, score = self._mask_from_background(a, bg)
        else:
            mask, score = self._mask_from_saliency(a)
        mask = ndimage.binary_opening(mask, iterations=1)
        mask = ndimage.binary_closing(mask, iterations=3)
        mask = ndimage.binary_fill_holes(mask)
        labels, n = ndimage.label(mask)
        dets: list[Detection] = []
        if n == 0:
            return dets
        objs = ndimage.find_objects(labels)
        min_area = self.cfg.min_box_area_frac * w * h
        for idx, sl in enumerate(objs, start=1):
            ys, xs = sl
            comp = labels[sl] == idx
            area = comp.sum()
            bw, bh = xs.stop - xs.start, ys.stop - ys.start
            if area < min_area or bw < 6 or bh < 6:
                continue
            fill = area / float(bw * bh)
            strength = float(score[sl][comp].mean())
            conf = float(np.clip(0.25 + 0.5 * min(1.0, area / (0.02 * w * h)) * fill + strength / 255.0, 0, 0.99))
            dets.append(Detection("1", conf, [xs.start / w, ys.start / h, bw / w, bh / h]))
        dets.sort(key=lambda d: -d.conf)
        return self._merge(dets)[:5]

    @staticmethod
    def _merge(dets: list[Detection]) -> list[Detection]:
        """Merge heavily-overlapping fragments (an animal split by occlusion)."""
        from .geometry import iou_xywh
        out: list[Detection] = []
        for d in dets:
            for o in out:
                ox, oy, ow, oh = o.bbox
                dx, dy, dw, dh = d.bbox
                close = (abs((ox + ow / 2) - (dx + dw / 2)) < (ow + dw) / 2 + 0.03 and abs((oy + oh / 2) - (dy + dh / 2)) < (oh + dh) / 2 + 0.03)
                if iou_xywh(o.bbox, d.bbox) > 0.3 or (close and d.conf < o.conf):
                    x0, y0 = min(ox, dx), min(oy, dy)
                    x1, y1 = max(ox + ow, dx + dw), max(oy + oh, dy + dh)
                    o.bbox = [x0, y0, x1 - x0, y1 - y0]
                    break
            else:
                out.append(d)
        return out


class MegaDetectorBackend:
    """Thin adapter over the official `megadetector` package (pip install megadetector)."""
    name = "megadetector-v5a"

    def __init__(self, cfg: PipelineConfig, model_name: str = "MDV5A"):
        from megadetector.detection.run_detector import load_detector  # type: ignore
        self.cfg = cfg
        t = time.perf_counter()
        self.model = load_detector(model_name)
        log.info("MegaDetector loaded in %.1fs", time.perf_counter() - t)

    def detect(self, image: Image.Image, background=None) -> list[Detection]:
        r = self.model.generate_detections_one_image(image, "img", detection_threshold=0.05)
        return [Detection(str(d["category"]), float(d["conf"]), list(d["bbox"])) for d in r.get("detections", [])]


def make_detector(cfg: PipelineConfig):
    if cfg.detector_backend in ("auto", "megadetector"):
        try:
            return MegaDetectorBackend(cfg)
        except Exception as e:  # ImportError, missing weights, no network
            if cfg.detector_backend == "megadetector":
                raise RuntimeError(f"MegaDetector requested but unavailable: {e}") from e
            log.info("MegaDetector unavailable (%s); using lightweight fallback", type(e).__name__)
    return LightweightDetector(cfg)


def is_animal_frame(dets: list[Detection], cfg: PipelineConfig) -> bool:
    return any(d.category == "1" and d.conf >= cfg.det_conf_threshold for d in dets)
