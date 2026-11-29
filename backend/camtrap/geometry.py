"""Geometry contract (NFR-3 / NT-5): one place for every bbox transform, with machine-checkable invariants."""
from __future__ import annotations


class GeometryError(ValueError):
    pass


def validate_xywh(b, tol: float = 1e-6) -> None:
    if len(b) != 4:
        raise GeometryError(f"bbox must have 4 values, got {len(b)}")
    x, y, w, h = (float(v) for v in b)
    if any(v != v for v in (x, y, w, h)):
        raise GeometryError("bbox contains NaN")
    if w <= 0 or h <= 0:
        raise GeometryError(f"non-positive size w={w} h={h}")
    if x < -tol or y < -tol or x + w > 1 + tol or y + h > 1 + tol:
        raise GeometryError(f"bbox outside normalised frame: {b}")


def xywh_norm_to_xyxy_px(b, width: int, height: int) -> list[int]:
    validate_xywh(b)
    x, y, w, h = b
    return [round(x * width), round(y * height), round((x + w) * width), round((y + h) * height)]


def xyxy_px_to_xywh_norm(b, width: int, height: int) -> list[float]:
    x0, y0, x1, y1 = b
    if x1 <= x0 or y1 <= y0:
        raise GeometryError(f"degenerate xyxy box {b}")
    out = [x0 / width, y0 / height, (x1 - x0) / width, (y1 - y0) / height]
    validate_xywh(out)
    return out


def iou_xywh(a, b) -> float:
    ax0, ay0, ax1, ay1 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx0, by0, bx1, by1 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0.0, min(ax1, bx1) - max(ax0, bx0)), max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def round_trip_error(b, width: int, height: int) -> float:
    """Max abs error (in pixels) after norm->px->norm. Must be <= 1 px (consistency check)."""
    px = xywh_norm_to_xyxy_px(b, width, height)
    back = xyxy_px_to_xywh_norm(px, width, height)
    return max(abs(back[0] - b[0]) * width, abs(back[1] - b[1]) * height,
               abs(back[2] - b[2]) * width, abs(back[3] - b[3]) * height)


def crop_box(b, width: int, height: int, pad: float = 0.08) -> list[int]:
    """Padded pixel crop region, clamped to the frame."""
    x0, y0, x1, y1 = xywh_norm_to_xyxy_px(b, width, height)
    pw, ph = (x1 - x0) * pad, (y1 - y0) * pad
    return [max(0, int(x0 - pw)), max(0, int(y0 - ph)), min(width, int(x1 + pw)), min(height, int(y1 + ph))]
