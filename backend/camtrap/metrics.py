"""Metric definitions (independent of the model code). All proportions carry 95% Wilson intervals."""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import average_precision_score

from .config import CRITICAL_CONDITIONS, RARE_SPECIES
from .geometry import iou_xywh


def wilson(k: int, n: int, z: float = 1.96) -> dict:
    if n == 0:
        return {"value": None, "lo": None, "hi": None, "k": 0, "n": 0}
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return {"value": round(100 * p, 2), "lo": round(100 * max(0, c - h), 2), "hi": round(100 * min(1, c + h), 2), "k": k, "n": n}


def percentiles(xs: list[float]) -> dict:
    if not xs:
        return {"p50": None, "p95": None, "p99": None, "mean": None, "n": 0}
    a = np.asarray(xs)
    return {"p50": round(float(np.percentile(a, 50)), 3), "p95": round(float(np.percentile(a, 95)), 3),
            "p99": round(float(np.percentile(a, 99)), 3), "mean": round(float(a.mean()), 3), "n": len(xs)}


def detector_ap50(results: list[dict], gt_boxes: dict[str, list]) -> float:
    """Box-level AP@IoU0.5 for the 'animal' class (VOC-style all-point interpolation)."""
    preds = []
    for r in results:
        for d in r["detections"]:
            preds.append((d["conf"], r["image_id"], d["bbox"]))
    preds.sort(key=lambda t: -t[0])
    n_gt = sum(len(v) for v in gt_boxes.values())
    if n_gt == 0:
        return 0.0
    used = {k: [False] * len(v) for k, v in gt_boxes.items()}
    tp, fp = [], []
    for _, iid, box in preds:
        best, bi = 0.0, -1
        for j, g in enumerate(gt_boxes.get(iid, [])):
            o = iou_xywh(box, g)
            if o > best:
                best, bi = o, j
        if best >= 0.5 and not used[iid][bi]:
            used[iid][bi] = True
            tp.append(1); fp.append(0)
        else:
            tp.append(0); fp.append(1)
    tp, fp = np.cumsum(tp), np.cumsum(fp)
    rec = tp / n_gt
    prec = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate(results: list[dict], meta: dict, classes: list[str], seed: int = 0) -> dict:
    """Compute every CP1 KPI for one evaluated partition."""
    by_id = {im["id"]: im for im in meta["images"]}
    gt_species: dict[str, str] = {}
    gt_boxes: dict[str, list] = {}
    for a in meta["annotations"]:
        gt_species.setdefault(a["image_id"], a["category"])
        gt_boxes.setdefault(a["image_id"], []).append(a["bbox"])
    ev = [r for r in results if r["image_id"] in by_id]

    # --- KPI-2 empty-frame filter accuracy (image level) ---
    correct = sum(1 for r in ev if r["is_animal"] == (r["image_id"] in gt_species))
    tp = sum(1 for r in ev if r["is_animal"] and r["image_id"] in gt_species)
    fp = sum(1 for r in ev if r["is_animal"] and r["image_id"] not in gt_species)
    fn = sum(1 for r in ev if not r["is_animal"] and r["image_id"] in gt_species)
    tn = len(ev) - tp - fp - fn
    empty = {"accuracy": wilson(correct, len(ev)), "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
             "animal_recall": wilson(tp, tp + fn), "empty_precision": wilson(tn, tn + fn),
             "detector_ap50": round(detector_ap50(ev, {k: v for k, v in gt_boxes.items() if k in {r['image_id'] for r in ev}}), 4)}

    # --- O2 species metrics on animal frames (missed detection == wrong) ---
    animal = [r for r in ev if r["image_id"] in gt_species]
    y_true = [gt_species[r["image_id"]] for r in animal]
    y_pred = [r["top_species"] or "__missed__" for r in animal]
    P = np.zeros((len(animal), len(classes)))
    for i, r in enumerate(animal):
        top = max(r["detections"], key=lambda d: d["conf"], default=None)
        if top and top.get("probs"):
            P[i] = [top["probs"].get(c, 0.0) for c in classes]
    per_class = {}
    aps = []
    for j, c in enumerate(classes):
        n = sum(1 for t in y_true if t == c)
        k = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        npred = sum(1 for p in y_pred if p == c)
        yb = np.array([t == c for t in y_true])
        ap = float(average_precision_score(yb, P[:, j])) if yb.any() else None
        if ap is not None:
            aps.append(ap)
        per_class[c] = {"support": n, "recall": wilson(k, n), "precision": wilson(k, npred),
                        "ap": round(ap, 4) if ap is not None else None, "rare": c in RARE_SPECIES}
    mAP = float(np.mean(aps)) if aps else 0.0
    # bootstrap CI for mAP
    rng = np.random.default_rng(seed)
    boots = []
    yt = np.array(y_true)
    for _ in range(200):
        idx = rng.integers(0, len(animal), len(animal))
        a_ = [average_precision_score(yt[idx] == c, P[idx, j]) for j, c in enumerate(classes) if (yt[idx] == c).any()]
        boots.append(np.mean(a_))
    rare_n = sum(1 for t in y_true if t in RARE_SPECIES)
    rare_k = sum(1 for t, p in zip(y_true, y_pred) if t in RARE_SPECIES and t == p)
    top1 = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    species = {"mAP": round(100 * mAP, 2), "mAP_ci95": [round(100 * float(np.percentile(boots, 2.5)), 2), round(100 * float(np.percentile(boots, 97.5)), 2)],
               "top1_accuracy": wilson(top1, len(animal)),
               "macro_recall": round(float(np.mean([v["recall"]["value"] for v in per_class.values() if v["support"]])), 2),
               "rare_recall": wilson(rare_k, rare_n),
               "rare_macro_recall": round(float(np.mean([0.0] if not any(c in per_class and per_class[c]["support"] for c in RARE_SPECIES) else [per_class[c]["recall"]["value"] for c in RARE_SPECIES if c in per_class and per_class[c]["support"]])), 2),
               "per_class": per_class,
               "confusion": _confusion(y_true, y_pred, classes)}

    # --- Operational safety: silent errors (wrong auto-label or animal discarded as empty w/o review) ---
    def silent_error(r):
        gt = gt_species.get(r["image_id"])
        if gt and r["status"] == "empty":
            return True
        if r["status"] == "auto" and (gt is None or r["top_species"] != gt):
            return True
        return False

    abst = [r for r in animal if r["status"] == "review"]
    auto = [r for r in animal if r["status"] == "auto"]
    auto_ok = sum(1 for r in auto if r["top_species"] == gt_species[r["image_id"]])
    crit = [r for r in ev if by_id[r["image_id"]]["condition"] in CRITICAL_CONDITIONS]
    crit_fail = sum(1 for r in crit if silent_error(r))
    crit_raw = sum(1 for r in crit if r["image_id"] in gt_species and (r["top_species"] != gt_species[r["image_id"]]))
    crit_animal = sum(1 for r in crit if r["image_id"] in gt_species)
    operational = {"silent_error_rate": wilson(sum(1 for r in ev if silent_error(r)), len(ev)),
                   "critical_scene_failure_rate": wilson(crit_fail, len(crit)),
                   "critical_scene_raw_error_rate": wilson(crit_raw, crit_animal),
                   "abstention_rate": wilson(len(abst), len(animal)),
                   "auto_label_precision": wilson(auto_ok, len(auto))}

    # --- condition slices + KPI-5 cross-condition gap ---
    slices = {}
    for cond in sorted({by_id[r["image_id"]]["condition"] for r in ev}):
        rs = [r for r in ev if by_id[r["image_id"]]["condition"] == cond]
        an = [r for r in rs if r["image_id"] in gt_species]
        slices[cond] = {
            "images": len(rs),
            "empty_filter_accuracy": wilson(sum(1 for r in rs if r["is_animal"] == (r["image_id"] in gt_species)), len(rs)),
            "species_recall": wilson(sum(1 for r in an if r["top_species"] == gt_species[r["image_id"]]), len(an)),
            "silent_errors": sum(1 for r in rs if silent_error(r)),
        }
    vals = [s["species_recall"]["value"] for s in slices.values() if s["species_recall"]["n"] >= 3]
    gap = round(max(vals) - min(vals), 2) if len(vals) > 1 else 0.0
    rare_by_cond = {}
    for cond in slices:
        an = [r for r in animal if by_id[r["image_id"]]["condition"] == cond and gt_species[r["image_id"]] in RARE_SPECIES]
        rare_by_cond[cond] = wilson(sum(1 for r in an if r["top_species"] == gt_species[r["image_id"]]), len(an))
    lat = percentiles([r["latency_ms"]["total"] for r in ev])
    return {"n_images": len(ev), "n_animal_frames": len(animal), "empty_filter": empty, "species": species,
            "operational": operational, "condition_slices": slices, "rare_recall_by_condition": rare_by_cond,
            "cross_condition_gap_pct": gap, "latency_ms": lat}


def _confusion(y_true, y_pred, classes):
    labels = list(classes) + ["__missed__"]
    idx = {c: i for i, c in enumerate(labels)}
    m = [[0] * len(labels) for _ in classes]
    for t, p in zip(y_true, y_pred):
        m[idx[t]][idx.get(p, len(labels) - 1)] += 1
    return {"rows": list(classes), "cols": labels, "matrix": m}
