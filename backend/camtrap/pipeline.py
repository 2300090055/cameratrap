"""End-to-end vertical slice: image -> quality gate -> empty-frame filter -> crops -> species -> decision."""
from __future__ import annotations

import time

import numpy as np
from PIL import Image

from . import __version__
from .config import RARE_SPECIES, PipelineConfig
from .detector import is_animal_frame
from .features import embed
from .geometry import GeometryError, crop_box, validate_xywh
from .quality import crop_occlusion, scene_quality

STATUS_HELP = {
    "empty": "Filtered as empty (no human review needed)",
    "empty_review": "Probably empty, but outside validated envelope - quick human check",
    "auto": "Auto-labelled with high confidence - human verifies",
    "review": "Abstained / degraded - full manual review required",
}


def analyze_image(img: Image.Image, image_id: str, detector, classifier, cfg: PipelineConfig,
                  background=None) -> dict:
    t0 = time.perf_counter()
    img = img.convert("RGB")
    W, H = img.size
    q = scene_quality(img, cfg)
    t1 = time.perf_counter()
    dets = detector.detect(img, background)
    t2 = time.perf_counter()
    flags = list(q["flags"])
    out_dets = []
    for d in dets:
        if d.category != "1" or d.conf < cfg.det_conf_threshold:
            continue
        rec = {**d.to_dict(), "species": None, "species_conf": 0.0, "top3": [], "abstained": False,
               "abstain_reason": None, "rare": False, "occlusion": 0.0}
        try:
            validate_xywh(d.bbox)  # NT-5 geometry contract
        except GeometryError as e:
            rec.update(abstained=True, abstain_reason=f"geometry_error: {e}")
            flags.append("geometry")
            out_dets.append(rec)
            continue
        box = crop_box(d.bbox, W, H)
        crop = img.crop(box)
        rec["occlusion"] = round(crop_occlusion(crop), 3)
        if classifier is not None:
            emb = embed(crop, d.bbox, (W, H))
            p = classifier.predict_proba(emb)[0]
            rec["ood_score"] = round(float(classifier.ood_score(emb)[0]), 3)
            order = np.argsort(-p)
            top = classifier.classes[order[0]]
            rec["species"], rec["species_conf"] = top, round(float(p[order[0]]), 4)
            rec["top3"] = [{"species": classifier.classes[i], "p": round(float(p[i]), 4)} for i in order[:3]]
            rec["probs"] = {c: round(float(v), 5) for c, v in zip(classifier.classes, p)}
            rec["rare"] = top in RARE_SPECIES
            if rec["ood_score"] > 1.0:
                rec.update(abstained=True, abstain_reason="out_of_distribution")  # unknown / novel animal
            elif rec["species_conf"] < cfg.abstain_threshold:
                rec.update(abstained=True, abstain_reason="low_confidence")
            elif rec["rare"] and rec["species_conf"] < cfg.rare_abstain_threshold:
                rec.update(abstained=True, abstain_reason="rare_species_low_confidence")  # NT-1
            # A rare species in the top-3 with material probability is never auto-dismissed silently.
            elif rec["rare"] and cfg.rare_always_review:
                rec.update(abstained=True, abstain_reason="rare_species_confirmation")
            elif any(t["species"] in RARE_SPECIES and t["p"] >= cfg.rare_candidate_p for t in rec["top3"][1:]):
                rec.update(abstained=True, abstain_reason="rare_species_candidate")
            if rec["occlusion"] > cfg.occlusion_frac:
                rec.update(abstained=True, abstain_reason=rec["abstain_reason"] or "occlusion")
                if "occlusion" not in flags:
                    flags.append("occlusion")
        out_dets.append(rec)
    t3 = time.perf_counter()
    is_animal = is_animal_frame(dets, cfg)
    if not is_animal:
        status = "empty" if q["in_envelope"] else "empty_review"
    elif any(r["abstained"] for r in out_dets) or not q["in_envelope"] or "occlusion" in flags:
        status = "review"
    else:
        status = "auto"
    top = max(out_dets, key=lambda r: r["conf"], default=None)
    return {
        "image_id": image_id, "width": W, "height": H, "quality": q, "flags": sorted(set(flags)),
        "detections": out_dets, "is_animal": is_animal, "status": status, "status_help": STATUS_HELP[status],
        "top_species": top["species"] if top else None,
        "top_species_conf": top["species_conf"] if top else 0.0,
        "latency_ms": {"quality": round((t1 - t0) * 1e3, 2), "detect": round((t2 - t1) * 1e3, 2),
                       "classify": round((t3 - t2) * 1e3, 2), "total": round((t3 - t0) * 1e3, 2)},
        "versions": {"app": __version__, "detector": getattr(detector, "name", "?"),
                     "classifier": f"{classifier.approach}@{classifier.checksum()}" if classifier else None,
                     "config": cfg.fingerprint()},
    }


def review_seconds(results: list[dict], cfg: PipelineConfig) -> dict:
    """AC-1 review-time model: manual baseline vs. assisted workflow."""
    cost = {"empty": 0.0, "empty_review": cfg.verify_seconds_per_image,
            "auto": cfg.verify_seconds_per_image, "review": cfg.manual_seconds_per_image}
    baseline = len(results) * cfg.manual_seconds_per_image
    assisted = sum(cost[r["status"]] for r in results)
    counts = {k: sum(1 for r in results if r["status"] == k) for k in cost}
    return {"images": len(results), "baseline_s": round(baseline, 1), "assisted_s": round(assisted, 1),
            "saved_s": round(baseline - assisted, 1),
            "saved_pct": round(100 * (baseline - assisted) / baseline, 2) if baseline else 0.0,
            "status_counts": counts,
            "assumptions": {"manual_seconds_per_image": cfg.manual_seconds_per_image,
                            "verify_seconds_per_image": cfg.verify_seconds_per_image}}
