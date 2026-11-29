"""FR-2 one-command reference reproduction: `python -m camtrap reproduce`.

fixtures -> validate + manifest -> detector (O1) -> crops of detected animals -> train approaches A/B ->
select on validation site -> full-pipeline evaluation on reserved AC-3 sites -> oracle cross-check ->
latency trials -> resource profile -> failure log -> frozen baseline for CP2.
"""
from __future__ import annotations

import json
import logging
import os
import platform
import sys
import time
from pathlib import Path

try:
    import resource
except ImportError:
    resource = None

import numpy as np
from PIL import Image

from . import __version__, dataset, oracle, synth
from .classifier import APPROACHES, SpeciesClassifier
from .config import (CONDITIONS, FIXTURE_DIR, MODEL_DIR, RUN_DIR, PipelineConfig, ensure_dirs)
from .detector import LightweightDetector, make_detector
from .features import embed
from .geometry import crop_box, iou_xywh
from .metrics import evaluate, percentiles
from .pipeline import analyze_image, review_seconds

log = logging.getLogger("camtrap.experiment")


def _progress(cb, pct, msg):
    log.info("[%3d%%] %s", pct, msg)
    if cb:
        cb(pct, msg)


def _peak_rss_mb() -> float:
    if resource is not None:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    if sys.platform == "win32":
        import ctypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        if ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.windll.kernel32.GetCurrentProcess(),
            ctypes.byref(counters),
            counters.cb,
        ):
            return counters.PeakWorkingSetSize / (1024 * 1024)
    return 0.0


def ensure_fixtures(n_per_site: int = 100, seed: int = 1337, force: bool = False) -> dict:
    ensure_dirs()
    if force or not (FIXTURE_DIR / "annotations.json").exists():
        synth.generate(FIXTURE_DIR, n_per_site=n_per_site, seed=seed)
    return dataset.load(FIXTURE_DIR)


def site_backgrounds(meta: dict, detector) -> dict:
    if not isinstance(detector, LightweightDetector):
        return {}
    bysite: dict[str, list] = {}
    for im in meta["images"]:
        bysite.setdefault(im["location"], []).append(Image.open(FIXTURE_DIR / im["file_name"]))
    return {s: detector.build_background(ims) for s, ims in bysite.items()}


def reproduce(cfg: PipelineConfig | None = None, progress=None, n_per_site: int = 100,
              latency_trials: int = 30) -> dict:
    cfg = cfg or PipelineConfig()
    errs = cfg.validate()
    if errs:
        raise ValueError("; ".join(errs))
    np.random.seed(cfg.seed)
    t_start = time.perf_counter()
    run_id = time.strftime("run-%Y%m%d-%H%M%S")
    run_dir = RUN_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    _progress(progress, 3, "Generating / loading fixtures")
    meta = ensure_fixtures(n_per_site=n_per_site, seed=cfg.seed)
    _progress(progress, 8, "Validating corpus + writing evidence manifest")
    val = dataset.validate(meta, FIXTURE_DIR)
    if not val["ok"]:
        raise RuntimeError(f"dataset validation failed: {val['errors'][:5]}")
    manifest = dataset.build_manifest(meta, FIXTURE_DIR)
    (FIXTURE_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1))

    detector = make_detector(cfg)
    _progress(progress, 12, f"Building camera background models ({detector.name})")
    bgs = site_backgrounds(meta, detector)
    images = {im["id"]: im for im in meta["images"]}
    gt: dict[str, list] = {}
    for a in meta["annotations"]:
        gt.setdefault(a["image_id"], []).append(a)

    # ---- O1: run detector on every frame ----
    _progress(progress, 18, "O1: empty-frame filter over all frames")
    det_cache = {}
    pil_cache = {}
    for k, im in enumerate(meta["images"]):
        pil = Image.open(FIXTURE_DIR / im["file_name"]).convert("RGB")
        pil_cache[im["id"]] = pil
        det_cache[im["id"]] = detector.detect(pil, bgs.get(im["location"]))

    # ---- crops of *detected* animals (matched to GT label) + GT crops ----
    _progress(progress, 35, "Extracting crops of detected animals")
    X: dict[str, list] = {"train": [], "val": [], "test": []}
    Y: dict[str, list] = {"train": [], "val": [], "test": []}
    n_detected_crops = 0
    for iid, anns in gt.items():
        im = images[iid]
        pil = pil_cache[iid]
        W, H = pil.size
        boxes = [(a["bbox"], a["category"]) for a in anns]
        if im["split"] == "train":
            for d in det_cache[iid]:
                best = max(anns, key=lambda a: iou_xywh(d.bbox, a["bbox"]))
                if iou_xywh(d.bbox, best["bbox"]) >= 0.3 and d.conf >= cfg.det_conf_threshold:
                    boxes.append((d.bbox, best["category"]))
                    n_detected_crops += 1
        for b, lab in boxes:
            X[im["split"]].append(embed(pil.crop(crop_box(b, W, H)), b, (W, H)))
            Y[im["split"]].append(lab)

    # ---- O2: train >= 2 reference approaches, select on validation site ----
    comparison = {}
    models = {}
    Xtr = np.stack(X["train"])
    Xva = np.stack(X["val"])
    for i, ap in enumerate(APPROACHES):
        _progress(progress, 45 + 8 * i, f"O2: training approach '{ap}'")
        m = SpeciesClassifier.train(ap, Xtr, Y["train"], cfg.seed)
        models[ap] = m
        pv = m.predict_proba(Xva)
        pred = [m.classes[j] for j in pv.argmax(1)]
        rec = {c: np.mean([p == c for p, t in zip(pred, Y["val"]) if t == c]) for c in set(Y["val"])}
        from .config import RARE_SPECIES
        t = time.perf_counter()
        for _ in range(200):
            m.predict_proba(Xva[:1])
        infer_ms = (time.perf_counter() - t) / 200 * 1e3
        comparison[ap] = {
            "val_top1": round(100 * float(np.mean([p == t for p, t in zip(pred, Y["val"])])), 2),
            "val_macro_recall": round(100 * float(np.mean(list(rec.values()))), 2),
            "val_rare_recall": round(100 * float(np.mean([rec[c] for c in RARE_SPECIES if c in rec])), 2),
            "train_seconds": round(m.train_seconds, 3), "infer_ms_per_crop": round(infer_ms, 4),
            "model_kb": round(m.size_bytes() / 1024, 1), "n_train_crops": m.n_train,
        }
    # Trade-off rule (documented in docs/ADR-002): maximise validation macro recall; if within 1.0 pt,
    # prefer the cheaper model (lower inference latency) - the AC-4 resource envelope matters at 1e6 images.
    ranked = sorted(APPROACHES, key=lambda a: -comparison[a]["val_macro_recall"])
    best = ranked[0]
    if comparison[ranked[0]]["val_macro_recall"] - comparison[ranked[1]]["val_macro_recall"] <= 1.0:
        best = min(ranked[:2], key=lambda a: comparison[a]["infer_ms_per_crop"])
    if cfg.classifier_approach in APPROACHES:
        best = cfg.classifier_approach
    selected = models[best]
    selection = {"selected": best, "rule": "max val macro-recall; within 1.0 pt -> lower latency", "comparison": comparison}

    # ---- full-pipeline evaluation on reserved AC-3 sites (and val for reference) ----
    def run_split(model, split):
        out = []
        for iid, im in images.items():
            if im["split"] != split:
                continue
            out.append({**analyze_image(pil_cache[iid], iid, _CachedDetector(det_cache[iid], detector.name), model, cfg),
                        "site": im["location"], "condition": im["condition"], "datetime": im["datetime"]})
        return out

    _progress(progress, 65, "Evaluating full pipeline on unseen AC-3 sites")
    split_meta = lambda s: {**meta, "images": [im for im in meta["images"] if im["split"] == s],
                            "annotations": [a for a in meta["annotations"] if images[a["image_id"]]["split"] == s]}
    test_meta = split_meta("test")
    results = {}
    metrics_by_model = {}
    for ap, m in models.items():
        res = run_split(m, "test")
        results[ap] = res
        metrics_by_model[ap] = evaluate(res, test_meta, m.classes, seed=cfg.seed)
    metrics = metrics_by_model[best]
    test_results = results[best]

    _progress(progress, 75, "Independent oracle cross-check")
    orc = oracle.recompute(test_results, test_meta)
    orc_check = oracle.check(orc, metrics)
    if not orc_check["agree"]:
        raise RuntimeError(f"oracle disagreement: {orc_check['differences']}")

    # ---- KPI-6 latency: warm, >=30 measured trials per condition, monotonic clock ----
    _progress(progress, 80, f"Latency trials ({latency_trials}/condition, warmed)")
    by_cond: dict[str, list] = {}
    for iid, im in images.items():
        if im["split"] == "test":
            by_cond.setdefault(im["condition"], []).append(iid)
    lat = {}
    for _ in range(5):  # warm-up
        analyze_image(pil_cache[by_cond["day"][0]], "warm", detector, selected, cfg, bgs.get("S06"))
    failures_lat = 0
    for cond in CONDITIONS:
        ids = by_cond.get(cond, [])
        if not ids:
            continue
        ts = []
        for k in range(latency_trials):
            iid = ids[k % len(ids)]
            t0 = time.perf_counter()
            try:
                analyze_image(pil_cache[iid], iid, detector, selected, cfg, bgs.get(images[iid]["location"]))
            except Exception:
                failures_lat += 1
                continue
            ts.append((time.perf_counter() - t0) * 1e3)
        lat[cond] = percentiles(ts)
    all_ts = []
    for iid in list(images)[:0]:
        pass
    latency = {"per_condition": lat, "failures": failures_lat, "trials_per_condition": latency_trials,
               "clock": "time.perf_counter (monotonic)"}

    time_saved = review_seconds(test_results, cfg)
    # per-image processing-time view of KPI-3 (seconds of human time per image, assisted)
    cost = {"empty": 0.0, "empty_review": cfg.verify_seconds_per_image, "auto": cfg.verify_seconds_per_image,
            "review": cfg.manual_seconds_per_image}
    per_img_human = [cost[r["status"]] for r in test_results]
    time_saved["human_seconds_per_image"] = percentiles(per_img_human)

    # ---- failure log (every silent error + every abstention on the acceptance partition) ----
    gt_sp = {k: v[0]["category"] for k, v in gt.items()}
    failure_log = []
    for r in test_results:
        g = gt_sp.get(r["image_id"])
        kind = None
        if g and r["status"] == "empty":
            kind = "SILENT_MISS"
        elif r["status"] == "auto" and r["top_species"] != g:
            kind = "SILENT_MISLABEL"
        elif g and r["status"] == "empty_review":
            kind = "DEGRADED_MISS_ROUTED_TO_REVIEW"
        elif g and r["top_species"] != g and r["status"] == "review":
            kind = "ABSTAINED_WRONG (caught)"
        if kind:
            failure_log.append({"image_id": r["image_id"], "site": r["site"], "condition": r["condition"],
                                "kind": kind, "expected": g, "observed": r["top_species"],
                                "confidence": r["top_species_conf"], "status": r["status"], "flags": r["flags"],
                                "config": r["versions"]["config"], "classifier": r["versions"]["classifier"]})

    # ---- resource profile ----
    peak_rss_mb = _peak_rss_mb()
    import sklearn, scipy, PIL
    resource_profile = {
        "wall_seconds_total": round(time.perf_counter() - t_start, 2),
        "peak_rss_mb": round(peak_rss_mb, 1),
        "cpu": platform.processor() or platform.machine(), "cpu_count": os.cpu_count(),
        "gpu": "none (CPU envelope)", "python": sys.version.split()[0], "platform": platform.platform(),
        "libs": {"numpy": np.__version__, "scikit-learn": sklearn.__version__, "scipy": scipy.__version__, "pillow": PIL.__version__},
        "detector": detector.name, "classifier": f"{best}@{selected.checksum()}",
        "model_kb": comparison[best]["model_kb"], "train_seconds": comparison[best]["train_seconds"],
        "images_processed": len(images),
    }

    # ---- persist the accepted bundle + evidence ----
    _progress(progress, 92, "Persisting model bundle and evidence")
    selected.save(MODEL_DIR / "reference.pkl")
    for ap, m in models.items():
        m.save(MODEL_DIR / f"{ap}.pkl")
    bundle = {"app": __version__, "classifier": best, "checksum": selected.checksum(), "detector": detector.name,
              "config": cfg.to_dict(), "config_fingerprint": cfg.fingerprint(),
              "feature_version": selected.feature_version, "corpus_sha256": manifest["corpus_sha256"], "run_id": run_id}
    (MODEL_DIR / "bundle.json").write_text(json.dumps(bundle, indent=1))

    summary = {
        "run_id": run_id, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "bundle": bundle,
        "dataset_validation": val, "selection": selection, "metrics": metrics,
        "metrics_all_approaches": {ap: _headline(m) for ap, m in metrics_by_model.items()},
        "oracle": {"values": orc, **orc_check}, "latency": latency, "time_saved": time_saved,
        "resource_profile": resource_profile, "failure_log_count": len(failure_log),
        "n_detected_training_crops": n_detected_crops,
        "kpi_baseline": kpi_baseline(metrics, time_saved, latency),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    (run_dir / "results_test.json").write_text(json.dumps(test_results))
    (run_dir / "failure_log.json").write_text(json.dumps(failure_log, indent=1))
    (RUN_DIR / "latest.txt").write_text(run_id)
    (MODEL_DIR / "baseline_cp1.json").write_text(json.dumps(summary["kpi_baseline"], indent=1))
    _progress(progress, 100, f"Done: {run_id}")
    return summary


def _headline(m: dict) -> dict:
    return {"mAP": m["species"]["mAP"], "macro_recall": m["species"]["macro_recall"],
            "rare_recall": m["species"]["rare_recall"]["value"], "top1": m["species"]["top1_accuracy"]["value"],
            "empty_filter_accuracy": m["empty_filter"]["accuracy"]["value"],
            "critical_scene_failure_rate": m["operational"]["critical_scene_failure_rate"]["value"]}


def kpi_baseline(metrics: dict, time_saved: dict, latency: dict) -> dict:
    """The frozen O2 reference values every CP2 (O3) contribution is compared against."""
    all_p95 = max(v["p95"] for v in latency["per_condition"].values() if v["p95"] is not None)
    return {
        "KPI-1 recall on rare species (%)": metrics["species"]["rare_recall"],
        "KPI-2 empty-frame filter accuracy (%)": metrics["empty_filter"]["accuracy"],
        "KPI-3 time saved (% of manual review)": time_saved["saved_pct"],
        "KPI-3 assisted human seconds / image p95": time_saved["human_seconds_per_image"]["p95"],
        "KPI-4 critical-scene failure rate (%)": metrics["operational"]["critical_scene_failure_rate"],
        "KPI-5 cross-condition performance gap (%)": metrics["cross_condition_gap_pct"],
        "KPI-6 inference latency p95 (ms, worst condition)": round(all_p95, 2),
        "mAP (%)": metrics["species"]["mAP"],
        "macro recall (%)": metrics["species"]["macro_recall"],
        "CP2 targets": {
            "KPI-1": "≥ baseline + 3 pp", "KPI-2": "≥ baseline + 3 pp or within 1 pp with ≥20% resource gain",
            "KPI-3": "p95 ≤ 0.80 × baseline", "KPI-4": "≤ 0.80 × baseline, no critical condition worse",
            "KPI-5": "≤ 0.80 × baseline", "KPI-6": "p95 ≤ 0.80 × baseline"},
    }


class _CachedDetector:
    """Replays cached detections so evaluation of several classifiers sees identical O1 output (AC-4)."""
    def __init__(self, dets, name):
        self.dets, self.name = dets, name

    def detect(self, image, background=None):
        return self.dets


def latest_run() -> dict | None:
    p = RUN_DIR / "latest.txt"
    if not p.exists():
        return None
    rd = RUN_DIR / p.read_text().strip()
    if not (rd / "summary.json").exists():
        return None
    return json.loads((rd / "summary.json").read_text())


def latest_run_dir() -> Path | None:
    p = RUN_DIR / "latest.txt"
    return RUN_DIR / p.read_text().strip() if p.exists() else None
