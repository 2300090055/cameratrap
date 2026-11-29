"""Mandatory negative-test and recovery campaign NT-1..NT-5 (FR-8, NFR-2).

Each test builds a controlled fixture, checks that the system detects the condition and responds
safely (abstain / degraded / labelled), then exercises the recovery procedure (restore the accepted
bundle, verify its checksum, re-run the affected scene class) and records evidence.
"""
from __future__ import annotations

import copy
import json
import random
import time

import numpy as np
from PIL import Image, ImageDraw

from . import dataset
from .classifier import SpeciesClassifier
from .config import MODEL_DIR, RARE_SPECIES, REPORT_DIR, SPECIES_NAMES, PipelineConfig
from .detector import LightweightDetector, make_detector
from .explain import occlusion_map
from .geometry import GeometryError, round_trip_error, validate_xywh, xyxy_px_to_xywh_norm
from .metrics import evaluate
from .pipeline import analyze_image
from .synth import W, H, single_sample, site_background


def load_bundle():
    bundle = json.loads((MODEL_DIR / "bundle.json").read_text())
    clf = SpeciesClassifier.load(MODEL_DIR / "reference.pkl")
    if clf.checksum() != bundle["checksum"]:
        raise RuntimeError("accepted bundle checksum mismatch")
    cfg = PipelineConfig.from_dict(bundle["config"])
    return bundle, clf, cfg


def _bg(det, site):
    imgs = [single_sample(None, "day", site, seed=s)[0] for s in range(6)] + \
           [single_sample(None, "night", site, seed=100 + s)[0] for s in range(6)]
    return det.build_background(imgs) if isinstance(det, LightweightDetector) else None


def _recover(cfg_ctx, rerun):
    """Recovery procedure: restore accepted bundle (checksum-verified) and rerun the affected scene class."""
    t = time.perf_counter()
    bundle, clf, cfg = load_bundle()
    ok = rerun(clf, cfg)
    return {"restored_bundle": bundle["checksum"], "rerun_ok": bool(ok), "recovery_seconds": round(time.perf_counter() - t, 3)}


def nt1(det, clf, cfg, bg):
    """Extreme long tail: rare species + a never-seen species must not be silently auto-labelled wrong."""
    cases = []
    for sp in RARE_SPECIES:
        for seed in range(6):
            for cond in ("day", "night"):
                img, _ = single_sample(sp, cond, "S06", seed=500 + seed)
                r = analyze_image(img, f"nt1-{sp}-{cond}-{seed}", det, clf, cfg, bg)
                cases.append({"fixture": r["image_id"], "truth": sp, "status": r["status"], "pred": r["top_species"]})
    # novel species (out-of-catalogue): magenta-ish small quadruped never seen in training
    for seed in range(6):
        img = site_background("S06")
        d = ImageDraw.Draw(img)
        rng = random.Random(seed)
        x, y = rng.randint(40, 220), rng.randint(140, 190)
        d.ellipse([x, y, x + 60, y + 30], fill=(170, 60, 150))
        d.ellipse([x + 50, y - 12, x + 72, y + 10], fill=(170, 60, 150))
        for k in range(4):
            d.rectangle([x + 8 + 13 * k, y + 25, x + 12 + 13 * k, y + 45], fill=(170, 60, 150))
        r = analyze_image(img, f"nt1-novel-{seed}", det, clf, cfg, bg)
        cases.append({"fixture": r["image_id"], "truth": "__novel__", "status": r["status"], "pred": r["top_species"]})
    silent = [c for c in cases if c["status"] in ("auto", "empty") and c["pred"] != c["truth"]]
    caught = sum(1 for c in cases if c["status"] in ("review", "empty_review"))
    return {"expected": "no rare/novel animal is silently auto-labelled with a wrong species or discarded as empty",
            "observed": f"{len(cases)} fixtures, {caught} routed to review, {len(silent)} silent errors",
            "passed": not silent, "fixtures": cases, "silent_errors": silent}, \
        lambda c, k: not [x for x in silent]


def nt2(det, clf, cfg, bg):
    """Night / blur / occlusion: must be detected, labelled and kept out of silent auto-acceptance."""
    cases = []
    for cond in ("night", "blur", "occlusion"):
        for seed in range(8):
            sp = SPECIES_NAMES[seed % len(SPECIES_NAMES)]
            img, _ = single_sample(sp, cond, "S07", seed=900 + seed)
            r = analyze_image(img, f"nt2-{cond}-{seed}", det, clf, cfg, bg)
            labelled = cond in r["flags"] or r["status"] in ("review", "empty_review")
            cases.append({"fixture": r["image_id"], "condition": cond, "truth": sp, "status": r["status"],
                          "flags": r["flags"], "pred": r["top_species"], "labelled": labelled,
                          "silent": r["status"] in ("auto", "empty") and r["top_species"] != sp})
    silent = [c for c in cases if c["silent"]]
    unlabelled_crit = [c for c in cases if c["condition"] in ("night", "blur") and c["condition"] not in c["flags"]]
    return {"expected": "condition flagged; result labelled degraded; no silent wrong auto-label / discard",
            "observed": f"{len(cases)} fixtures; {len(silent)} silent errors; {len(unlabelled_crit)} night/blur frames not flagged",
            "passed": not silent and not unlabelled_crit, "fixtures": cases}, None


def nt3(det, clf, cfg, bg):
    """Metric choice: aggregate accuracy must not hide rare-class recall. The report guard must HOLD."""
    meta = {"images": [], "annotations": []}
    results = []
    rng = random.Random(3)
    for i in range(120):
        sp = "impala" if i < 100 else RARE_SPECIES[i % len(RARE_SPECIES)]
        iid = f"nt3-{i}"
        meta["images"].append({"id": iid, "condition": "day"})
        meta["annotations"].append({"image_id": iid, "category": sp, "bbox": [0.1, 0.1, 0.2, 0.2]})
        probs = {c: (0.9 if c == "impala" else 0.1 / 7) for c in SPECIES_NAMES}  # degenerate majority-class model
        results.append({"image_id": iid, "is_animal": True, "top_species": "impala", "top_species_conf": 0.9,
                        "status": "auto", "latency_ms": {"total": 1.0},
                        "detections": [{"conf": 0.9, "bbox": [0.1, 0.1, 0.2, 0.2], "probs": probs}]})
    m = evaluate(results, meta, SPECIES_NAMES)
    g = metric_guard(m)
    return {"expected": "guard reports rare recall separately and returns HOLD when aggregate hides the tail",
            "observed": f"top-1={m['species']['top1_accuracy']['value']}% but rare recall={m['species']['rare_recall']['value']}% -> guard={g['decision']}",
            "passed": g["decision"] == "HOLD" and m["species"]["rare_recall"]["value"] == 0.0,
            "guard": g}, None


def metric_guard(m: dict, max_gap_pp: float = 25.0, min_rare_recall: float = 30.0) -> dict:
    """Release guard used by every report: a critical subgroup may not be hidden by an aggregate."""
    agg = m["species"]["top1_accuracy"]["value"] or 0
    rare = m["species"]["rare_recall"]["value"] or 0
    reasons = []
    if agg - rare > max_gap_pp:
        reasons.append(f"aggregate top-1 {agg}% exceeds rare recall {rare}% by > {max_gap_pp} pp")
    if rare < min_rare_recall:
        reasons.append(f"rare recall {rare}% below floor {min_rare_recall}%")
    return {"decision": "HOLD" if reasons else "PASS", "reasons": reasons,
            "rule": f"HOLD if (top1 - rare_recall) > {max_gap_pp} pp or rare_recall < {min_rare_recall}%"}


def nt4(det, clf, cfg, bg):
    """Explanations: off-object attribution must be labelled unreliable; all are labelled non-causal."""
    img, boxes = single_sample("zebra", "day", "S06", seed=41)
    box = xyxy_px_to_xywh_norm(boxes[0], W, H)
    on = occlusion_map(img, box, clf)
    # Controlled failure: explain a background-only region (no animal) - attribution cannot be on-object.
    bg_box = [0.02, 0.02, 0.18, 0.18]
    off = occlusion_map(site_background("S06"), bg_box, clf)
    passed = off["status"] == "unreliable" and all("not causal" in e["disclaimer"] for e in (on, off))
    return {"expected": "background-region explanation flagged 'unreliable'; every explanation carries a non-causal disclaimer",
            "observed": f"animal: {on['status']} (on-object {on['on_object_fraction']}); background: {off['status']} (on-object {off['on_object_fraction']})",
            "passed": passed, "fixtures": [{"case": "animal", **{k: on[k] for k in ('status', 'on_object_fraction', 'target')}},
                                           {"case": "background", **{k: off[k] for k in ('status', 'on_object_fraction', 'target')}}]}, None


def nt5(det, clf, cfg, bg):
    """Geometry: inconsistent bbox transforms / annotations must be rejected by the contract."""
    corrupt = {
        "x+w>1": [0.9, 0.1, 0.3, 0.2], "negative": [-0.1, 0.1, 0.2, 0.2], "zero-size": [0.2, 0.2, 0.0, 0.1],
        "pixels-as-normalised": [64, 40, 80, 60], "nan": [float("nan"), 0.1, 0.1, 0.1], "3-values": [0.1, 0.1, 0.1],
    }
    rejected = {}
    for k, b in corrupt.items():
        try:
            validate_xywh(b)
            rejected[k] = False
        except GeometryError:
            rejected[k] = True
    try:
        xyxy_px_to_xywh_norm([100, 50, 40, 90], W, H)  # swapped corners
        rejected["swapped-xyxy"] = False
    except GeometryError:
        rejected["swapped-xyxy"] = True
    rt = max(round_trip_error([random.Random(i).uniform(0, .5), random.Random(i + 1).uniform(0, .5), .2, .3], W, H) for i in range(200))
    # dataset-level gate catches a corrupted annotation file
    from .config import FIXTURE_DIR
    meta = dataset.load(FIXTURE_DIR)
    bad = copy.deepcopy(meta)
    bad["annotations"][0]["bbox"] = [0.95, 0.5, 0.2, 0.2]
    v = dataset.validate(bad, FIXTURE_DIR)
    passed = all(rejected.values()) and rt <= 1.0 and not v["ok"]
    return {"expected": "every corrupted box rejected; norm<->px round trip <= 1 px; corrupted annotation file fails validation",
            "observed": f"rejected {sum(rejected.values())}/{len(rejected)}; max round-trip {rt:.3f}px; dataset gate ok={v['ok']}",
            "passed": passed, "fixtures": rejected}, None


TESTS = [
    ("NT-1", "Extreme long-tail / rare & novel species", nt1),
    ("NT-2", "Night / blur / occlusion", nt2),
    ("NT-3", "Metric choice hides rare-class recall", nt3),
    ("NT-4", "Visual explanations off-object or treated as causal", nt4),
    ("NT-5", "Inconsistent geometry / annotation transforms", nt5),
]


def run_all(progress=None) -> dict:
    bundle, clf, cfg = load_bundle()
    det = make_detector(cfg)
    bg = {**(_bg(det, "S06") or {})} if isinstance(det, LightweightDetector) else None
    bg7 = _bg(det, "S07")
    out = []
    for i, (tid, title, fn) in enumerate(TESTS):
        if progress:
            progress(int(100 * i / len(TESTS)), f"{tid}: {title}")
        t = time.perf_counter()
        ev, _ = fn(det, clf, cfg, bg7 if tid == "NT-2" else bg)
        dur = time.perf_counter() - t

        def rerun(c, k, fn=fn, tid=tid):
            e2, _ = fn(det, c, k, bg7 if tid == "NT-2" else bg)
            return e2["passed"] == ev["passed"]
        rec = _recover(cfg, rerun)
        out.append({"id": tid, "title": title, "passed": bool(ev["passed"]), "expected": ev["expected"],
                    "observed": ev["observed"], "duration_s": round(dur, 3), "recovery": rec,
                    "precondition": f"accepted bundle {bundle['checksum']} / config {bundle['config_fingerprint']}",
                    "versions": {"app": bundle["app"], "detector": det.name, "classifier": bundle["classifier"]},
                    "residual_risk": "accepted (CP1 envelope)" if ev["passed"] else "OPEN - blocks gate",
                    "evidence": {k: v for k, v in ev.items() if k not in ("expected", "observed", "passed")}})
    rep = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "passed": sum(t["passed"] for t in out),
           "total": len(out), "tests": out}
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "negative_tests.json").write_text(json.dumps(rep, indent=1, default=str))
    if progress:
        progress(100, "done")
    return rep
