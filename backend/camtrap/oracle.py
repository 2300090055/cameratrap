"""Independent expected-result oracle (FR-2).

Deliberately re-implements the headline numbers in plain Python from the raw per-image results and
the ground-truth file, sharing no code with `metrics.py`. The reproduce run fails if they disagree.
"""
from __future__ import annotations


def recompute(results: list[dict], annotations: dict) -> dict:
    truth = {}
    for a in annotations["annotations"]:
        if a["image_id"] not in truth:
            truth[a["image_id"]] = a["category"]
    ids = {im["id"] for im in annotations["images"]}
    rows = [r for r in results if r["image_id"] in ids]
    ok = 0
    for r in rows:
        has_animal = r["image_id"] in truth
        if bool(r["is_animal"]) is has_animal:
            ok += 1
    hit, tot = {}, {}
    for r in rows:
        t = truth.get(r["image_id"])
        if t is None:
            continue
        tot[t] = tot.get(t, 0) + 1
        if r["top_species"] == t:
            hit[t] = hit.get(t, 0) + 1
    return {"empty_filter_accuracy": round(100.0 * ok / len(rows), 2) if rows else None,
            "per_class_recall": {c: round(100.0 * hit.get(c, 0) / n, 2) for c, n in tot.items()}}


def check(oracle: dict, metrics: dict, tol: float = 0.01) -> dict:
    diffs = []
    a = metrics["empty_filter"]["accuracy"]["value"]
    if abs(a - oracle["empty_filter_accuracy"]) > tol:
        diffs.append(f"empty_filter_accuracy metrics={a} oracle={oracle['empty_filter_accuracy']}")
    for c, v in oracle["per_class_recall"].items():
        m = metrics["species"]["per_class"][c]["recall"]["value"]
        if abs(m - v) > tol:
            diffs.append(f"recall[{c}] metrics={m} oracle={v}")
    return {"agree": not diffs, "differences": diffs}
