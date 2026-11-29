import pytest

from camtrap.metrics import detector_ap50, evaluate, percentiles, wilson
from camtrap.oracle import check, recompute


def test_wilson_bounds():
    w = wilson(8, 10)
    assert w["value"] == 80.0 and w["lo"] < 80 < w["hi"]
    assert wilson(0, 0)["value"] is None
    assert wilson(0, 20)["lo"] == 0


def test_percentiles():
    p = percentiles(list(range(1, 101)))
    assert p["p50"] == pytest.approx(50.5) and p["p99"] > p["p95"] > p["p50"]


def test_ap50_perfect_and_miss():
    gt = {"a": [[0.1, 0.1, 0.2, 0.2]], "b": [[0.5, 0.5, 0.2, 0.2]]}
    res = [{"image_id": "a", "detections": [{"conf": .9, "bbox": [0.1, 0.1, 0.2, 0.2]}]},
           {"image_id": "b", "detections": [{"conf": .8, "bbox": [0.5, 0.5, 0.2, 0.2]}]}]
    assert detector_ap50(res, gt) == pytest.approx(1.0)
    res[1]["detections"][0]["bbox"] = [0.0, 0.0, 0.05, 0.05]
    assert detector_ap50(res, gt) == pytest.approx(0.5)


def _toy():
    classes = ["impala", "leopard"]
    meta = {"images": [{"id": f"i{k}", "condition": "day"} for k in range(6)],
            "annotations": [{"image_id": "i0", "category": "impala", "bbox": [0, 0, .1, .1]},
                            {"image_id": "i1", "category": "impala", "bbox": [0, 0, .1, .1]},
                            {"image_id": "i2", "category": "leopard", "bbox": [0, 0, .1, .1]},
                            {"image_id": "i3", "category": "leopard", "bbox": [0, 0, .1, .1]}]}
    def r(i, animal, sp, p_leo, status="auto"):
        dets = [{"conf": .9, "bbox": [0, 0, .1, .1], "probs": {"impala": 1 - p_leo, "leopard": p_leo}}] if animal else []
        return {"image_id": i, "is_animal": animal, "top_species": sp, "top_species_conf": .9, "status": status,
                "latency_ms": {"total": 1.0}, "detections": dets}
    res = [r("i0", True, "impala", .1), r("i1", True, "impala", .2), r("i2", True, "leopard", .9, "review"),
           r("i3", True, "impala", .4), r("i4", False, None, 0, "empty"), r("i5", True, "impala", .1)]
    return classes, meta, res


def test_evaluate_counts_and_oracle_agree():
    classes, meta, res = _toy()
    m = evaluate(res, meta, classes)
    assert m["empty_filter"]["confusion"] == {"tp": 4, "fp": 1, "fn": 0, "tn": 1}
    assert m["species"]["per_class"]["impala"]["recall"]["value"] == 100.0
    assert m["species"]["per_class"]["leopard"]["recall"]["value"] == 50.0
    assert m["species"]["rare_recall"]["value"] == 50.0
    # i3 is a wrong auto label, i5 is an auto label on an empty frame -> 2 silent errors
    assert m["operational"]["silent_error_rate"]["k"] == 2
    assert check(recompute(res, meta), m)["agree"]


def test_oracle_detects_disagreement():
    classes, meta, res = _toy()
    m = evaluate(res, meta, classes)
    m["species"]["per_class"]["impala"]["recall"]["value"] = 12.0
    assert not check(recompute(res, meta), m)["agree"]
