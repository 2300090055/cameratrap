import json

from camtrap.classifier import APPROACHES, SpeciesClassifier
from camtrap.config import MODEL_DIR, RARE_SPECIES, SPECIES_NAMES


def test_reproduce_and_oracle(reference_run):
    s = reference_run
    assert s["oracle"]["agree"]
    assert s["selection"]["selected"] in APPROACHES
    assert set(s["selection"]["comparison"]) == set(APPROACHES)
    m = s["metrics"]
    assert set(m["species"]["per_class"]) == set(SPECIES_NAMES)
    assert 0 <= m["species"]["mAP"] <= 100
    assert m["empty_filter"]["accuracy"]["value"] >= 85.0       # O1 sanity floor
    assert m["species"]["mAP"] >= 60.0                          # O2 sanity floor
    for c in ("day", "night"):
        assert c in m["condition_slices"]
    assert all(v["n"] >= 30 for v in s["latency"]["per_condition"].values())


def test_no_silent_errors_on_critical_scenes(reference_run):
    op = reference_run["metrics"]["operational"]
    assert op["critical_scene_failure_rate"]["value"] <= 5.0
    assert op["silent_error_rate"]["value"] <= 5.0


def test_bundle_checksum_and_baseline(reference_run):
    b = json.loads((MODEL_DIR / "bundle.json").read_text())
    clf = SpeciesClassifier.load(MODEL_DIR / "reference.pkl")
    assert clf.checksum() == b["checksum"]
    base = json.loads((MODEL_DIR / "baseline_cp1.json").read_text())
    for k in ("KPI-1", "KPI-2", "KPI-3", "KPI-4", "KPI-5", "KPI-6"):
        assert any(x.startswith(k) for x in base)


def test_rare_species_never_auto_labelled(reference_run):
    from camtrap.experiment import latest_run_dir
    res = json.loads((latest_run_dir() / "results_test.json").read_text())
    assert not [r for r in res if r["status"] == "auto" and r["top_species"] in RARE_SPECIES]
