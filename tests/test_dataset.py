import copy
import json

from camtrap import dataset


def test_corpus_valid_and_manifest_verifies(reference_run):
    from camtrap.config import FIXTURE_DIR
    meta = dataset.load(FIXTURE_DIR)
    v = dataset.validate(meta, FIXTURE_DIR)
    assert v["ok"], v["errors"]
    assert v["max_bbox_roundtrip_px"] <= 1.0
    man = json.loads((FIXTURE_DIR / "manifest.json").read_text())
    assert man["schema"] == "camtrap-evidence-manifest/1.0"
    assert all(len(i["sha256"]) == 64 for i in man["items"])
    assert dataset.verify_manifest(man, FIXTURE_DIR)["ok"]


def test_leakage_and_bad_annotation_detected(reference_run):
    from camtrap.config import FIXTURE_DIR
    meta = dataset.load(FIXTURE_DIR)
    bad = copy.deepcopy(meta)
    bad["images"][0]["split"] = "test"  # S01 now in train and test
    assert any("leakage" in e for e in dataset.validate(bad, FIXTURE_DIR)["errors"])
    bad = copy.deepcopy(meta)
    bad["annotations"][0]["category"] = "unicorn"
    assert not dataset.validate(bad, FIXTURE_DIR)["ok"]


def test_tampered_file_fails_hash(reference_run, tmp_path):
    from camtrap.config import FIXTURE_DIR
    man = json.loads((FIXTURE_DIR / "manifest.json").read_text())
    man = copy.deepcopy(man)
    man["items"][0]["sha256"] = "0" * 64
    r = dataset.verify_manifest(man, FIXTURE_DIR)
    assert not r["ok"] and r["n_mismatched"] == 1
