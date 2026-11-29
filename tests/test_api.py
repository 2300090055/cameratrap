import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image


@pytest.fixture(scope="module")
def client(reference_run):
    from camtrap import api
    api.svc = None  # fresh service bound to the test bundle
    return TestClient(api.app)


def test_health_and_catalog(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["classifier"]
    assert len(client.get("/api/catalog").json()["species"]) == 8


def test_sample_batch_export_explain_review(client):
    b = client.post("/api/sample", json={"species": "zebra", "condition": "day", "site": "S06", "count": 2, "seed": 7}).json()
    assert b["n"] == 10 and b["background_model"]
    animals = [r for r in b["results"] if r["truth"] == "zebra"]
    assert all(r["is_animal"] for r in animals)
    empties = [r for r in b["results"] if r["truth"] is None]
    assert sum(not r["is_animal"] for r in empties) >= 7
    csv = client.get(f"/api/batches/{b['id']}/export?fmt=csv")
    assert csv.status_code == 200 and csv.text.startswith("image_id,status")
    md = client.get(f"/api/batches/{b['id']}/export?fmt=megadetector").json()
    assert md["detection_categories"]["1"] == "animal" and len(md["images"]) == 10
    ex = client.post("/api/explain", json={"batch_id": b["id"], "image_id": animals[0]["image_id"]}).json()
    assert ex["status"] in ("indicative", "unreliable") and "not causal" in ex["disclaimer"]
    rv = client.post(f"/api/batches/{b['id']}/review", json={"image_id": animals[0]["image_id"], "label": "zebra"}).json()
    assert rv["human_label"] == "zebra"
    assert client.post(f"/api/batches/{b['id']}/review", json={"image_id": animals[0]["image_id"], "label": "dragon"}).status_code == 422
    assert client.delete(f"/api/batches/{b['id']}").status_code == 200


def test_upload_valid_and_invalid(client):
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), (120, 140, 90)).save(buf, "JPEG")
    r = client.post("/api/analyze", files=[("files", ("a.jpg", buf.getvalue(), "image/jpeg")), ("files", ("bad.jpg", b"notanimage", "image/jpeg"))])
    assert r.status_code == 200 and r.json()["n"] == 1 and r.json()["rejected"][0]["file"] == "bad.jpg"
    r = client.post("/api/analyze", files=[("files", ("bad.jpg", b"xx", "image/jpeg"))])
    assert r.status_code == 422


def test_config_validation_endpoint(client):
    assert client.put("/api/config", json={"abstain_threshold": 3}).status_code == 422
    ok = client.put("/api/config", json={"abstain_threshold": 0.6})
    assert ok.status_code == 200 and ok.json()["config"]["abstain_threshold"] == 0.6
    client.post("/api/config/reset")


def test_degraded_mode_and_recovery(client):
    client.post("/api/model/simulate-fault")
    assert client.get("/api/health").json()["status"] == "degraded"
    b = client.post("/api/sample", json={"species": "impala", "count": 1, "seed": 3}).json()
    assert all(r["status"] in ("review", "empty", "empty_review") for r in b["results"])
    r = client.post("/api/model/clear-fault").json()
    assert r["loaded"] and client.get("/api/health").json()["status"] == "ok"


def test_runs_reports_manifest(client):
    assert client.get("/api/runs/latest").json()["metric_guard"]["decision"] in ("PASS", "HOLD")
    assert isinstance(client.get("/api/runs/latest/failures").json(), list)
    assert client.post("/api/manifest/verify").json()["ok"]
    files = client.post("/api/reports").json()["files"]
    assert "cp1_evidence_report.md" in files
    assert client.get("/api/reports/cp1_evidence_report.md").status_code == 200
    assert client.get("/api/reports/..%2F..%2Fetc%2Fpasswd").status_code == 404
    assert client.get("/").status_code == 200
