"""FastAPI backend: REST API + static dashboard. Run: `python -m camtrap serve` -> http://127.0.0.1:8000"""
from __future__ import annotations

import csv
import io
import json
import logging
import threading
import time
import traceback
import uuid
from collections import deque
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from . import __version__, dataset
from .classifier import SpeciesClassifier
from .config import (CONDITIONS, FIXTURE_DIR, FRONTEND_DIR, MODEL_DIR, RARE_SPECIES, REPORT_DIR, ROOT,
                     SPECIES, SPECIES_NAMES, UPLOAD_DIR, PipelineConfig, ensure_dirs)
from .detector import LightweightDetector, make_detector
from .experiment import latest_run, latest_run_dir, reproduce
from .explain import occlusion_map
from .negative_tests import metric_guard, run_all
from .pipeline import analyze_image, review_seconds
from .synth import SITES, single_sample

log = logging.getLogger("camtrap.api")
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_FILES = 200


class Service:
    """Holds the accepted model bundle, config, jobs, batches and telemetry."""

    def __init__(self):
        ensure_dirs()
        self.lock = threading.RLock()
        self.cfg = PipelineConfig()
        cfg_file = MODEL_DIR / "active_config.json"
        if cfg_file.exists():
            try:
                c = PipelineConfig.from_dict(json.loads(cfg_file.read_text()))
                if not c.validate():
                    self.cfg = c
            except Exception:
                log.warning("ignoring invalid active_config.json")
        self.detector = make_detector(self.cfg)
        self.classifier: SpeciesClassifier | None = None
        self.bundle: dict | None = None
        self.degraded: list[str] = []
        self.jobs: dict[str, dict] = {}
        self.batches: dict[str, dict] = {}
        self.telemetry = {"requests": 0, "errors": 0, "images_analyzed": 0, "started": time.time(),
                          "latency_ms": deque(maxlen=500), "events": deque(maxlen=200)}
        self.load_bundle()
        self._load_batches()

    # ---- model bundle / degraded mode / recovery ----
    def load_bundle(self) -> dict:
        with self.lock:
            self.degraded = [d for d in self.degraded if d not in ("no_model", "bundle_checksum")]
            try:
                bundle = json.loads((MODEL_DIR / "bundle.json").read_text())
                clf = SpeciesClassifier.load(MODEL_DIR / "reference.pkl")
                if clf.checksum() != bundle["checksum"]:
                    raise RuntimeError("checksum mismatch")
                self.classifier, self.bundle = clf, bundle
                self.event("info", f"loaded bundle {bundle['classifier']}@{bundle['checksum']}")
            except FileNotFoundError:
                self.classifier, self.bundle = None, None
                self.degraded.append("no_model")
                self.event("warn", "no trained bundle - detection-only degraded mode")
            except Exception as e:
                self.classifier = None
                self.degraded.append("bundle_checksum")
                self.event("error", f"bundle rejected: {e} - detection-only degraded mode")
            return {"loaded": self.classifier is not None, "bundle": self.bundle, "degraded": self.degraded}

    def event(self, level: str, msg: str):
        self.telemetry["events"].appendleft({"t": time.strftime("%H:%M:%S"), "level": level, "msg": msg})
        getattr(log, "warning" if level == "warn" else level, log.info)(msg)

    # ---- jobs ----
    def start_job(self, kind: str, fn) -> str:
        jid = uuid.uuid4().hex[:10]
        job = {"id": jid, "kind": kind, "status": "running", "progress": 0, "message": "starting", "started": time.time(), "result": None, "error": None}
        self.jobs[jid] = job

        def prog(p, m):
            job["progress"], job["message"] = int(p), m

        def run():
            try:
                job["result"] = fn(prog)
                job["status"], job["progress"] = "done", 100
                self.event("info", f"job {kind} finished")
            except Exception as e:
                job["status"], job["error"] = "failed", f"{type(e).__name__}: {e}"
                self.event("error", f"job {kind} failed: {e}")
                log.error(traceback.format_exc())
            job["finished"] = time.time()

        threading.Thread(target=run, daemon=True).start()
        return jid

    # ---- batches (persisted so a restart recovers them) ----
    def _load_batches(self):
        for p in sorted(UPLOAD_DIR.glob("*/batch.json")):
            try:
                b = json.loads(p.read_text())
                self.batches[b["id"]] = b
            except Exception:
                pass

    def save_batch(self, b: dict):
        d = UPLOAD_DIR / b["id"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "batch.json").write_text(json.dumps(b))
        self.batches[b["id"]] = b


svc: Service | None = None
app = FastAPI(title="CamTrap CP1 API", version=__version__,
              description="Camera-trap empty-frame filtering (O1) + species classifier reference (O2)")


def S() -> Service:
    global svc
    if svc is None:
        svc = Service()
    return svc


@app.middleware("http")
async def telemetry_mw(request: Request, call_next):
    t = time.perf_counter()
    s = S()
    s.telemetry["requests"] += 1
    try:
        resp = await call_next(request)
    except Exception as e:
        s.telemetry["errors"] += 1
        s.event("error", f"{request.url.path}: {e}")
        return JSONResponse({"detail": "internal error", "error": str(e)}, status_code=500)
    if resp.status_code >= 500:
        s.telemetry["errors"] += 1
    resp.headers["X-Response-Time-ms"] = f"{(time.perf_counter() - t) * 1e3:.1f}"
    return resp


# ---------------------------------------------------------------- health / config
@app.get("/api/health")
def health():
    s = S()
    run = latest_run()
    return {"status": "degraded" if s.degraded else "ok", "version": __version__, "degraded": s.degraded,
            "detector": s.detector.name, "classifier": f"{s.bundle['classifier']}@{s.bundle['checksum']}" if s.bundle else None,
            "config_fingerprint": s.cfg.fingerprint(), "latest_run": run["run_id"] if run else None,
            "fixtures": (FIXTURE_DIR / "annotations.json").exists(),
            "megadetector_available": s.detector.name.startswith("megadetector"),
            "uptime_s": round(time.time() - s.telemetry["started"], 1)}


@app.get("/api/catalog")
def catalog():
    return {"species": [{"name": x["name"], "rare": x["rare"], "pattern": x["pattern"]} for x in SPECIES],
            "rare": RARE_SPECIES, "conditions": CONDITIONS, "sites": {k: v[3] for k, v in SITES.items()}}


@app.get("/api/config")
def get_config():
    return {"config": S().cfg.to_dict(), "fingerprint": S().cfg.fingerprint(), "defaults": PipelineConfig().to_dict()}


@app.put("/api/config")
def put_config(body: dict):
    s = S()
    cfg = PipelineConfig.from_dict({**s.cfg.to_dict(), **body})
    errs = cfg.validate()
    if errs:
        raise HTTPException(422, detail=errs)
    with s.lock:
        detector_changed = cfg.detector_backend != s.cfg.detector_backend
        s.cfg = cfg
        if detector_changed:
            s.detector = make_detector(cfg)
        (MODEL_DIR / "active_config.json").write_text(json.dumps(cfg.to_dict(), indent=1))
    s.event("info", f"config updated -> {cfg.fingerprint()}")
    return get_config()


@app.post("/api/config/reset")
def reset_config():
    p = MODEL_DIR / "active_config.json"
    if p.exists():
        p.unlink()
    S().cfg = PipelineConfig()
    S().detector = make_detector(S().cfg)
    return get_config()


# ---------------------------------------------------------------- analysis
def _analyze_batch(images: list[tuple[str, Image.Image]], site: str | None, source: str, truth: dict | None = None) -> dict:
    s = S()
    bid = time.strftime("b%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    d = UPLOAD_DIR / bid
    d.mkdir(parents=True, exist_ok=True)
    bg = None
    if isinstance(s.detector, LightweightDetector) and len(images) >= 5:
        bg = s.detector.build_background([im for _, im in images])  # same camera batch -> background model
    results = []
    for name, im in images:
        iid = Path(name).stem[:60] or uuid.uuid4().hex[:6]
        base = iid
        k = 1
        while any(r["image_id"] == iid for r in results):
            iid = f"{base}_{k}"; k += 1
        im.save(d / f"{iid}.jpg", quality=92)
        try:
            r = analyze_image(im, iid, s.detector, s.classifier, s.cfg, bg)
        except Exception as e:
            r = {"image_id": iid, "error": str(e), "status": "review", "flags": ["error"], "detections": [],
                 "is_animal": None, "top_species": None, "top_species_conf": 0, "latency_ms": {"total": 0},
                 "quality": {}, "status_help": "Processing error - routed to manual review"}
            s.event("error", f"analyze {iid}: {e}")
        if s.classifier is None and r.get("is_animal"):
            r["status"], r["status_help"] = "review", "Detection-only degraded mode - no species model"
            r["flags"] = sorted(set(r["flags"]) | {"degraded_no_model"})
        if truth and iid in truth:
            r["truth"] = truth[iid]
        r["image_url"] = f"/api/batches/{bid}/image/{iid}"
        results.append(r)
        s.telemetry["latency_ms"].append(r["latency_ms"]["total"])
    s.telemetry["images_analyzed"] += len(results)
    batch = {"id": bid, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": source, "site": site,
             "background_model": bg is not None, "n": len(results), "results": results,
             "time_saved": review_seconds(results, s.cfg), "config": s.cfg.fingerprint(),
             "summary": _batch_summary(results)}
    s.save_batch(batch)
    s.event("info", f"batch {bid}: {len(results)} images analysed ({source})")
    return batch


def _batch_summary(results):
    sp = {}
    for r in results:
        for d in r["detections"]:
            if d.get("species"):
                sp[d["species"]] = sp.get(d["species"], 0) + 1
    st = {}
    for r in results:
        st[r["status"]] = st.get(r["status"], 0) + 1
    return {"species_counts": sp, "status_counts": st,
            "flags": {f: sum(1 for r in results if f in r["flags"]) for f in ("night", "blur", "occlusion", "geometry")}}


@app.post("/api/analyze")
async def analyze(files: list[UploadFile] = File(...), site: str | None = Form(None)):
    if not files:
        raise HTTPException(400, "no files")
    if len(files) > MAX_FILES:
        raise HTTPException(413, f"max {MAX_FILES} files per batch")
    imgs, rejected = [], []
    for f in files:
        data = await f.read()
        if len(data) > MAX_UPLOAD_BYTES:
            rejected.append({"file": f.filename, "reason": "file too large"}); continue
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
            im = im.convert("RGB")
            if max(im.size) > 1600:  # resolution envelope
                im.thumbnail((1600, 1600))
            imgs.append((f.filename or "upload.jpg", im))
        except (UnidentifiedImageError, OSError):
            rejected.append({"file": f.filename, "reason": "not a decodable image"})
    if not imgs:
        raise HTTPException(422, detail={"message": "no valid images", "rejected": rejected})
    b = _analyze_batch(imgs, site, "upload")
    b["rejected"] = rejected
    return b


class SampleReq(BaseModel):
    species: str | None = "zebra"
    condition: str = "day"
    site: str = "S06"
    count: int = 1
    seed: int | None = None


@app.post("/api/sample")
def sample(req: SampleReq):
    if req.species and req.species not in SPECIES_NAMES:
        raise HTTPException(422, f"unknown species {req.species}")
    if req.condition not in CONDITIONS or req.site not in SITES:
        raise HTTPException(422, "invalid condition or site")
    n = max(1, min(req.count, 24))
    seed0 = req.seed if req.seed is not None else int(time.time() * 1000) % 100000
    imgs, truth = [], {}
    # 8 empty frames from the same camera so the static-camera background model can be built
    ref_cond = "night" if req.condition == "night" else "day"
    for k in range(8):
        im, _ = single_sample(None, ref_cond, req.site, seed=seed0 + 1000 + k)
        imgs.append((f"empty_ref_{k}", im)); truth[f"empty_ref_{k}"] = None
    for k in range(n):
        im, _ = single_sample(req.species, req.condition, req.site, seed=seed0 + k)
        name = f"sample_{req.species or 'empty'}_{req.condition}_{k}"
        imgs.append((name, im)); truth[name] = req.species
    return _analyze_batch(imgs, req.site, f"synthetic sample ({req.species or 'empty'}, {req.condition}, {req.site})", truth)


class FixtureReq(BaseModel):
    site: str = "S06"
    limit: int = 40


@app.post("/api/fixtures/analyze")
def analyze_fixture_site(req: FixtureReq):
    if not (FIXTURE_DIR / "annotations.json").exists():
        raise HTTPException(409, "fixtures not generated - run the reference reproduction first")
    meta = dataset.load(FIXTURE_DIR)
    ims = [im for im in meta["images"] if im["location"] == req.site]
    if not ims:
        raise HTTPException(404, f"no fixtures for site {req.site}")
    truth = {}
    for a in meta["annotations"]:
        truth.setdefault(a["image_id"], a["category"])
    sel = ims[: max(5, min(req.limit, 100))]
    images = [(im["id"], Image.open(FIXTURE_DIR / im["file_name"]).convert("RGB")) for im in sel]
    # background model from *all* frames of this camera (label-free)
    b = _analyze_batch(images, req.site, f"fixture site {req.site}", {im["id"]: truth.get(im["id"]) for im in sel})
    return b


@app.get("/api/batches")
def list_batches():
    return [{k: b[k] for k in ("id", "created", "source", "n", "summary", "time_saved")} for b in
            sorted(S().batches.values(), key=lambda b: b["created"], reverse=True)]


@app.get("/api/batches/{bid}")
def get_batch(bid: str):
    b = S().batches.get(bid)
    if not b:
        raise HTTPException(404, "batch not found")
    return b


@app.delete("/api/batches/{bid}")
def delete_batch(bid: str):
    s = S()
    if bid not in s.batches:
        raise HTTPException(404, "batch not found")
    import shutil
    shutil.rmtree(UPLOAD_DIR / bid, ignore_errors=True)
    del s.batches[bid]
    return {"deleted": bid}


@app.get("/api/batches/{bid}/image/{iid}")
def batch_image(bid: str, iid: str):
    p = (UPLOAD_DIR / bid / f"{iid}.jpg").resolve()
    if not str(p).startswith(str(UPLOAD_DIR.resolve())) or not p.exists():
        raise HTTPException(404, "image not found")
    return FileResponse(p, media_type="image/jpeg")


@app.get("/api/batches/{bid}/export")
def export_batch(bid: str, fmt: str = "csv"):
    b = get_batch(bid)
    if fmt == "json":
        return Response(json.dumps(b, indent=1), media_type="application/json",
                        headers={"Content-Disposition": f'attachment; filename="{bid}.json"'})
    if fmt == "megadetector":  # MegaDetector batch-output format (interoperable with Timelapse / postprocessing)
        out = {"info": {"format_version": "1.4", "detector": b["results"][0]["versions"]["detector"] if b["results"] else None,
                        "classifier": S().bundle["classifier"] if S().bundle else None},
               "detection_categories": {"1": "animal", "2": "person", "3": "vehicle"},
               "classification_categories": {str(i): n for i, n in enumerate(SPECIES_NAMES)},
               "images": [{"file": f"{r['image_id']}.jpg", "max_detection_conf": max([d["conf"] for d in r["detections"]], default=0.0),
                           "detections": [{"category": d["category"], "conf": d["conf"], "bbox": d["bbox"],
                                           **({"classifications": [[str(SPECIES_NAMES.index(t["species"])), t["p"]] for t in d["top3"]]} if d.get("top3") else {})}
                                          for d in r["detections"]]} for r in b["results"]]}
        return Response(json.dumps(out, indent=1), media_type="application/json",
                        headers={"Content-Disposition": f'attachment; filename="{bid}_megadetector.json"'})
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["image_id", "status", "is_animal", "top_species", "confidence", "n_detections", "flags", "abstain_reasons", "truth", "latency_ms"])
    for r in b["results"]:
        w.writerow([r["image_id"], r["status"], r["is_animal"], r["top_species"], r["top_species_conf"], len(r["detections"]),
                    ";".join(r["flags"]), ";".join(filter(None, (d.get("abstain_reason") for d in r["detections"]))),
                    r.get("truth", ""), r["latency_ms"]["total"]])
    return Response(buf.getvalue(), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{bid}.csv"'})


class ReviewReq(BaseModel):
    image_id: str
    label: str | None
    reviewer: str = "ranger"


@app.post("/api/batches/{bid}/review")
def review(bid: str, req: ReviewReq):
    """Human-in-the-loop decision on an abstained / degraded frame (retained as evidence)."""
    s = S()
    b = get_batch(bid)
    for r in b["results"]:
        if r["image_id"] == req.image_id:
            if req.label is not None and req.label not in SPECIES_NAMES + ["empty", "unknown"]:
                raise HTTPException(422, "invalid label")
            r["human_label"] = req.label
            r["reviewed_by"] = req.reviewer
            r["reviewed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            s.save_batch(b)
            return r
    raise HTTPException(404, "image not in batch")


class ExplainReq(BaseModel):
    batch_id: str
    image_id: str
    det_index: int = 0


@app.post("/api/explain")
def explain(req: ExplainReq):
    s = S()
    if s.classifier is None:
        raise HTTPException(409, "no species model loaded (degraded mode)")
    b = get_batch(req.batch_id)
    r = next((x for x in b["results"] if x["image_id"] == req.image_id), None)
    if not r or req.det_index >= len(r["detections"]):
        raise HTTPException(404, "detection not found")
    im = Image.open(UPLOAD_DIR / req.batch_id / f"{req.image_id}.jpg")
    det = r["detections"][req.det_index]
    return occlusion_map(im, det["bbox"], s.classifier, det.get("species"))


# ---------------------------------------------------------------- reference run / evaluation evidence
@app.post("/api/reproduce")
def start_reproduce(body: dict | None = None):
    s = S()
    if any(j["kind"] == "reproduce" and j["status"] == "running" for j in s.jobs.values()):
        raise HTTPException(409, "a reproduction run is already in progress")
    trials = int((body or {}).get("trials", 30))

    def fn(prog):
        r = reproduce(s.cfg, progress=prog, latency_trials=max(30, trials))
        s.load_bundle()
        return {"run_id": r["run_id"], "selected": r["selection"]["selected"], "kpi_baseline": r["kpi_baseline"]}
    return {"job_id": s.start_job("reproduce", fn)}


@app.get("/api/jobs/{jid}")
def job(jid: str):
    j = S().jobs.get(jid)
    if not j:
        raise HTTPException(404, "job not found")
    return j


@app.get("/api/jobs")
def jobs():
    return sorted(S().jobs.values(), key=lambda j: -j["started"])[:20]


@app.get("/api/runs/latest")
def run_latest():
    r = latest_run()
    if not r:
        raise HTTPException(404, "no reference run yet")
    r = dict(r)
    r["metric_guard"] = metric_guard(r["metrics"])
    return r


@app.get("/api/runs/latest/failures")
def run_failures():
    d = latest_run_dir()
    if not d or not (d / "failure_log.json").exists():
        raise HTTPException(404, "no failure log yet")
    return json.loads((d / "failure_log.json").read_text())


@app.get("/api/runs/latest/results")
def run_results(condition: str | None = None, status: str | None = None, limit: int = 200):
    d = latest_run_dir()
    if not d:
        raise HTTPException(404, "no run")
    rs = json.loads((d / "results_test.json").read_text())
    if condition:
        rs = [r for r in rs if r["condition"] == condition]
    if status:
        rs = [r for r in rs if r["status"] == status]
    return rs[:limit]


@app.get("/api/fixtures/image/{iid}")
def fixture_image(iid: str):
    if "/" in iid or ".." in iid:
        raise HTTPException(400, "bad id")
    p = FIXTURE_DIR / "images" / f"{iid}.jpg"
    if not p.exists():
        raise HTTPException(404, "fixture not found")
    return FileResponse(p, media_type="image/jpeg")


@app.get("/api/manifest")
def manifest(split: str | None = None, limit: int = 500):
    p = FIXTURE_DIR / "manifest.json"
    if not p.exists():
        raise HTTPException(404, "manifest not generated yet - run the reference reproduction")
    m = json.loads(p.read_text())
    items = [i for i in m["items"] if not split or i["split"] == split]
    return {**{k: v for k, v in m.items() if k != "items"}, "n_items": len(m["items"]), "items": items[:limit]}


@app.post("/api/manifest/verify")
def manifest_verify():
    p = FIXTURE_DIR / "manifest.json"
    if not p.exists():
        raise HTTPException(404, "manifest not generated yet")
    return dataset.verify_manifest(json.loads(p.read_text()), FIXTURE_DIR)


@app.get("/api/dataset/validate")
def dataset_validate():
    if not (FIXTURE_DIR / "annotations.json").exists():
        raise HTTPException(404, "no fixtures")
    return dataset.validate(dataset.load(FIXTURE_DIR), FIXTURE_DIR)


@app.post("/api/negative-tests")
def start_nt():
    s = S()
    if s.classifier is None:
        raise HTTPException(409, "train the reference first (no accepted bundle)")
    return {"job_id": s.start_job("negative-tests", lambda prog: run_all(prog))}


@app.get("/api/negative-tests/latest")
def nt_latest():
    p = REPORT_DIR / "negative_tests.json"
    if not p.exists():
        raise HTTPException(404, "negative tests not run yet")
    return json.loads(p.read_text())


@app.post("/api/model/restore")
def restore():
    """Recovery procedure: reload the accepted bundle and verify its checksum."""
    t = time.perf_counter()
    r = S().load_bundle()
    r["recovery_seconds"] = round(time.perf_counter() - t, 3)
    return r


@app.post("/api/model/simulate-fault")
def simulate_fault():
    """Operator drill: drop the in-memory model to exercise degraded mode, then use /api/model/restore."""
    s = S()
    with s.lock:
        s.classifier = None
        if "simulated_fault" not in s.degraded:
            s.degraded.append("simulated_fault")
    s.event("warn", "simulated model fault - detection-only degraded mode")
    return {"degraded": s.degraded}


@app.post("/api/model/clear-fault")
def clear_fault():
    s = S()
    s.degraded = [d for d in s.degraded if d != "simulated_fault"]
    return restore()


# ---------------------------------------------------------------- reports / docs / telemetry
@app.post("/api/reports")
def make_reports():
    from .reports import write_all
    try:
        return write_all()
    except RuntimeError as e:
        raise HTTPException(409, str(e))


@app.get("/api/reports")
def list_reports():
    return [{"name": p.name, "bytes": p.stat().st_size, "modified": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(p.stat().st_mtime))}
            for p in sorted(REPORT_DIR.glob("*")) if p.is_file()]


@app.get("/api/reports/{name}")
def get_report(name: str, inline: bool = False):
    p = (REPORT_DIR / name).resolve()
    if not str(p).startswith(str(REPORT_DIR.resolve())) or not p.exists():
        raise HTTPException(404, "report not found")
    if inline:
        return FileResponse(p)
    return FileResponse(p, filename=name)


DOCS_DIR = ROOT / "docs"


@app.get("/api/docs-list")
def docs_list():
    return [{"name": p.name, "title": (p.read_text().splitlines() or [p.stem])[0].lstrip("# ").strip()} for p in sorted(DOCS_DIR.glob("*.md"))]


@app.get("/api/docs-file/{name}")
def docs_file(name: str):
    p = (DOCS_DIR / name).resolve()
    if not str(p).startswith(str(DOCS_DIR.resolve())) or not p.exists():
        raise HTTPException(404, "doc not found")
    return PlainTextResponse(p.read_text())


@app.get("/api/telemetry")
def telemetry():
    t = S().telemetry
    lat = sorted(t["latency_ms"])
    pct = lambda q: round(lat[min(len(lat) - 1, int(q * len(lat)))], 2) if lat else None
    return {"requests": t["requests"], "errors": t["errors"], "images_analyzed": t["images_analyzed"],
            "uptime_s": round(time.time() - t["started"], 1), "latency_ms": {"p50": pct(0.5), "p95": pct(0.95), "p99": pct(0.99), "n": len(lat)},
            "events": list(t["events"])[:50]}


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
