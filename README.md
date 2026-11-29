# CamTrap Sentinel — Camera-Trap Species Detection for Wildlife Conservation (Capstone I / CP1)

Full-stack CP1 deliverable for the charter **"Camera-Trap Species Detection for Wildlife Conservation"**, covering:

- **O1** — empty-frame filter (MegaDetector adapter + CPU fallback) and a classification baseline, plus problem-validation artefacts (Gate 1).
- **O2** — a species classifier trained on crops of *detected* animals: two reference approaches compared, one selected by a documented rule, measured with mAP, per-class recall, rare-species recall, empty-frame accuracy, time saved, critical-scene failure rate, cross-condition gap and latency. Ships with fixtures, an independent oracle, unit tests, a resource profile, a failure log and the negative-test campaign NT-1…NT-5 (Gate 2).

O3 (long-tail augmentation/resampling), O4 (ranger analytics dashboard) and O5 (independent acceptance) are CP2 work. The frozen CP1 baseline they must beat is in `data/models/baseline_cp1.json`.

## Quick start

```bash
# Linux / macOS
./run.sh                    # creates .venv, installs deps, serves http://127.0.0.1:8000
# Windows
run.bat
```

Manual steps:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd backend
python -m camtrap reproduce        # FR-2 one-command reference (~40 s CPU)
python -m camtrap negative-tests   # NT-1..NT-5 with recovery evidence
python -m camtrap report           # Markdown/HTML/CSV evidence pack -> data/reports/
python -m camtrap serve            # API + dashboard on http://127.0.0.1:8000  (OpenAPI: /docs)
```

Tests (isolated temp data dir, ~30 s):

```bash
python -m pytest -q tests          # 35 tests: geometry, metrics + oracle, dataset gates, detector, e2e reproduce, NT, API
```

The package already contains a complete reference run (`data/`), so `serve` works immediately. Delete `data/` to rebuild everything from scratch.

## What the dashboard does

| Page | Working functions |
|---|---|
| **Overview** | KPI-1…KPI-6 cards with 95% CIs, metric-guard banner (PASS/HOLD), per-class recall chart, review-workload chart, condition slices, live activity log, "Run reference reproduction" with progress bar |
| **Analyze images** | Drag-and-drop upload (≥5 frames from one camera builds its background model), synthetic controlled sample generator (species × condition × site), fixture-camera runner with ground truth, gallery with boxes and status filters, detail view with top-3 probabilities, OOD score, quality envelope, occlusion-sensitivity explanation heat-map, human review (saved as evidence), CSV / JSON / MegaDetector-format export, batch history and delete |
| **O2 reference & metrics** | Approach comparison (validation site), both approaches on unseen sites, per-class AP + recall, confusion matrix, empty-filter confusion + detector AP@0.5, latency p50/p95/p99 per condition, rare recall by condition |
| **Assurance & failures** | Run NT-1…NT-5, degraded-mode drill (simulate model fault → detection-only mode → restore checksum-verified bundle), operational safety metrics, filterable failure log with thumbnails |
| **Evidence & manifest** | Manifest provenance, SHA-256 verification, corpus quality gates, item table by split, CP1 documents viewer |
| **Reports** | Generate and download the evidence pack, frozen KPI baseline with CP2 pass rules, resource profile |
| **Settings & telemetry** | Validated configuration form (fingerprinted), reset, request/latency/error telemetry, health JSON, OpenAPI link |

## Architecture

```
backend/camtrap/
  config.py          validated, fingerprinted PipelineConfig; species catalogue (rare = long tail)
  synth.py           deterministic LILA-style fixture generator (7 camera sites, night/blur/occlusion)
  dataset.py         FR-1 ingest gates, leakage check, evidence manifest (SHA-256, provenance, used-by)
  geometry.py        single bbox contract (NT-5): validation, conversions, round-trip <= 1 px
  quality.py         scene envelope: night (IR), blur, crop occlusion
  detector.py        O1: MegaDetectorBackend | LightweightDetector (per-camera background model)
  features.py        crop embedding (frozen-backbone stand-in for CPU)
  classifier.py      O2: linear_probe | mlp_finetune, OOD gate, parameter checksum
  pipeline.py        image -> quality -> detect -> crop -> classify -> abstain/decide; review-time model
  metrics.py         mAP (+bootstrap CI), per-class/rare recall (Wilson CI), slices, silent errors, AP@0.5
  oracle.py          independent re-computation of headline metrics (shares no code with metrics.py)
  experiment.py      one-command reproduction, selection rule, latency trials, failure log, baseline
  explain.py         occlusion-sensitivity with on-object fraction + non-causal disclaimer (NT-4)
  negative_tests.py  NT-1..NT-5 + recovery (restore bundle, verify checksum, rerun scene class)
  reports.py         Markdown / HTML / CSV evidence pack
  api.py             FastAPI: REST + static frontend, jobs, batches, telemetry, degraded mode
frontend/            index.html · styles.css · app.js (vanilla JS, no build step, light/dark, responsive)
docs/                01-07 CP1 charter artefacts (problem validation, source-to-claim, requirements, ADRs, risks, acceptance plan, checks)
scripts/             ingest_lila.py (real LILA BC subset), train_torch.py (EfficientNet-B0 GPU path), e2e_ui.js (Playwright click-through)
tests/               pytest suite
data/                fixtures, model bundle, runs, reports (regenerable)
```

Decision statuses: `empty` (filtered, no review), `empty_review` (probably empty but outside the validated envelope, quick check), `auto` (high-confidence label, human verifies), `review` (abstained or degraded, full manual review).

## Shipped reference results (synthetic fixtures, unseen sites S06/S07, CPU)

| KPI | CP1 baseline |
|---|---|
| KPI-1 recall on rare species | 46.4% (95% CI 29.5–64.2) |
| KPI-2 empty-frame filter accuracy | 97.0% (93.6–98.6) |
| KPI-3 manual-review time saved | 64.1% (1,500 s → 539 s for 200 frames) |
| KPI-4 critical-scene silent failure rate | 0.0% (0–4.7); raw error before abstention 42.9% |
| KPI-5 cross-condition recall gap | 44.4 pp |
| KPI-6 latency p95, worst condition | ~37 ms on 4 CPU cores |
| Species mAP / macro recall | 85.3% / 75.3% |
| Negative tests | 5 / 5 pass |

The metric guard reports **HOLD** because top-1 (78.1%) exceeds rare recall (46.4%) by more than 25 pp. That is the intended result: it shows the long-tail gap CP2 must close.

## Using real data and MegaDetector

1. `pip install -r requirements-gpu.txt` (torch, torchvision, `megadetector`). With `detector_backend=auto`, MegaDetector v5a is used automatically when it loads.
2. Build a LILA BC subset: `python scripts/ingest_lila.py --coco <coco.json> --images <dir> --out data_lila/fixtures --species zebra,impala,... --test-locations ... --val-locations ...` (species must exist in `config.SPECIES` or be added there).
3. `CAMTRAP_DATA=data_lila python -m camtrap reproduce`.
4. Optional approach C: `python scripts/train_torch.py --epochs 10`.

## Limitations (honest scope)

- The shipped evidence uses a **synthetic** LILA-style corpus so the build runs offline on CPU. Real-world numbers need step 2 above (risk R-01).
- The CPU fallback detector is weaker on IR night frames. Misses are routed to `empty_review`, never silently discarded.
- The manual-review timings (7.5 s / 2.0 s per image) are assumptions that a stakeholder must confirm (R-09). A named stakeholder sign-off is still open for Gate 1 (R-10).
