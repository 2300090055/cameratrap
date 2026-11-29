# 04 · Architecture & architecture decision records

## Component view
```
 images ─► quality gate ─► O1 detector ─► crop (geometry contract) ─► crop embedding ─► O2 classifier ─► decision policy ─► status
           (night/blur)    MegaDetector │ lightweight bg-sub           (frozen backbone)    + OOD gate        (auto/review/empty/empty_review)
                                        └─ per-camera background model (label-free median, per illumination mode)
 results ─► metrics (Wilson CIs) ◄─► independent oracle ─► KPI baseline / failure log / reports ─► dashboard (FastAPI + vanilla JS)
```
Interfaces: detector `detect(PIL.Image, background) -> [Detection{category, conf, bbox(xywh-norm)}]`; classifier `predict_proba(X) -> [n, classes]`, `ood_score(X)`; pipeline record schema documented in `GET /docs` (OpenAPI).

## ADR-001 Detector backend: MegaDetector with CPU fallback
- **Context:** MegaDetector v5 (YOLOv5, PyTorch) is the reference empty-frame filter but needs ~280 MB weights and ideally a GPU; CP1 must rebuild in a clean CPU environment.
- **Decision:** `detector_backend=auto` loads MegaDetector via the `megadetector` package when installed; otherwise a lightweight static-camera background-subtraction detector (per-camera, per-illumination-mode median background, defocus matching). Both emit the MegaDetector output format.
- **Consequences:** Identical downstream code and evidence format; the fallback is weaker at night (6 missed animals, all night, all routed to `empty_review`). AC-4 requires that CP2 comparisons use the **same** backend recorded in `bundle.json`.

## ADR-002 O2 reference approach selection
- **Options:** (A) `linear_probe` — multinomial logistic regression on a frozen crop embedding; (B) `mlp_finetune` — 2-layer MLP head fine-tuned on the embedding; (C) `torch_efficientnet` — EfficientNet-B0 fine-tune (`scripts/train_torch.py`, GPU path).
- **Rule:** maximise validation-site (S05) macro recall; if within 1.0 pt, prefer lower inference latency. Test sites S06/S07 never used for selection.
- **Result (shipped run):** A 87.4 vs B 83.5 val macro recall → **A selected** (also 45× smaller). On test sites A also leads (mAP 85.3 vs 81.5).

## ADR-003 Abstention & safe-response policy
Abstain (→ human review) when: OOD score > 1 (unknown animal), top-1 < 0.55, rare top-1 (always confirmed in CP1), rare species in top-3 with p ≥ 0.10 (tightened from 0.25 after NT-1 found a wild dog auto-labelled as impala in a smaller-corpus test run), crop occlusion > 22%, frame outside quality envelope. Empty predictions outside the envelope become `empty_review`. Trade-off: abstention rate 52% of animal frames but **0 silent errors** on the acceptance partition.

## ADR-004 Synthetic LILA-style fixtures for CP1
Deterministic generator with known ground truth acts as the independent oracle and keeps the build offline. Real data path: `scripts/ingest_lila.py` → same manifest schema. Risk R-01 tracks the sim-to-real gap.
