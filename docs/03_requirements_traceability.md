# 03 · Requirements & traceability (CP1 subset)

| Req | Statement (abridged) | CP1 implementation | Verification |
|---|---|---|---|
| FR-1 | Ingest dataset; validate version, provenance, schema, quality gates | `dataset.validate`, `dataset.build_manifest` (SHA-256 per file, split, licence, custodian, used-by) | `tests/test_dataset.py`; Evidence page → Verify / Validate |
| FR-2 | One-command reference with independent oracle | `python -m camtrap reproduce`; `oracle.py` (no shared code with `metrics.py`), run aborts on disagreement | `tests/test_pipeline_e2e.py::test_reproduce_and_oracle` |
| FR-3 | Long-tail subsystem | **CP2** — baseline frozen in `baseline_cp1.json` | — |
| FR-4..6 | Counts / trends / hotspots | **CP2** (batch species counts already exposed in API) | — |
| FR-7 | Complete demonstrable result | CP1 vertical slice: upload → filter → classify → decide → review → export | Playwright click-through (`scripts/e2e_ui.js`) |
| FR-8 | NT-1 condition detected, safe response, recovery evidence | OOD gate + rare-confirmation policy; `negative_tests.nt1` with bundle restore | `tests/test_negative.py` |
| NFR-1 | KPIs under AC-1/AC-4 incl. tails | p50/p95/p99 latency, 30 warmed trials/condition, Wilson CIs | Reference page; report |
| NFR-2 | Pass all negative tests; no critical failure hidden by average | NT-1..NT-5; metric guard; silent-error accounting | `tests/test_negative.py` |
| NFR-3 | Capture/geometry/annotation consistency machine-checkable | `geometry.py` contract, round-trip ≤1 px, dataset gate | `tests/test_geometry.py` |
| NFR-4 | Rare/critical reported separately | per-class, rare recall, condition slices, rare-by-condition | report sections |
| NFR-5 | Version control, tests, documented interfaces, config validation, clean build | `PipelineConfig.validate`, OpenAPI at `/docs`, pytest suite, pinned `requirements.txt` | `pytest` |
| NFR-6 | Logs, health, degraded mode, recovery | `/api/health`, `/api/telemetry`, detection-only degraded mode, `/api/model/restore` | Assurance page drill; `tests/test_api.py` |
