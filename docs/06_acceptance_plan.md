# 06 · Acceptance plan & CP1 gate checklist

## Acceptance conditions
| AC | CP1 realisation |
|---|---|
| AC-1 Representative operation | Full pipeline on 200 acceptance frames; review-time model (manual 7.5 s, verify 2.0 s) |
| AC-2 Boundary/failure | NT-1..NT-5 + night/blur/occlusion slices (full campaign in CP2) |
| AC-3 Independent evidence | Unseen camera sites S06/S07 reserved before any tuning; rare & critical reported separately |
| AC-4 Frozen envelope | `bundle.json` pins config fingerprint, classifier checksum, detector, corpus SHA-256; resource profile recorded |

## KPI contract (baseline = this CP1 run; targets apply to CP2 O3)
| KPI | Measure | CP1 baseline | CP2 pass rule |
|---|---|---|---|
| KPI-1 | Recall on rare species | 46.4% [29.5, 64.2] | ≥ baseline + 3 pp |
| KPI-2 | Empty-frame filter accuracy | 97.0% [93.6, 98.6] | ≥ +3 pp, or within 1 pp with ≥20% resource gain |
| KPI-3 | Time saved / assisted s per image p95 | 64.1% / 7.5 s | p95 ≤ 0.80 × baseline |
| KPI-4 | Critical-scene silent failure rate | 0.0% [0, 4.7] (raw 42.9%) | ≤ 0.80 × baseline; no critical condition worse |
| KPI-5 | Cross-condition recall gap | 44.4 pp | ≤ 0.80 × baseline |
| KPI-6 | Latency p95 (worst condition) | ~37 ms (CPU, 4 cores) | p95 ≤ 0.80 × baseline |

Measurement: Wilson 95% intervals for proportions, bootstrap (200×) for mAP, ≥30 warmed trials per condition on a monotonic clock for latency.

## Gate checklist
**Gate 1 (problem/scope):** ☑ source-to-claim map ☑ requirements ☑ ADRs ☑ risk register ☑ capture/annotation/geometry checks ☑ reproduction evidence ☐ named stakeholder signature (open, R-10)

**Gate 2 (reference + vertical slice):** ☑ ≥2 approaches compared, documented trade-off ☑ mAP / per-class recall ☑ executable fixtures ☑ independent oracle ☑ unit tests ☑ resource profile ☑ failure log ☑ baselines for all KPIs ☑ integrated vertical slice (dashboard)
