# CP1 Evidence Report — Camera-Trap Species Detection
Run `run-20261126-140457` · created 2026-11-26T14:05:27 · classifier `linear_probe@1c9e27a98f8bcb3e` · detector `lightweight-bgsub-v1` · config `d7eec1a4c912`

**Metric guard (NT-3): HOLD** — HOLD if (top1 - rare_recall) > 25.0 pp or rare_recall < 30.0%
- aggregate top-1 78.12% exceeds rare recall 46.43% by > 25.0 pp

## KPI baseline (O2 reference, AC-3 unseen sites S06/S07)

| KPI | Value |
|---|---|
| KPI-1 recall on rare species (%) | 46.43% [29.53, 64.19] (k=13, n=28) |
| KPI-2 empty-frame filter accuracy (%) | 97.0% [93.61, 98.62] (k=194, n=200) |
| KPI-3 time saved (% of manual review) | 64.07 |
| KPI-3 assisted human seconds / image p95 | 7.5 |
| KPI-4 critical-scene failure rate (%) | 0.0% [0, 4.69] (k=0, n=78) |
| KPI-5 cross-condition performance gap (%) | 44.44 |
| KPI-6 inference latency p95 (ms, worst condition) | 36.66 |
| mAP (%) | 85.34 |
| macro recall (%) | 75.3 |

## O2 reference approaches (selection on validation site S05)

| Approach | val top-1 | val macro recall | val rare recall | train s | infer ms/crop | size KB |
|---|---|---|---|---|---|---|
| linear_probe ✅ | 91.23 | 87.36 | 72.22 | 0.04 | 0.2255 | 13.0 |
| mlp_finetune | 87.72 | 83.47 | 65.56 | 0.231 | 0.3148 | 578.9 |

Rule: max val macro-recall; within 1.0 pt -> lower latency

## Per-class results (test)

| Species | rare | support | recall (95% CI) | precision | AP |
|---|---|---|---|---|---|
| elephant |  | 9 | 77.78% [45.26, 93.68] (k=7, n=9) | 100.0 | 0.8993 |
| giraffe |  | 6 | 100.0% [60.97, 100.0] (k=6, n=6) | 100.0 | 1.0 |
| impala |  | 24 | 83.33% [64.15, 93.32] (k=20, n=24) | 76.92 | 0.895 |
| leopard | yes | 8 | 62.5% [30.57, 86.32] (k=5, n=8) | 55.56 | 0.6086 |
| pangolin | yes | 9 | 33.33% [12.06, 64.58] (k=3, n=9) | 100.0 | 0.8252 |
| warthog |  | 15 | 100.0% [79.61, 100] (k=15, n=15) | 78.95 | 0.9889 |
| wild_dog | yes | 11 | 45.45% [21.27, 71.99] (k=5, n=11) | 83.33 | 0.6102 |
| zebra |  | 14 | 100.0% [78.47, 100] (k=14, n=14) | 100.0 | 1.0 |

mAP 85.34% (bootstrap 95% CI [79.43, 90.94]) · top-1 78.12% [68.86, 85.22] (k=75, n=96)

## Condition slices

| Condition | images | empty-filter acc | species recall | silent errors |
|---|---|---|---|---|
| blur | 14 | 100.0% [78.47, 100] (k=14, n=14) | 50.0% [21.52, 78.48] (k=4, n=8) | 0 |
| day | 122 | 100.0% [96.95, 100.0] (k=122, n=122) | 94.44% [84.89, 98.09] (k=51, n=54) | 0 |
| night | 50 | 88.0% [76.19, 94.38] (k=44, n=50) | 50.0% [29.93, 70.07] (k=10, n=20) | 0 |
| occlusion | 14 | 100.0% [78.47, 100] (k=14, n=14) | 71.43% [45.35, 88.28] (k=10, n=14) | 0 |

## Empty-frame filter (O1)

- Accuracy: 97.0% [93.61, 98.62] (k=194, n=200)
- Confusion: {'tp': 90, 'fp': 0, 'fn': 6, 'tn': 104}
- Animal recall: 93.75% [87.03, 97.1] (k=90, n=96)
- Detector AP@0.5: 0.859

## Operational safety

- silent error rate: 0.0% [0, 1.88] (k=0, n=200)
- critical scene failure rate: 0.0% [0, 4.69] (k=0, n=78)
- critical scene raw error rate: 42.86% [29.12, 57.79] (k=18, n=42)
- abstention rate: 52.08% [42.2, 61.8] (k=50, n=96)
- auto label precision: 100.0% [91.24, 100] (k=40, n=40)

## Manual-review time (AC-1)

- Baseline 1500.0 s → assisted 539.0 s for 200 images: **64.07% saved**
- Status counts: {'empty': 68, 'empty_review': 42, 'auto': 40, 'review': 50}
- Assumptions: {'manual_seconds_per_image': 7.5, 'verify_seconds_per_image': 2.0}

## Latency (KPI-6, warmed, monotonic clock)

| Condition | p50 | p95 | p99 | n |
|---|---|---|---|---|
| day | 25.101 | 35.322 | 37.508 | 30 |
| night | 23.355 | 32.566 | 34.743 | 30 |
| blur | 29.436 | 31.335 | 31.738 | 30 |
| occlusion | 27.239 | 36.656 | 37.533 | 30 |

## Resource profile (AC-4 envelope)

- wall_seconds_total: 29.44
- peak_rss_mb: 649.6
- cpu: x86_64
- cpu_count: 4
- gpu: none (CPU envelope)
- python: 3.13.18
- platform: Linux-6.18.44-fc-v880-x86_64-with-glibc2.39
- libs: {'numpy': '2.5.3', 'scikit-learn': '1.9.1', 'scipy': '1.18.1', 'pillow': '13.0.0'}
- detector: lightweight-bgsub-v1
- classifier: linear_probe@1c9e27a98f8bcb3e
- model_kb: 13.0
- train_seconds: 0.04
- images_processed: 700

## Independent oracle

- Agrees with metrics module: **True**

## Negative tests (5/5 passed)

| ID | Title | Result | Observed | Recovery s |
|---|---|---|---|---|
| NT-1 | Extreme long-tail / rare & novel species | PASS | 42 fixtures, 42 routed to review, 0 silent errors | 1.529 |
| NT-2 | Night / blur / occlusion | PASS | 24 fixtures; 0 silent errors; 0 night/blur frames not flagged | 0.966 |
| NT-3 | Metric choice hides rare-class recall | PASS | top-1=83.33% but rare recall=0.0% -> guard=HOLD | 0.864 |
| NT-4 | Visual explanations off-object or treated as causal | PASS | animal: unreliable (on-object 0.405); background: unreliable (on-object 0.48) | 0.339 |
| NT-5 | Inconsistent geometry / annotation transforms | PASS | rejected 7/7; max round-trip 0.500px; dataset gate ok=False | 0.013 |

## Limitations

- Evidence corpus is synthetic (LILA-style schema); real-data figures require running `scripts/ingest_lila.py` on a LILA BC subset.
- Lightweight CPU detector used unless MegaDetector is installed; night (IR) frames remain the weakest condition.
- Rare-species recall is the open problem handed to CP2 (O3).