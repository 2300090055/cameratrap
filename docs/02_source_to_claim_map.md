# 02 · Source-to-claim map

| # | Claim used in this project | Source | What the source establishes | What we verified ourselves |
|---|---|---|---|---|
| C1 | MegaDetector detects animals/people/vehicles in camera-trap images and is used to filter empty frames | MegaDetector repository (github.com/agentmorris/MegaDetector), Beery et al. 2019 "Efficient pipeline for camera trap image review" | Context + technology; output format (category 1=animal, normalised `[x,y,w,h]`) | Our detector interface emits the same format; adapter in `detector.py`; geometry contract tests |
| C2 | Public camera-trap datasets exist with COCO-Camera-Traps metadata, split by location | LILA BC (lila.science), e.g. Snapshot Serengeti, Caltech Camera Traps | Data availability, schema, licences (mostly CDLA-permissive) | Our fixture schema mirrors it; `scripts/ingest_lila.py` converts a real subset into the same manifest |
| C3 | Majority of camera-trap frames are empty | LILA dataset statistics; MegaDetector literature | Context only | Fixture corpus generated with 55% empty prior; measured 52% on acceptance split |
| C4 | Species distributions are long-tailed and rare species are poorly recognised | Long-tail literature (e.g. Beery et al. "Recognition in Terra Incognita", 2018) | Context | Reproduced: rare recall 46.4% vs macro 75.3% on unseen sites |
| C5 | Location-based splits are required to avoid leakage | Beery et al. 2018 | Method | Enforced by `dataset.validate` (site in >1 split = error) |
| C6 | Manual review cost per image | **No authoritative source** — assumption | — | Parameterised (`manual_seconds_per_image`=7.5, `verify_seconds_per_image`=2.0); must be confirmed by stakeholder |

Claims C3/C4 are **contextual**; the charter requires local reproduction, which is provided in `01_problem_charter_and_validation.md`.
