# 05 · Risk register

| ID | Risk | Likelihood | Impact | Mitigation in CP1 | Owner | Status |
|---|---|---|---|---|---|---|
| R-01 | Synthetic fixtures overstate real-world performance (sim-to-real gap) | High | High | Same schema as LILA; ingest script; all claims labelled synthetic; CP2 must re-baseline on a LILA subset | Evidence lead | Open |
| R-02 | Night/IR frames: missed animals | High | High | Separate IR background model; misses routed to `empty_review`, never discarded | Vision lead | Mitigated (residual: night empty-filter accuracy 88%) |
| R-03 | Rare species misclassified silently | High | Critical | Rare-confirmation policy, top-3 rare guard, OOD gate; NT-1 | Validation lead | Mitigated |
| R-04 | Aggregate metric hides rare-class failure | Medium | High | Metric guard HOLD rule, rare/critical reported separately; NT-3 | Validation lead | Mitigated |
| R-05 | Data leakage across camera sites | Medium | High | Site-level split, validator error on shared sites, AC-3 sites reserved | Evidence lead | Mitigated |
| R-06 | Bounding-box transform errors | Low | Medium | Single geometry module, round-trip ≤1 px, NT-5 | Vision lead | Mitigated |
| R-07 | Explanations over-trusted | Medium | Medium | Non-causal disclaimer; on-object fraction; `unreliable` label; NT-4 | App lead | Mitigated |
| R-08 | Model bundle corruption / wrong version deployed | Low | High | Parameter checksum in `bundle.json`; detection-only degraded mode; restore endpoint | App lead | Mitigated |
| R-09 | Manual-review cost assumption wrong | Medium | Medium | Parameterised; stakeholder to confirm | Project lead | Open |
| R-10 | No named stakeholder / decision owner | High | High | Gate 1 blocker documented in 01 | Project lead | Open |
| R-11 | GPU / MegaDetector unavailable | Medium | Low | CPU fallback, same interface | App lead | Mitigated |
