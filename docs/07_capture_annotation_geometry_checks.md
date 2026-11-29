# 07 · Capture, annotation & geometry checks (NFR-3)

| Check | Rule | Implementation | Result (shipped run) |
|---|---|---|---|
| File presence & identity | every manifest item exists and matches SHA-256 | `dataset.verify_manifest` / Evidence → Verify | 700/700 OK |
| Schema | `info, images, annotations, categories` present; unique image ids | `dataset.validate` | pass |
| Category vocabulary | every label in catalogue | `dataset.validate` | pass |
| BBox validity | normalised `[x,y,w,h]`, w,h > 0, inside frame, no NaN | `geometry.validate_xywh` | 0 errors |
| Transform consistency | norm → px → norm round trip ≤ 1 px | `geometry.round_trip_error` | max 0.5 px |
| Partition leakage | a camera site appears in exactly one split | `dataset.validate` | pass |
| Rare coverage | each category ≥ 3 annotations; rare species forced on val/test sites | generator + validator warnings | pass |
| Capture conditions | night (IR greyscale), blur, occlusion recorded per image and machine-detected at run time | `quality.scene_quality`, `crop_occlusion` | night/blur flags 100% on NT-2 fixtures |
| Confidence evidence | detector conf + species prob + OOD score retained per detection | pipeline record | in exports |
| Scene slices | metrics per condition and rare-by-condition | `metrics.evaluate` | report |
