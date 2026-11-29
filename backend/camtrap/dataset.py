"""FR-1 ingest: load a COCO-Camera-Traps style corpus, validate it, and write the evidence manifest."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

from .config import SPECIES_NAMES
from .geometry import GeometryError, round_trip_error, validate_xywh

MANIFEST_SCHEMA = "camtrap-evidence-manifest/1.0"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def load(root: Path) -> dict:
    return json.loads((Path(root) / "annotations.json").read_text())


def validate(meta: dict, root: Path) -> dict:
    """Quality gates: schema, files present, categories known, geometry valid + round-trip consistent,
    and no camera site shared between partitions (leakage resistance)."""
    errors, warnings = [], []
    ids = set()
    for k in ("info", "images", "annotations", "categories"):
        if k not in meta:
            errors.append(f"missing key '{k}'")
    if errors:
        return {"ok": False, "errors": errors, "warnings": warnings}
    site_split: dict[str, set] = {}
    for im in meta["images"]:
        if im["id"] in ids:
            errors.append(f"duplicate image id {im['id']}")
        ids.add(im["id"])
        if not (Path(root) / im["file_name"]).exists():
            errors.append(f"missing file {im['file_name']}")
        site_split.setdefault(im["location"], set()).add(im["split"])
    for site, splits in site_split.items():
        if len(splits) > 1:
            errors.append(f"site {site} appears in multiple splits {sorted(splits)} (leakage)")
    sizes = {im["id"]: (im["width"], im["height"]) for im in meta["images"]}
    max_rt = 0.0
    for a in meta["annotations"]:
        if a["image_id"] not in ids:
            errors.append(f"annotation {a['id']} references unknown image")
            continue
        if a["category"] not in SPECIES_NAMES:
            errors.append(f"annotation {a['id']} unknown category {a['category']}")
        try:
            validate_xywh(a["bbox"])
            max_rt = max(max_rt, round_trip_error(a["bbox"], *sizes[a["image_id"]]))
        except GeometryError as e:
            errors.append(f"annotation {a['id']} geometry: {e}")
    if max_rt > 1.0:
        errors.append(f"bbox round-trip error {max_rt:.2f}px exceeds 1px")
    counts = {}
    for a in meta["annotations"]:
        counts[a["category"]] = counts.get(a["category"], 0) + 1
    for c in SPECIES_NAMES:
        if counts.get(c, 0) < 3:
            warnings.append(f"category {c} has only {counts.get(c, 0)} annotations")
    return {"ok": not errors, "errors": errors[:50], "n_errors": len(errors), "warnings": warnings,
            "max_bbox_roundtrip_px": round(max_rt, 4), "site_splits": {k: sorted(v) for k, v in site_split.items()}}


def build_manifest(meta: dict, root: Path, source_url: str = "synthetic://camtrap.synth") -> dict:
    root = Path(root)
    per_image = {}
    for a in meta["annotations"]:
        per_image.setdefault(a["image_id"], []).append(a["category"])
    items = []
    for im in meta["images"]:
        items.append({
            "id": im["id"], "file": im["file_name"], "sha256": sha256_file(root / im["file_name"]),
            "site": im["location"], "split": im["split"], "condition": im["condition"],
            "labels": per_image.get(im["id"], []), "empty": im["id"] not in per_image,
            "used_by": {"train": ["O2-fit"], "val": ["O2-selection"], "test": ["AC-1", "AC-3", "KPI-1..6"]}[im["split"]],
        })
    split_counts = {}
    for it in items:
        s = split_counts.setdefault(it["split"], {"images": 0, "empty": 0, "animals": 0})
        s["images"] += 1
        s["empty" if it["empty"] else "animals"] += 1
    return {
        "schema": MANIFEST_SCHEMA,
        "dataset": meta["info"],
        "source_url": source_url,
        "access_date": dt.date.today().isoformat(),
        "licence": meta["info"].get("licence", "unknown"),
        "custodian": "Project team (synthetic). For LILA BC: lila.science, per-collection licence (CDLA-permissive).",
        "partition_rule": "Split by camera site (location). AC-3 test sites reserved before any tuning.",
        "transformations": ["JPEG q92", "condition renderer: night (IR greyscale + noise), blur (Gaussian r2.5-4), occlusion (35-55% foliage)"],
        "exclusions": [],
        "split_counts": split_counts,
        "items": items,
        "corpus_sha256": hashlib.sha256("".join(i["sha256"] for i in items).encode()).hexdigest(),
    }


def verify_manifest(manifest: dict, root: Path) -> dict:
    bad = [it["id"] for it in manifest["items"]
           if not (Path(root) / it["file"]).exists() or sha256_file(Path(root) / it["file"]) != it["sha256"]]
    return {"ok": not bad, "checked": len(manifest["items"]), "mismatched": bad[:50], "n_mismatched": len(bad)}
