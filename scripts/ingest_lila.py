"""Convert a LILA BC COCO-Camera-Traps subset (+ optional MegaDetector boxes) into the CamTrap corpus schema.

Usage:
  python scripts/ingest_lila.py --coco snapshot_serengeti.json --images /data/ss --out data/lila_subset \
      --species zebra,impala,warthog,elephant,giraffe,leopard,pangolin,wild_dog --per-class 200 \
      --test-locations L10,L11 --val-locations L09

Images without boxes in the COCO file can be boxed with MegaDetector first
(`python -m megadetector.detection.run_detector_batch MDV5A <dir> md.json`) and passed with --md-results.
The output directory then works with every camtrap command via CAMTRAP_DATA=<parent dir>.
"""
import argparse
import json
import random
import shutil
from pathlib import Path

from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--species", required=True)
    ap.add_argument("--per-class", type=int, default=200)
    ap.add_argument("--empty", type=int, default=1000)
    ap.add_argument("--test-locations", default="")
    ap.add_argument("--val-locations", default="")
    ap.add_argument("--md-results", default=None)
    ap.add_argument("--seed", type=int, default=1337)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    coco = json.loads(Path(a.coco).read_text())
    cats = {c["id"]: c["name"].lower().replace(" ", "_") for c in coco["categories"]}
    wanted = set(a.species.split(","))
    md = {}
    if a.md_results:
        for im in json.loads(Path(a.md_results).read_text())["images"]:
            md[Path(im["file"]).as_posix()] = [d for d in im.get("detections", []) if d["category"] == "1" and d["conf"] >= 0.2]
    anns_by_img = {}
    for an in coco["annotations"]:
        anns_by_img.setdefault(an["image_id"], []).append(an)
    test_l, val_l = set(filter(None, a.test_locations.split(","))), set(filter(None, a.val_locations.split(",")))
    per_class, empties = {}, []
    for im in coco["images"]:
        labels = {cats[x["category_id"]] for x in anns_by_img.get(im["id"], [])}
        if labels == {"empty"} or not labels:
            empties.append(im)
        elif len(labels & wanted) == 1:
            per_class.setdefault((labels & wanted).pop(), []).append(im)
    chosen = [(im, sp) for sp, ims in per_class.items() for im in rng.sample(ims, min(a.per_class, len(ims)))]
    chosen += [(im, None) for im in rng.sample(empties, min(a.empty, len(empties)))]
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    images, annotations = [], []
    for k, (im, sp) in enumerate(chosen):
        src = Path(a.images) / im["file_name"]
        if not src.exists():
            continue
        loc = str(im.get("location", "unknown"))
        split = "test" if loc in test_l else "val" if loc in val_l else "train"
        dst = f"images/{k:06d}.jpg"
        with Image.open(src) as pil:
            rgb = pil.convert("RGB")
            rgb.save(out / dst, quality=92)
            W, H = pil.size
            small = rgb.resize((64, 48))
            px = list(small.getdata())
            gray = sum(max(p) - min(p) for p in px) / len(px) < 6  # IR night frames are greyscale
        iid = f"lila_{k:06d}"
        images.append({"id": iid, "file_name": dst, "width": W, "height": H, "location": loc, "split": split,
                       "condition": "night" if gray else "day", "datetime": im.get("datetime", ""), "seq_id": im.get("seq_id", "")})
        if sp:
            boxes = [x["bbox"] for x in anns_by_img.get(im["id"], []) if "bbox" in x]
            boxes = [[b[0] / W, b[1] / H, b[2] / W, b[3] / H] for b in boxes] or [d["bbox"] for d in md.get(im["file_name"], [])]
            for b in boxes[:3]:
                annotations.append({"id": len(annotations) + 1, "image_id": iid, "category": sp, "bbox": b})
    meta = {"info": {"name": "lila-subset", "version": "1.0.0", "seed": a.seed, "source": a.coco, "licence": "see LILA collection page"},
            "categories": [{"name": s} for s in sorted(wanted)], "sites": {}, "images": images, "annotations": annotations}
    (out / "annotations.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {len(images)} images, {len(annotations)} boxes to {out}")


if __name__ == "__main__":
    main()
