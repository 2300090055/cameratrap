"""Optional GPU path (ADR-002 approach C): fine-tune EfficientNet-B0 on crops of detected animals.

Requires: pip install -r requirements-gpu.txt   (torch, torchvision, megadetector)
Usage:    python scripts/train_torch.py --epochs 10 --out data/models/efficientnet_b0.pt
Uses the same split (train sites -> fit, S05 -> select, S06/S07 untouched) and writes val metrics to stdout
so it can be added to the ADR-002 comparison under the same AC-4 envelope.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))


def main():
    try:
        import torch
        import torchvision
        from torch import nn
        from torchvision import transforms
    except ImportError:
        sys.exit("torch/torchvision not installed - pip install -r requirements-gpu.txt")
    from PIL import Image
    from camtrap.config import FIXTURE_DIR, SPECIES_NAMES
    from camtrap.geometry import crop_box

    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", default="data/models/efficientnet_b0.pt")
    a = ap.parse_args()
    meta = json.loads((FIXTURE_DIR / "annotations.json").read_text())
    split = {im["id"]: im["split"] for im in meta["images"]}
    files = {im["id"]: im["file_name"] for im in meta["images"]}
    tf_train = transforms.Compose([transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(), transforms.ColorJitter(0.3, 0.3, 0.2), transforms.ToTensor(),
                                   transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    tf_eval = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    class Crops(torch.utils.data.Dataset):
        def __init__(self, s, tf):
            self.items = [a_ for a_ in meta["annotations"] if split[a_["image_id"]] == s]
            self.tf = tf

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            an = self.items[i]
            im = Image.open(FIXTURE_DIR / files[an["image_id"]]).convert("RGB")
            return self.tf(im.crop(crop_box(an["bbox"], *im.size))), SPECIES_NAMES.index(an["category"])

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = torchvision.models.efficientnet_b0(weights="IMAGENET1K_V1")
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(SPECIES_NAMES))
    model.to(dev)
    tl = torch.utils.data.DataLoader(Crops("train", tf_train), batch_size=a.batch, shuffle=True)
    vl = torch.utils.data.DataLoader(Crops("val", tf_eval), batch_size=a.batch)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    for ep in range(a.epochs):
        model.train()
        for x, y in tl:
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(x.to(dev)), y.to(dev))
            loss.backward()
            opt.step()
        model.eval()
        hit, tot = {}, {}
        with torch.no_grad():
            for x, y in vl:
                p = model(x.to(dev)).argmax(1).cpu()
                for t, q in zip(y.tolist(), p.tolist()):
                    tot[t] = tot.get(t, 0) + 1
                    hit[t] = hit.get(t, 0) + int(t == q)
        mr = sum(hit.get(k, 0) / v for k, v in tot.items()) / len(tot)
        print(json.dumps({"epoch": ep + 1, "loss": round(loss.item(), 4), "val_macro_recall": round(100 * mr, 2)}))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), a.out)


if __name__ == "__main__":
    main()
