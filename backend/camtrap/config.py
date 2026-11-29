"""Central, validated configuration. Every run records a hash of this config (AC-4 frozen envelope)."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("CAMTRAP_DATA", ROOT / "data"))
FIXTURE_DIR = DATA_DIR / "fixtures"
MODEL_DIR = DATA_DIR / "models"
RUN_DIR = DATA_DIR / "runs"
UPLOAD_DIR = DATA_DIR / "uploads"
REPORT_DIR = DATA_DIR / "reports"
FRONTEND_DIR = ROOT / "frontend"

# Species catalogue for the synthetic LILA-style fixture set. "rare" marks the long tail (NFR-4).
SPECIES = [
    # name, body rgb, size scale, aspect, pattern, frequency weight, rare
    {"name": "impala",       "rgb": (176, 112, 60),  "size": 1.00, "aspect": 1.6, "pattern": "plain",   "weight": 30, "rare": False},
    {"name": "zebra",        "rgb": (230, 230, 230), "size": 1.15, "aspect": 1.7, "pattern": "stripes", "weight": 22, "rare": False},
    {"name": "warthog",      "rgb": (95, 80, 70),    "size": 0.75, "aspect": 1.5, "pattern": "plain",   "weight": 18, "rare": False},
    {"name": "elephant",     "rgb": (120, 120, 125), "size": 1.65, "aspect": 1.3, "pattern": "plain",   "weight": 12, "rare": False},
    {"name": "giraffe",      "rgb": (200, 150, 70),  "size": 1.40, "aspect": 0.7, "pattern": "patches", "weight": 9,  "rare": False},
    {"name": "leopard",      "rgb": (210, 170, 80),  "size": 0.85, "aspect": 2.0, "pattern": "spots",   "weight": 3,  "rare": True},
    {"name": "pangolin",     "rgb": (140, 110, 80),  "size": 0.45, "aspect": 2.2, "pattern": "scales",  "weight": 2,  "rare": True},
    {"name": "wild_dog",     "rgb": (150, 120, 50),  "size": 0.70, "aspect": 1.8, "pattern": "patches", "weight": 2,  "rare": True},
]
SPECIES_NAMES = [s["name"] for s in SPECIES]
RARE_SPECIES = [s["name"] for s in SPECIES if s["rare"]]
CONDITIONS = ["day", "night", "blur", "occlusion"]
CRITICAL_CONDITIONS = ["night", "blur", "occlusion"]


@dataclass
class PipelineConfig:
    # Detector (O1 empty-frame filter)
    detector_backend: str = "auto"            # auto | megadetector | lightweight
    det_conf_threshold: float = 0.30          # MegaDetector-style animal confidence threshold
    min_box_area_frac: float = 0.004          # boxes smaller than this fraction of image are ignored
    diff_threshold: float = 34.0              # background-subtraction threshold (0-255)
    # Classifier (O2 reference)
    classifier_approach: str = "auto"         # auto | linear_probe | mlp_finetune | torch_efficientnet
    abstain_threshold: float = 0.55           # below this top-1 prob -> abstain (NT-1 safe behaviour)
    rare_abstain_threshold: float = 0.70      # stricter gate for rare-class predictions
    rare_candidate_p: float = 0.10            # a rare species in top-3 above this p forces review
    rare_always_review: bool = True           # rare sightings are high-value: always human-confirmed
    # Scene-quality envelope (NT-2)
    night_brightness: float = 55.0
    blur_laplacian_var: float = 5.0 
    occlusion_frac: float = 0.22
    # Review-time model (KPI-3 / AC-1), seconds per image
    manual_seconds_per_image: float = 7.5
    verify_seconds_per_image: float = 2.0
    seed: int = 1337
    extra: dict = field(default_factory=dict)

    def validate(self) -> list[str]:
        errs = []
        if self.detector_backend not in {"auto", "megadetector", "lightweight"}:
            errs.append("detector_backend must be auto|megadetector|lightweight")
        if self.classifier_approach not in {"auto", "linear_probe", "mlp_finetune", "torch_efficientnet"}:
            errs.append("classifier_approach invalid")
        for k in ("det_conf_threshold", "rare_candidate_p", "abstain_threshold", "rare_abstain_threshold", "min_box_area_frac", "occlusion_frac"):
            v = getattr(self, k)
            if not (0.0 <= v <= 1.0):
                errs.append(f"{k} must be in [0,1]")
        if self.rare_abstain_threshold < self.abstain_threshold:
            errs.append("rare_abstain_threshold must be >= abstain_threshold")
        if self.manual_seconds_per_image <= self.verify_seconds_per_image:
            errs.append("manual_seconds_per_image must exceed verify_seconds_per_image")
        if self.diff_threshold <= 0:
            errs.append("diff_threshold must be positive")
        return errs

    def to_dict(self) -> dict:
        return asdict(self)

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:12]

    @classmethod
    def from_dict(cls, d: dict) -> "PipelineConfig":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        cfg = cls(**{**asdict(cls()), **known})
        return cfg


def ensure_dirs() -> None:
    for d in (DATA_DIR, FIXTURE_DIR, MODEL_DIR, RUN_DIR, UPLOAD_DIR, REPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)
