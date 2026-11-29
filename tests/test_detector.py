from camtrap.config import PipelineConfig
from camtrap.detector import LightweightDetector, is_animal_frame
from camtrap.geometry import iou_xywh, xyxy_px_to_xywh_norm
from camtrap.quality import scene_quality
from camtrap.synth import W, H, single_sample


def _bg(det, cond="day"):
    return det.build_background([single_sample(None, cond, "S06", seed=200 + s)[0] for s in range(8)])


def test_empty_frames_filtered_and_animals_localised():
    cfg = PipelineConfig()
    det = LightweightDetector(cfg)
    bg = _bg(det)
    for s in range(5):
        img, _ = single_sample(None, "day", "S06", seed=10 + s)
        assert not is_animal_frame(det.detect(img, bg), cfg)
    ious = []
    for s, sp in enumerate(["zebra", "elephant", "impala", "leopard", "warthog"]):
        img, boxes = single_sample(sp, "day", "S06", seed=50 + s)
        d = det.detect(img, bg)
        assert is_animal_frame(d, cfg)
        ious.append(max(iou_xywh(x.bbox, xyxy_px_to_xywh_norm(boxes[0], W, H)) for x in d))
    assert sum(ious) / len(ious) > 0.5


def test_saliency_mode_without_background():
    cfg = PipelineConfig()
    img, _ = single_sample("zebra", "day", "S06", seed=3)
    assert len(LightweightDetector(cfg).detect(img, None)) >= 1


def test_quality_flags_night_and_blur():
    cfg = PipelineConfig()
    assert "night" in scene_quality(single_sample("zebra", "night", "S06", 1)[0], cfg)["flags"]
    assert "blur" in scene_quality(single_sample("zebra", "blur", "S06", 1)[0], cfg)["flags"]
    assert scene_quality(single_sample("zebra", "day", "S06", 1)[0], cfg)["in_envelope"]


def test_config_validation():
    assert PipelineConfig().validate() == []
    assert PipelineConfig(abstain_threshold=1.5).validate()
    assert PipelineConfig(rare_abstain_threshold=0.1).validate()
    assert PipelineConfig(detector_backend="yolo").validate()
