import os
import sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import demo.inference as inference
from demo.common import center_crop
from demo.inference import STRIDE, ModelEntry, Predictor, Registry
from demo import quiz, video, viz
from data import IGNORE_INDEX, NUM_CLASSES
from models import build_model

@pytest.fixture
def registry(tmp_path):
    reg = Registry.__new__(Registry)
    reg.cfg = {"checkpoint_dirs": []}
    reg.entries = {"ph": ModelEntry("ph", "Placeholder", str(tmp_path / "missing.pth"))}
    return reg

def test_center_crop_matches_eval_transform():
    a = np.arange(1200 * 1344).reshape(1200, 1344)
    out = center_crop(a, 1024)
    assert out.shape == (1024, 1024) and out[0, 0] == a[88, 160]
    assert center_crop(a, None) is a

def test_placeholder_predict_shapes(registry):
    pred = Predictor(registry, "cpu").run("ph", [np.zeros((64, 96, 3), dtype=np.uint8)])[0]
    assert pred.placeholder and pred.mask.shape == (64, 96) and pred.mask.max() < NUM_CLASSES
    assert pred.conf.shape == (64 // STRIDE, 96 // STRIDE) and pred.top_idx.shape == (3, 32, 48)
    top = pred.inspect(95, 63)
    assert len(top) == 3 and top[0][1] >= top[1][1] >= top[2][1]

def test_checkpoint_roundtrip_matches_model(registry, tmp_path):
    torch.manual_seed(0)
    model = build_model({"encoder": "resnet50", "pretrained": False}).eval()
    path = tmp_path / "toy.pth"
    torch.save({"model": model.state_dict(), "model_cfg": {"encoder": "resnet50"}}, path)
    registry.entries["toy"] = ModelEntry("toy", "Toy", str(path))
    image = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    pred = Predictor(registry, "cpu").run("toy", [image])[0]
    x = (torch.from_numpy(image).permute(2, 0, 1)[None].float() / 255
         - torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) / torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    with torch.no_grad():
        expected = model(x).argmax(1)[0].numpy()
    assert not pred.placeholder and (pred.mask == expected).all()

def test_cache_roundtrip_and_signature(registry, tmp_path, monkeypatch):
    monkeypatch.setattr(inference, "CACHE_DIR", str(tmp_path))
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    monkeypatch.setattr(inference, "load_image", lambda sample_id, crop: image)
    p = Predictor(registry, "cpu")
    pred = p.run("ph", [image])[0]
    p.save_cached("ph", "easy/x", 1024, pred)
    cached = p.load_cached("ph", "easy/x", 1024)
    assert cached.source == "cache" and (cached.mask == pred.mask).all()
    (tmp_path / "missing.pth").write_bytes(b"now exists")  # weights changed -> cache is stale
    assert p.load_cached("ph", "easy/x", 1024) is None

def test_viz_shapes_and_areas():
    image = np.full((8, 8, 3), 100, dtype=np.uint8)
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[:, 4:] = 5
    gt = mask.copy()
    gt[0] = IGNORE_INDEX
    gt[1, 0] = 3
    assert viz.overlay(image, mask).shape == (8, 8, 3)
    assert np.allclose(viz.class_areas(mask)[[0, 5]], [0.5, 0.5])
    err = viz.error_map(image, mask, gt)
    assert tuple(err[1, 0]) == (230, 50, 50)
    m = viz.image_metrics(mask, gt)
    assert m["IoU"]["rock"] == 100
    assert viz.diff_map(image, mask, mask).std() == 0

def test_traversability_rules():
    cfg = {"near_field": 0.5, "caution": {"sand": 0.25, "rock": 0.1, "hole": 0.01},
           "no_go": {"sand": 0.5, "rock": 0.25, "hole": 0.05}}
    mask = np.full((10, 10), 2, dtype=np.uint8)  # soil
    assert video.traversability(mask, cfg)[0] == "GO"
    mask[5:7] = 3  # 40% sand in the bottom half
    assert video.traversability(mask, cfg)[0] == "CAUTION"
    mask[5:] = 3
    assert video.traversability(mask, cfg)[0] == "NO-GO"
    mask[:5] = 3  # top half does not count
    assert video.traversability(np.where(np.arange(10)[:, None] < 5, 3, 2).astype(np.uint8), cfg)[0] == "GO"

def test_quiz_windows_and_options():
    gt = np.full((320, 320), IGNORE_INDEX, dtype=np.uint8)
    gt[:160, :160] = 3
    windows = quiz.pure_windows(gt)
    assert windows == {3: [(0, 0)]}
    gt[:16, :160] = IGNORE_INDEX  # 10% unannotated -> no ground truth to judge against, skip it
    assert quiz.pure_windows(gt) == {}

def test_quiz_model_answer_uses_only_labelled_pixels():
    q = {"x": 0, "y": 0, "size": 4}
    gt = np.full((4, 4), 3, dtype=np.uint8)
    gt[0] = IGNORE_INDEX
    mask = np.full((4, 4), 3, dtype=np.uint8)
    mask[0] = 2  # wrong only where there is no annotation
    mask[1, 0] = 2
    pred = inference.Prediction(np.zeros((4, 4, 3), np.uint8), mask, np.full((2, 2), 255, np.uint8),
                                np.zeros((3, 2, 2), np.uint8), np.zeros((3, 2, 2), np.uint8))
    k, conf, acc = quiz.model_answer(pred, gt, q)
    assert k == 3 and conf == 1.0 and acc == 11 / 12
    cm = np.eye(NUM_CLASSES) * 10
    cm[3, 2] = 5
    opts = quiz.options_for(3, cm)
    assert 3 in opts and 2 in opts and len(opts) == 4
