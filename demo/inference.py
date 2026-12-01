import glob
import json
import os
import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass
import numpy as np
import torch

from demo import CACHE_DIR
from demo.common import CROP, center_crop, load_image, load_yaml, repo_path, safe_name
from data import IMAGENET_MEAN, IMAGENET_STD, norm_stats
from models import build_model

STRIDE = 2  # confidence and top-3 maps are kept at half resolution (enough for click-to-inspect)

def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

@dataclass
class ModelEntry:
    name: str
    label: str
    checkpoint: str
    metrics: str = None
    note: str = ""
    key: str = None  # which weights to use from a multi-model checkpoint (SSL last.pth: "student" / "teacher")

    @property
    def available(self):
        return os.path.exists(self.checkpoint)

    @property
    def signature(self):
        # identifies which weights produced a cached prediction
        if not self.available:
            return "placeholder"
        stat = os.stat(self.checkpoint)
        return f"{stat.st_size}-{int(stat.st_mtime)}-{self.key or ''}"

    @property
    def test_miou(self):
        if self.metrics and os.path.exists(self.metrics):
            with open(self.metrics) as f:
                return json.load(f)["mIoU"]
        return None

    def display(self):
        tag = "" if self.available else " [placeholder]"
        miou = f" ({self.test_miou:.1f})" if self.test_miou is not None else ""
        return f"{self.label}{miou}{tag}"

def discover(dirs, known):
    # extra checkpoints: demo/checkpoints/<name>.pth and runs/<run>/{best,student_best,teacher_best}.pth
    found = {}
    for d in dirs:
        for path in sorted(glob.glob(os.path.join(repo_path(d), "**", "*.pth"), recursive=True)):
            path = os.path.normpath(path)
            stem = os.path.splitext(os.path.basename(path))[0]
            if path in known or stem.endswith("last"):
                continue
            parent = os.path.basename(os.path.dirname(path))
            if stem == "best":
                name = parent
            elif parent in ("checkpoints", os.path.basename(repo_path(d))):
                name = stem
            else:
                name = f"{parent}_{stem}"
            if name not in found:
                found[name] = ModelEntry(name, name, path, note=f"Auto-discovered checkpoint {os.path.relpath(path, repo_path('.'))}")
    return found

class Registry:
    def __init__(self, config="models.yaml"):
        self.cfg = load_yaml(config)
        self.entries = OrderedDict()
        for name, spec in self.cfg["models"].items():
            self.entries[name] = ModelEntry(name, spec.get("label", name), os.path.normpath(repo_path(spec["checkpoint"])),
                                            repo_path(spec["metrics"]) if spec.get("metrics") else None, spec.get("note", ""),
                                            spec.get("key"))
        self.refresh()

    def refresh(self):
        known = {e.checkpoint for e in self.entries.values()}
        for name, entry in discover(self.cfg.get("checkpoint_dirs", []), known).items():
            self.entries.setdefault(name, entry)

    def add(self, path):
        path = os.path.normpath(repo_path(path.strip().strip('"')))
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        name = os.path.splitext(os.path.basename(path))[0]
        if name in self.entries and self.entries[name].checkpoint != path:
            name = f"{os.path.basename(os.path.dirname(path))}_{name}"
        self.entries[name] = ModelEntry(name, name, path, note=f"Loaded from {path}")
        return name

    def __getitem__(self, name):
        return self.entries[name]

    def choices(self, names=None):
        return [(self.entries[n].display(), n) for n in (names or self.entries) if n in self.entries]

@dataclass
class Prediction:
    image: np.ndarray       # HxWx3 uint8, the (cropped) input
    mask: np.ndarray        # HxW uint8 class ids
    conf: np.ndarray        # (H/STRIDE)x(W/STRIDE) uint8, max softmax * 255
    top_idx: np.ndarray     # 3x(H/STRIDE)x(W/STRIDE) uint8
    top_prob: np.ndarray    # 3x(H/STRIDE)x(W/STRIDE) uint8, prob * 255
    latency_ms: float = 0.0
    source: str = "live"    # "live" or "cache"
    device: str = ""
    placeholder: bool = False

    def inspect(self, x, y):
        sy, sx = min(y // STRIDE, self.conf.shape[0] - 1), min(x // STRIDE, self.conf.shape[1] - 1)
        return [(int(self.top_idx[k, sy, sx]), self.top_prob[k, sy, sx] / 255) for k in range(3)]

class Predictor:
    def __init__(self, registry, device="auto", max_models=None):
        self.registry = registry
        self.device = pick_device(device)
        self.max_models = max_models or (3 if self.device.type == "cuda" else 2)
        self.loaded = OrderedDict()  # name -> (model, mean, std), least recently used first

    def _build(self, entry):
        if not entry.available:
            # Placeholder until the real checkpoint is copied over: random-weight ResNet-50 DeepLabV3+,
            # seeded by the model name so different placeholders disagree in the Compare tab.
            torch.manual_seed(zlib.crc32(entry.name.encode()))
            model = build_model({"encoder": "resnet50", "pretrained": False})
            return model, IMAGENET_MEAN, IMAGENET_STD
        ckpt = torch.load(entry.checkpoint, map_location="cpu")
        cfg = {**ckpt.get("model_cfg", {}), "pretrained": False}
        hub_dir = os.environ.get("DINOV2_HUB_DIR") or cfg.get("hub_dir")
        cfg["hub_dir"] = hub_dir if hub_dir and os.path.isdir(hub_dir) else None
        model = build_model(cfg)
        state = ckpt[entry.key] if entry.key else ckpt.get("model") or ckpt.get("student") or ckpt
        model.load_state_dict(state)
        stats = norm_stats(ckpt.get("data_cfg", {}))  # SSL checkpoints have no data_cfg -> ImageNet
        return model, stats["mean"], stats["std"]

    def get(self, name):
        if name in self.loaded:
            self.loaded.move_to_end(name)
            return self.loaded[name]
        model, mean, std = self._build(self.registry[name])
        model.to(self.device).eval()
        mean = torch.tensor(mean, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(std, device=self.device).view(1, 3, 1, 1)
        self.loaded[name] = (model, mean, std)
        while len(self.loaded) > self.max_models:
            self.loaded.popitem(last=False)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        return self.loaded[name]

    @torch.no_grad()
    def run(self, name, images):
        # images: list of HxWx3 uint8 arrays of the same size -> list of Prediction
        model, mean, std = self.get(name)
        start = time.perf_counter()
        x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to(self.device).float().div_(255)
        x = (x - mean) / std
        with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            logits = model(x)
        probs = logits.float().softmax(dim=1)
        mask = probs.argmax(dim=1).byte().cpu().numpy()
        top = probs[..., ::STRIDE, ::STRIDE].topk(3, dim=1)
        top_prob = (top.values * 255).round().byte().cpu().numpy()
        top_idx = top.indices.byte().cpu().numpy()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - start) * 1000 / len(images)
        placeholder = not self.registry[name].available
        return [Prediction(img, m, tp[0], ti, tp, ms, "live", str(self.device), placeholder)
                for img, m, ti, tp in zip(images, mask, top_idx, top_prob)]

    # cache of curated predictions: demo/cache/<model>/<crop>/<sample>.npz
    def cache_path(self, name, sample_id, crop):
        return os.path.join(CACHE_DIR, "predictions", name, f"c{crop}" if crop else "full", safe_name(sample_id) + ".npz")

    def load_cached(self, name, sample_id, crop, image=None):
        path = self.cache_path(name, sample_id, crop)
        if not os.path.exists(path):
            return None
        data = np.load(path)
        entry = self.registry[name]
        if str(data["signature"]) != entry.signature:
            return None  # weights changed (e.g. placeholder replaced by the real checkpoint)
        image = load_image(sample_id, crop) if image is None else image
        return Prediction(image, data["mask"], data["top_prob"][0], data["top_idx"], data["top_prob"],
                          float(data["latency_ms"]), "cache", str(data["device"]), not entry.available)

    def save_cached(self, name, sample_id, crop, pred):
        path = self.cache_path(name, sample_id, crop)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(path, mask=pred.mask, top_idx=pred.top_idx, top_prob=pred.top_prob,
                            latency_ms=pred.latency_ms, device=pred.device,
                            signature=self.registry[name].signature)

    def predict_sample(self, name, sample_id, crop=CROP, force_live=False, write_cache=False):
        image = load_image(sample_id, crop)
        if not force_live:
            cached = self.load_cached(name, sample_id, crop, image)
            if cached is not None:
                return cached
        pred = self.run(name, [image])[0]
        if write_cache:
            self.save_cached(name, sample_id, crop, pred)
        return pred

    def predict_image(self, name, image, crop=CROP):
        return self.run(name, [center_crop(np.ascontiguousarray(image[..., :3]), crop)])[0]
