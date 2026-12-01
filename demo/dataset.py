import json
import os
import numpy as np
from PIL import Image

from demo import CACHE_DIR
from demo.common import CROP, center_crop
from data import CLASSES, DATA_ROOT, IGNORE_INDEX, NUM_CLASSES

STATS_PATH = os.path.join(CACHE_DIR, "dataset_stats.json")
STEP = 4  # every 4th pixel in each direction is plenty for class shares and makes the scan ~16x lighter

DESCRIPTIONS = {
    "sky": "The Martian sky above the horizon.",
    "ridge": "Distant hills and ridgelines along the horizon.",
    "soil": "Fine, loose ground (regolith).",
    "sand": "Sand deposits, ripples and dunes.",
    "bedrock": "Exposed, continuous rock outcrop.",
    "rock": "Loose individual rocks and boulders.",
    "rover": "Parts of Curiosity itself in the frame.",
    "trace": "Wheel tracks left by the rover.",
    "hole": "Holes in the ground, e.g. from the rover's drill.",
}

# hand-picked examples where the automatic pick is hard to read
EXAMPLE_OVERRIDES = {
    "rover": "easy/0440ML0018000040201743E01_DXXX",  # rover part at the bottom, next to a large rock
    "ridge": "hard/1354ML0065700000600567E01_DXXX",  # ridge above dark layered rock, sky on top
    "bedrock": "hard/0631MR0026080360401666E01_DXXX",  # flat slabs separated by sand
    "rock": "easy/0192MR0010170630202547E01_DXXX",  # small rocks on soil, fully annotated
    "soil": "easy/0314MR0012870300300215E01_DXXX",  # soil around a tilted slab
}

def example(stats, name):
    return EXAMPLE_OVERRIDES.get(name) or stats["examples"].get(name)

def compute(root=DATA_ROOT):
    # one pass over every label: pixel counts per split and class, and the test image that shows each class best
    stats = {"splits": {}, "subsets": {}, "examples": {}, "image_size": None}
    best = {}
    for split in ("train", "val", "test"):
        with open(os.path.join(root, "split", split + ".json")) as f:
            ids = json.load(f)
        counts = np.zeros(256, dtype=np.int64)
        present = np.zeros(NUM_CLASSES, dtype=np.int64)
        for sample_id in ids:
            raw = np.array(Image.open(os.path.join(root, "labels", sample_id + ".png")))
            stats["image_size"] = stats["image_size"] or list(raw.shape)
            label = np.where(raw == 0, IGNORE_INDEX, raw.astype(np.int64) - 1)[::STEP, ::STEP]
            c = np.bincount(label.ravel(), minlength=256)
            counts += c
            present += c[:NUM_CLASSES] > 0
            subset = sample_id.split("/")[0]
            stats["subsets"][subset] = stats["subsets"].get(subset, 0) + 1
            if split == "test":
                crop = c[:NUM_CLASSES] / label.size  # share of the whole frame
                for k in range(NUM_CLASSES):
                    # prefer frames where the class is large but not the only thing visible
                    score = crop[k] * (1 if crop[k] < 0.8 else 0.5)
                    if score > best.get(k, (0, None))[0]:
                        best[k] = (score, sample_id)
        stats["splits"][split] = {"images": len(ids), "counts": counts[:NUM_CLASSES].tolist(),
                                  "ignored": int(counts[IGNORE_INDEX]), "present": present.tolist()}
    stats["examples"] = {CLASSES[k]: sample_id for k, (_, sample_id) in best.items()}
    return stats

def load_or_compute():
    if os.path.exists(STATS_PATH):
        with open(STATS_PATH) as f:
            return json.load(f)
    stats = compute()
    os.makedirs(os.path.dirname(STATS_PATH), exist_ok=True)
    with open(STATS_PATH, "w") as f:
        json.dump(stats, f)
    return stats

def labelled_share(stats):
    labelled = sum(sum(s["counts"]) for s in stats["splits"].values())
    return labelled / (labelled + sum(s["ignored"] for s in stats["splits"].values()))

def class_shares(stats):
    # % of labelled pixels per class, over all splits
    counts = np.sum([s["counts"] for s in stats["splits"].values()], axis=0)
    return 100 * counts / counts.sum()

def image_share(stats):
    # % of images that contain each class
    present = np.sum([s["present"] for s in stats["splits"].values()], axis=0)
    return 100 * present / sum(s["images"] for s in stats["splits"].values())
