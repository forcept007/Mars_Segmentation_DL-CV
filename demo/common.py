import glob
import json
import os
import numpy as np
import yaml
from PIL import Image

from demo import REPO, DEMO_DIR
from data import DATA_ROOT, load_label

CROP = 1024  # paper evaluation: 1024 center crop

def repo_path(path):
    return path if os.path.isabs(path) else os.path.join(REPO, path)

def load_yaml(name):
    with open(os.path.join(DEMO_DIR, name), encoding="utf-8") as f:  # Windows defaults to cp1252 (mangles "Lovász")
        return yaml.safe_load(f)

def safe_name(sample_id):
    return sample_id.replace("/", "__")

def center_crop(array, crop):
    # numpy version of v2.CenterCrop for HxW(xC) arrays; crop=None keeps the whole image
    if not crop:
        return array
    h, w = array.shape[:2]
    top, left = max((h - crop) // 2, 0), max((w - crop) // 2, 0)
    return array[top:top + crop, left:left + crop]

def load_image(sample_id, crop=CROP, root=DATA_ROOT):
    image = np.array(Image.open(os.path.join(root, "images", sample_id + ".jpg")).convert("RGB"))
    return center_crop(image, crop)

def load_gt(sample_id, crop=CROP, root=DATA_ROOT):
    path = os.path.join(root, "labels", sample_id + ".png")
    if not os.path.exists(path):
        return None
    return center_crop(load_label(path).numpy().astype(np.uint8), crop)

def sequence_ids(prefix, root=DATA_ROOT):
    # Mastcam frames share sol + camera + sequence id; sorting the file names gives the capture order
    paths = glob.glob(os.path.join(root, "images", "*", prefix + "*.jpg"))
    ids = [os.path.relpath(p, os.path.join(root, "images")).replace(os.sep, "/")[:-4] for p in paths]
    return sorted(ids, key=lambda i: i.split("/")[1])

def split_of(root=DATA_ROOT):
    split = {}
    for name in ("train", "val", "test"):
        with open(os.path.join(root, "split", name + ".json")) as f:
            split.update({i: name for i in json.load(f)})
    return split
