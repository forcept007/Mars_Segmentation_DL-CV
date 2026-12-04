import json
import os
import numpy as np
from PIL import Image, ImageDraw

from demo import CACHE_DIR
from demo.common import CROP, load_gt
from demo.inference import STRIDE
from data import CLASSES, DATA_ROOT, IGNORE_INDEX

QUIZ_CLASSES = ["soil", "sand", "bedrock", "ridge", "rock", "trace"]
PATCH = 160
QUIZ_PATH = os.path.join(CACHE_DIR, "quiz.json")
QUIZ_VERSION = 2  # bump when the patch rules change so cached quizzes are rebuilt

def confusion_path(entry):
    # evaluate.py saves confusion.npy next to metrics.json
    return entry.metrics and os.path.join(os.path.dirname(entry.metrics), "confusion.npy")

def class_weights(confusion_path):
    # classes the model gets wrong more often come up more often: weight = 1 - recall (+ a floor)
    idx = [CLASSES.index(c) for c in QUIZ_CLASSES]
    if confusion_path and os.path.exists(confusion_path):
        cm = np.load(confusion_path).astype(np.float64)
        recall = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
        weights = 1 - recall[idx] + 0.1
        return weights / weights.sum(), cm
    return np.full(len(idx), 1 / len(idx)), None

def options_for(gt, cm, n=4):
    # the true class plus the classes it is most often confused with
    candidates = [CLASSES.index(c) for c in QUIZ_CLASSES if CLASSES.index(c) != gt]
    if cm is not None:
        candidates.sort(key=lambda k: -cm[gt, k])
    return sorted([gt] + candidates[:n - 1])

def pure_windows(gt, size=PATCH, labelled=0.98, purity=0.9):
    # top-left corners of windows that are (almost) fully annotated and dominated by one class
    # -> {class: [(x, y), ...]}; the ground truth decides the answer, so sparse-label gaps are skipped
    found = {}
    for y in range(0, gt.shape[0] - size + 1, size // 2):
        for x in range(0, gt.shape[1] - size + 1, size // 2):
            counts = np.bincount(gt[y:y + size, x:x + size].ravel(), minlength=256)
            n_labelled = counts[:IGNORE_INDEX].sum()
            k = int(counts[:IGNORE_INDEX].argmax())
            if n_labelled >= labelled * size * size and counts[k] >= purity * n_labelled:
                found.setdefault(k, []).append((x, y))
    return found

def build(confusion_path, n=24, seed=0, split="test", root=DATA_ROOT):
    rng = np.random.default_rng(seed)
    weights, cm = class_weights(confusion_path)
    with open(os.path.join(root, "split", split + ".json")) as f:
        ids = json.load(f)
    pool = {}
    for sample_id in ids:
        for k, corners in pure_windows(load_gt(sample_id, CROP, root)).items():
            pool.setdefault(k, []).extend((sample_id, x, y) for x, y in corners)
    questions = []
    classes = [CLASSES.index(c) for c in QUIZ_CLASSES]
    for k in rng.choice(classes, size=n, p=weights):
        k = int(k) if pool.get(int(k)) else max(pool, key=lambda c: len(pool[c]))
        sample_id, x, y = pool[k][rng.integers(len(pool[k]))]
        questions.append({"id": sample_id, "x": int(x), "y": int(y), "size": PATCH, "gt": k,
                          "options": options_for(k, cm)})
    return questions

def curated(confusion_path, picks, size=PATCH):
    # hand-picked windows [{id, x, y}]; the answer is the majority ground-truth class inside the box
    _, cm = class_weights(confusion_path)
    questions = []
    for p in picks:
        x, y = int(p["x"]), int(p["y"])
        gt = load_gt(p["id"], CROP)[y:y + size, x:x + size]
        k = int(np.bincount(gt[gt != IGNORE_INDEX].ravel(), minlength=len(CLASSES)).argmax())
        questions.append({"id": p["id"], "x": x, "y": y, "size": size, "gt": k, "options": options_for(k, cm)})
    return questions

def load_or_build(confusion_path, n=24, seed=0, picks=None):
    if picks:
        return curated(confusion_path, picks)
    if os.path.exists(QUIZ_PATH):
        with open(QUIZ_PATH) as f:
            cached = json.load(f)
        if isinstance(cached, dict) and cached.get("version") == QUIZ_VERSION and cached.get("confusion") == confusion_path:
            return cached["questions"]
    questions = build(confusion_path, n, seed)
    os.makedirs(os.path.dirname(QUIZ_PATH), exist_ok=True)
    with open(QUIZ_PATH, "w") as f:
        json.dump({"version": QUIZ_VERSION, "confusion": confusion_path, "questions": questions}, f, indent=1)
    return questions

def patch(image, q, zoom=384):
    crop = image[q["y"]:q["y"] + q["size"], q["x"]:q["x"] + q["size"]]
    return np.array(Image.fromarray(crop).resize((zoom, zoom), Image.LANCZOS))

def context(image, q, color=(255, 230, 0)):
    out = Image.fromarray(image)
    ImageDraw.Draw(out).rectangle([q["x"], q["y"], q["x"] + q["size"], q["y"] + q["size"]], outline=color, width=6)
    return np.array(out)

def window(q):
    return slice(q["y"], q["y"] + q["size"]), slice(q["x"], q["x"] + q["size"])

def model_answer(pred, gt, q):
    # model's majority class on the annotated pixels, its confidence, and pixel accuracy vs the ground truth
    pm, gm = pred.mask[window(q)], gt[window(q)]
    labelled = gm != IGNORE_INDEX
    k = int(np.bincount(pm[labelled].ravel(), minlength=len(CLASSES)).argmax())
    s = STRIDE
    conf = pred.conf[q["y"] // s:(q["y"] + q["size"]) // s, q["x"] // s:(q["x"] + q["size"]) // s].mean() / 255
    return k, float(conf), float((pm[labelled] == gm[labelled]).mean())
