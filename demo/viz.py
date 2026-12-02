import numpy as np
import torch
from matplotlib import colormaps

from data import CLASSES, NUM_CLASSES, IGNORE_INDEX, PALETTE
from evaluate import confusion_matrix, compute_metrics

COLORS = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in PALETTE], dtype=np.uint8)
CONF_LUT = (colormaps["magma"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)

def colorize(mask, visible=None):
    # class ids -> RGB; ignored/hidden pixels are black
    lut = np.zeros((256, 3), dtype=np.uint8)
    lut[:NUM_CLASSES] = COLORS
    if visible is not None:
        lut[[k for k in range(NUM_CLASSES) if k not in visible]] = 0
    return lut[mask]

def overlay(image, mask, alpha=0.5, visible=None):
    shown = mask < NUM_CLASSES
    if visible is not None:
        shown &= np.isin(mask, list(visible))
    out = image.astype(np.float32)
    out[shown] = (1 - alpha) * out[shown] + alpha * colorize(mask)[shown]
    return out.astype(np.uint8)

def upsample(small, shape):
    reps = (-(-shape[0] // small.shape[0]), -(-shape[1] // small.shape[1]))
    return np.kron(small, np.ones(reps, dtype=small.dtype))[:shape[0], :shape[1]]

def confidence_map(image, conf, alpha=0.75):
    # low confidence is bright: shows where the model is unsure
    heat = CONF_LUT[255 - upsample(conf, image.shape[:2])]
    return ((1 - alpha) * image + alpha * heat).astype(np.uint8)

def gray(image, dim=0.6):
    g = (image.astype(np.float32) @ np.array([0.299, 0.587, 0.114]))[..., None] * dim
    return np.repeat(g, 3, axis=2)

def diff_map(image, a, b):
    # where two models disagree, show model B's class colour on a dimmed grey image
    out = gray(image)
    differ = a != b
    out[differ] = colorize(b)[differ]
    return out.astype(np.uint8)

def error_map(image, pred, gt):
    # green = correct, red = wrong, grey = unlabelled in the ground truth
    out = gray(image)
    labelled = gt != IGNORE_INDEX
    correct = labelled & (pred == gt)
    out[correct] = 0.5 * out[correct] + 0.5 * np.array([60, 200, 90])
    out[labelled & ~correct] = np.array([230, 50, 50])
    return out.astype(np.uint8)

def class_areas(mask):
    counts = np.bincount(mask[mask < NUM_CLASSES].ravel(), minlength=NUM_CLASSES)[:NUM_CLASSES]
    return counts / max(counts.sum(), 1)

def image_metrics(pred, gt):
    if gt is None or (gt == IGNORE_INDEX).all():
        return None
    cm = confusion_matrix(torch.from_numpy(pred.astype(np.int64)).ravel(), torch.from_numpy(gt.astype(np.int64)).ravel())
    return compute_metrics(cm)

def legend_html(areas=None, visible=None):
    chips = []
    for k, (name, color) in enumerate(zip(CLASSES, PALETTE)):
        if areas is not None and areas[k] == 0:
            continue
        faded = visible is not None and k not in visible
        share = f" {100 * areas[k]:.0f}%" if areas is not None else ""
        chips.append(f'<span style="display:inline-flex;align-items:center;gap:4px;margin:2px 8px 2px 0;'
                     f'opacity:{0.35 if faded else 1}"><span style="width:12px;height:12px;border-radius:2px;'
                     f'background:{color};display:inline-block"></span>{name}{share}</span>')
    return '<div style="display:flex;flex-wrap:wrap;font-size:17px">' + "".join(chips) + "</div>"

def annotations(mask):
    # (boolean mask, class name) pairs for gr.AnnotatedImage
    return [((mask == k).astype(np.uint8), CLASSES[k]) for k in range(NUM_CLASSES) if (mask == k).any()]

def inspect_html(x, y, rows, gt=None):
    # rows: list of (model label, [(class id, prob) x3])
    parts = [f"<div><b>Pixel ({x}, {y})</b></div>"]
    if gt is not None:
        g = gt[y, x]
        parts.append(f"<div>Ground truth: <b>{CLASSES[g] if g < NUM_CLASSES else 'unlabelled'}</b></div>")
    for label, top in rows:
        bars = "".join(
            f'<div style="display:flex;align-items:center;gap:6px;font-size:16px">'
            f'<span style="width:64px">{CLASSES[c]}</span>'
            f'<span style="height:10px;width:{max(p * 160, 2):.0f}px;background:{PALETTE[c]};border-radius:2px"></span>'
            f"<span>{100 * p:.1f}%</span></div>" for c, p in top)
        parts.append(f"<div style='margin-top:6px'><i>{label}</i>{bars}</div>")
    return "".join(parts)
