import json
import os
import numpy as np
import pandas as pd
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

from demo import CACHE_DIR
from demo.common import CROP, load_image, sequence_ids
from demo.viz import COLORS, class_areas, overlay
from data import CLASSES, NUM_CLASSES

PANEL = 512
CHART_H = 144  # keeps the frame height a multiple of 16 for H.264
STATUS_COLORS = {"GO": (46, 160, 67), "CAUTION": (230, 160, 20), "NO-GO": (210, 40, 40)}

def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()

def traversability(mask, cfg):
    # rule-based: share of sand / rock / hole in the near field (bottom of the frame) against thresholds
    near = mask[int(mask.shape[0] * (1 - cfg["near_field"])):]
    areas = dict(zip(CLASSES, class_areas(near)))
    status, reasons = "GO", []
    for level in ("caution", "no_go"):
        for name, limit in cfg[level].items():
            if areas[name] >= limit:
                status = "NO-GO" if level == "no_go" else status if status == "NO-GO" else "CAUTION"
                reasons.append(f"{name} {100 * areas[name]:.0f}%")
    return status, sorted(set(reasons))

def composition_chart(shares, t, width):
    # stacked class shares per frame; frames after t are greyed out, white cursor at t
    n = len(shares)
    chart = np.full((CHART_H - 24, width, 3), 30, dtype=np.uint8)
    h = chart.shape[0]
    cols = np.minimum((np.arange(width) * n) // width, n - 1)
    for x, f in enumerate(cols):
        if f > t:
            chart[:, x] = 60
            continue
        bounds = np.round(np.cumsum(np.concatenate([[0], shares[f]])) * h).astype(int)
        for k in range(NUM_CLASSES):
            chart[h - bounds[k + 1]:h - bounds[k], x] = COLORS[k]
    cursor = min(int((t + 0.5) * width / n), width - 1)
    chart[:, max(cursor - 1, 0):cursor + 1] = 255
    return chart

def legend_strip(width):
    strip = Image.new("RGB", (width, 24), (20, 20, 20))
    draw, x = ImageDraw.Draw(strip), 8
    for k, name in enumerate(CLASSES):
        draw.rectangle([x, 6, x + 12, 18], fill=tuple(int(c) for c in COLORS[k]))
        draw.text((x + 16, 4), name, fill=(230, 230, 230), font=font(13))
        x += 22 + 8 * len(name) + 12
    draw.text((width - 270, 4), "terrain composition over the sweep", fill=(160, 160, 160), font=font(13))
    return np.array(strip)

def compose_frame(image, mask, status, reasons, shares, t, title):
    left = np.array(Image.fromarray(image).resize((PANEL, PANEL), Image.BILINEAR))
    right = np.array(Image.fromarray(overlay(image, mask, 0.55)).resize((PANEL, PANEL), Image.NEAREST))
    top = Image.fromarray(np.concatenate([left, right], axis=1))
    draw = ImageDraw.Draw(top)
    draw.rectangle([PANEL + 10, 10, PANEL + 160, 46], fill=STATUS_COLORS[status])
    draw.text((PANEL + 20, 14), status, fill=(255, 255, 255), font=font(24))
    if reasons:
        draw.text((PANEL + 170, 18), ", ".join(reasons), fill=(255, 255, 255), font=font(16),
                  stroke_width=2, stroke_fill=(0, 0, 0))
    draw.text((10, 10), title, fill=(255, 255, 255), font=font(18), stroke_width=2, stroke_fill=(0, 0, 0))
    width = 2 * PANEL
    return np.concatenate([np.array(top), legend_strip(width), composition_chart(shares, t, width)], axis=0)

def video_paths(model, prefix, fps, max_frames):
    base = os.path.join(CACHE_DIR, "videos", model, f"{prefix}_c{CROP}_fps{fps}_n{max_frames or 'all'}")
    return base + ".mp4", base + ".json"

def load_cached(predictor, model, prefix, fps, max_frames):
    # (mp4, meta) of an already rendered sweep for these weights, else None
    mp4, meta_path = video_paths(model, prefix, fps, max_frames)
    if os.path.exists(mp4) and os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        if meta["signature"] == predictor.registry[model].signature:
            return mp4, meta
    return None

def render(predictor, model, prefix, trav_cfg, fps=6, max_frames=None, batch=None, force=False, progress=None):
    mp4, meta_path = video_paths(model, prefix, fps, max_frames)
    signature = predictor.registry[model].signature
    cached = None if force else load_cached(predictor, model, prefix, fps, max_frames)
    if cached:
        return cached
    ids = sequence_ids(prefix)[:max_frames or None]
    if not ids:
        raise ValueError(f"no frames found for sequence {prefix}")
    batch = batch or (8 if predictor.device.type == "cuda" else 1)
    images, masks = [], []
    for start in range(0, len(ids), batch):
        chunk = [load_image(i, CROP) for i in ids[start:start + batch]]
        for img, pred in zip(chunk, predictor.run(model, chunk)):
            images.append(np.array(Image.fromarray(img).resize((PANEL, PANEL), Image.BILINEAR)))
            masks.append(np.array(Image.fromarray(pred.mask).resize((PANEL, PANEL), Image.NEAREST)))
        if progress:
            progress(min(start + batch, len(ids)) / len(ids), desc=f"Segmenting frame {min(start + batch, len(ids))}/{len(ids)}")
    shares = np.stack([class_areas(m) for m in masks])
    status = [traversability(m, trav_cfg) for m in masks]
    label = predictor.registry[model].label + (" [placeholder]" if not predictor.registry[model].available else "")
    os.makedirs(os.path.dirname(mp4), exist_ok=True)
    with imageio.get_writer(mp4, fps=fps, codec="libx264", pixelformat="yuv420p", quality=7, macro_block_size=16) as writer:
        for t, (img, m) in enumerate(zip(images, masks)):
            title = f"{ids[t].split('/')[1][:12]}  frame {t + 1}/{len(ids)}  |  {label}"
            writer.append_data(compose_frame(img, m, *status[t], shares, t, title))
    meta = {"signature": signature, "ids": ids, "shares": shares.round(4).tolist(),
            "status": [s for s, _ in status], "reasons": [r for _, r in status]}
    with open(meta_path, "w") as f:
        json.dump(meta, f)
    return mp4, meta

def timeline(meta):
    # long-format table for gr.LinePlot: one row per frame and class
    shares = np.array(meta["shares"])
    rows = [{"frame": t + 1, "class": CLASSES[k], "share (%)": round(100 * shares[t, k], 1)}
            for t in range(len(shares)) for k in range(NUM_CLASSES)]
    return pd.DataFrame(rows)

def status_summary(meta):
    counts = {s: meta["status"].count(s) for s in STATUS_COLORS}
    n = len(meta["status"])
    chips = "".join(f'<span style="background:rgb{STATUS_COLORS[s]};color:white;padding:4px 12px;border-radius:999px;'
                    f'white-space:nowrap;font-weight:600">{s} · {c} frames ({100 * c / n:.0f}%)</span>' for s, c in counts.items())
    return f"<div style='display:flex;flex-wrap:wrap;gap:8px;font-size:14px;margin-bottom:8px'>{chips}</div>"
