"""Interactive Mars terrain segmentation demo.

python -m demo.app                                  # auto device (cuda > mps > cpu), http://localhost:7860
python -m demo.app --device cuda --host 0.0.0.0     # on the GPU box, then ssh -L 7860:localhost:7860 <box>
python -m demo.app --share                          # temporary public gradio.live link
"""
import argparse
import base64
import io
import json
import os
import numpy as np
import pandas as pd
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

from demo.common import CROP, load_gt, load_image, load_yaml, repo_path, sequence_ids, split_of
from demo.inference import Predictor, Registry
from demo import dataset, quiz, video, viz
from data import CLASSES, NUM_CLASSES, PALETTE

VIEWS = ["Overlay", "Mask only", "Confidence", "Errors vs ground truth", "Ground truth", "Hover classes"]
CROPS = {"1024 center crop (paper eval)": CROP, "Full image": None}
VIEW_HELP = {
    "Confidence": "Bright = the model is unsure (low max softmax), dark = confident.",
    "Errors vs ground truth": "Green = correct, red = wrong, grey = not annotated in the ground truth.",
    "Ground truth": "Human annotation from S5Mars. Black gaps are pixels the annotators left unlabelled.",
    "Hover classes": "Hover over a class in the legend under the image to highlight it.",
}

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.orange,
    secondary_hue=gr.themes.colors.amber,
    neutral_hue=gr.themes.colors.stone,
    radius_size=gr.themes.sizes.radius_md,
    text_size=gr.themes.sizes.text_lg,  # presentation: readable from the back of a classroom
    font=(gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"),
).set(
    body_background_fill="#f7f4f0",
    body_text_color="#1f2228",
    background_fill_primary="#ffffff",
    background_fill_secondary="#faf8f5",
    block_background_fill="#ffffff",
    block_border_color="#e8e2db",
    border_color_primary="#e8e2db",
    block_label_background_fill="#f6efe8",
    block_label_text_color="#7a4a2e",
    block_title_text_color="#3a3d45",
    button_primary_background_fill="#d9622b",
    button_primary_background_fill_hover="#c4551f",
    button_primary_text_color="#ffffff",
    button_secondary_background_fill="#f1ece6",
    button_secondary_background_fill_hover="#e8e0d7",
    button_secondary_text_color="#2b2e35",
    input_background_fill="#ffffff",
    checkbox_label_background_fill="#f6f2ed",
    checkbox_label_background_fill_selected="#d9622b",
    checkbox_label_text_color_selected="#ffffff",
    slider_color="#d9622b",
)

CSS = """
footer { display: none !important; }
.gradio-container { max-width: 1440px !important; margin: 0 auto !important; }
.hero { padding: 26px 30px; border-radius: 14px; margin-bottom: 6px; border: 1px solid #f0d9c8;
        background: radial-gradient(1100px 260px at 0% 0%, rgba(217,98,43,.22), transparent 62%),
                    linear-gradient(135deg, #fff4ec 0%, #ffffff 70%); }
.hero h1 { font-size: 40px; font-weight: 800; margin: 0; letter-spacing: -.5px; color: #1f2228; }
.hero p { margin: 6px 0 0; color: #5d5f66; font-size: 18px; }
.pills { margin-top: 14px; display: flex; gap: 8px; flex-wrap: wrap; }
.pill { font-size: 15px; padding: 4px 10px; border-radius: 999px; background: #ffffff;
        border: 1px solid #ecdccf; color: #3a3d45; }
.pill b { color: #c4551f; }
.tab-nav button, button[role="tab"] { font-size: 19px !important; font-weight: 600 !important; padding: 10px 18px !important; }
.intro { color: #4d5058; font-size: 18px; margin: 4px 2px 10px; }
.intro b { color: #c4551f; }
.card { background: #ffffff; border: 1px solid #e8e2db; border-radius: 12px; padding: 16px 18px; }
.stat-label { font-size: 15px; text-transform: uppercase; letter-spacing: .08em; color: #8a8178; }
.stat-value { font-size: 44px; font-weight: 800; color: #1f2228; line-height: 1.1; }
.stat-sub { font-size: 16px; color: #6b6f7a; margin-top: 2px; }
.chips { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; font-size: 16px; color: #3a3d45; }
.chip { padding: 3px 9px; border-radius: 999px; background: #f4f0eb; border: 1px solid #e6ddd3; }
.chip.accent { background: #fde9dd; border-color: #f2b896; color: #a8461a; }
.score { display: grid; grid-template-columns: 1fr auto 1fr; gap: 10px; align-items: center; }
.score .side { background: #ffffff; border: 1px solid #e8e2db; border-radius: 14px; padding: 14px; text-align: center; }
.score .side.lead { border-color: #d9622b; box-shadow: 0 0 0 1px rgba(217,98,43,.35) inset; background: #fff7f1; }
.score .num { font-size: 56px; font-weight: 800; color: #1f2228; line-height: 1; }
.score .who { font-size: 16px; color: #6b6f7a; margin-top: 6px; text-transform: uppercase; letter-spacing: .08em; }
.score .vs { color: #a49a90; font-weight: 700; }
.verdict { border-radius: 12px; padding: 14px 16px; background: #ffffff; border: 1px solid #e8e2db; font-size: 18px; }
.verdict .truth { font-size: 26px; font-weight: 800; color: #1f2228; margin-bottom: 6px; }
.ok { color: #1f9d55; } .no { color: #d64545; }
.guess label { font-size: 19px !important; padding: 10px 16px !important; }
.stats-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 4px; }
.stats-row .stat-value { font-size: 34px; }
.class-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 14px; }
.class-card { background: #ffffff; border: 1px solid #e8e2db; border-radius: 12px; overflow: hidden; }
.class-card img { width: 100%; aspect-ratio: 1 / 1; object-fit: cover; display: block; }
.class-card .body { padding: 10px 12px 12px; }
.class-card .name { display: flex; align-items: center; gap: 8px; font-weight: 700; font-size: 19px; color: #1f2228; }
.class-card .swatch { width: 14px; height: 14px; border-radius: 3px; display: inline-block; }
.class-card .desc { font-size: 16px; color: #5d5f66; margin: 4px 0 8px; min-height: 40px; }
.class-card .bar { height: 6px; background: #f1ece6; border-radius: 999px; overflow: hidden; }
.class-card .bar span { display: block; height: 100%; }
.class-card .nums { display: flex; justify-content: space-between; font-size: 15px; color: #6b6f7a; margin-top: 6px; }
.section-title { font-size: 22px; font-weight: 700; color: #1f2228; margin: 18px 2px 8px; }
"""

FORCE_LIGHT = """
() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') { url.searchParams.set('__theme', 'light'); window.location.replace(url); }
}
"""

def thumbnail(image, size=256):
    return Image.fromarray(image).resize((size, size), Image.BILINEAR)

def intro(text):
    return gr.HTML(f'<div class="intro">{text}</div>')

def metrics_table(metrics):
    if metrics is None:
        return pd.DataFrame(columns=["class", "IoU"])
    return pd.DataFrame([{"class": c, "IoU": round(v, 1)} for c, v in metrics["IoU"].items() if not np.isnan(v)])

def chips(pred, entry, extra=()):
    items = [f'<span class="chip accent">{entry.label}</span>']
    if entry.test_miou is not None:
        items.append(f'<span class="chip">test mIoU {entry.test_miou:.1f}</span>')
    items.append(f'<span class="chip">{"cached" if pred.source == "cache" else f"{pred.latency_ms / 1000:.1f} s on {pred.device}"}</span>')
    if pred.placeholder:
        items.append('<span class="chip">⚠️ placeholder weights</span>')
    items += [f'<span class="chip">{e}</span>' for e in extra]
    return f'<div class="chips">{"".join(items)}</div>'

def stat_card(label, value, sub=""):
    return (f'<div class="card"><div class="stat-label">{label}</div><div class="stat-value">{value}</div>'
            f'<div class="stat-sub">{sub}</div></div>')

def build_app(predictor):
    registry = predictor.registry
    cfg = registry.cfg
    samples = load_yaml("samples.yaml")
    sample_ids = [s["id"] for s in samples["samples"]]
    sample_titles = [s["title"] for s in samples["samples"]]
    splits = split_of()

    def ordered():
        registry.refresh()
        head = [n for n in cfg["headline"] if n in registry.entries]
        return head + [n for n in registry.entries if n not in head]

    def available():
        # presentation tabs only offer models whose checkpoint is on disk (falls back to all if none are)
        names = ordered()
        return [n for n in names if registry[n].available] or names

    def choices():
        return registry.choices(available())

    models = available()
    default = models[0]
    second = models[1] if len(models) > 1 else default
    quiz_model = cfg["quiz_model"] if cfg["quiz_model"] in models else default
    evolution = [n for n in cfg["evolution"] if n in models]

    def predict(model, sample_id, crop, live, upload=None):
        if sample_id is None:
            return predictor.predict_image(model, upload, crop), None
        return (predictor.predict_sample(model, sample_id, crop, force_live=live, write_cache=True),
                load_gt(sample_id, crop))

    with gr.Blocks(title="Mars Terrain Segmentation") as app:
        gr.HTML(f"""<div class="hero"><h1>Mars Terrain Segmentation</h1>
            <p>Pixel-level terrain classes for NASA Curiosity Mastcam images, learned with DeepLabV3+ on the S5Mars dataset.</p>
            <div class="pills"><span class="pill"><b>9</b> terrain classes</span>
            <span class="pill"><b>6,000</b> Mastcam images</span>
            <span class="pill"><b>{len(models)}</b> models loaded</span>
            <span class="pill">running on <b>{predictor.device.type.upper()}</b></span></div></div>""")

        with gr.Tabs():
            # ---------------- Dataset ----------------
            with gr.Tab("🪐 Dataset"):
                ds = dataset.load_or_compute()
                shares, in_images = dataset.class_shares(ds), dataset.image_share(ds)
                n_images = sum(s["images"] for s in ds["splits"].values())
                split_n = {k: ds["splits"][k]["images"] for k in ("train", "val", "test")}
                intro("<b>S5Mars</b>: real images from NASA's Curiosity rover (Mastcam), annotated pixel by pixel "
                      "with nine terrain classes. Every model in this demo was trained on it.")
                gr.HTML('<div class="stats-row">'
                        + stat_card("Images", f"{n_images:,}", "Curiosity Mastcam, left and right camera")
                        + stat_card("Image size", "1200×1200", "training cropped: 512×512<br><br>val & test center-cropped: 1024×1024")
                        + stat_card("Classes", str(NUM_CLASSES), "terrain and rover parts")
                        + stat_card("Split", f"{split_n['train']:,} / {split_n['val']} / {split_n['test']}",
                                    "train / validation / test")
                        + stat_card("Labelled", f"{100 * dataset.labelled_share(ds):.0f}%",
                                    "of pixels; the rest is left unannotated")
                        + stat_card("Easy / hard", f"{ds['subsets'].get('easy', 0):,} / {ds['subsets'].get('hard', 0):,}",
                                    "images split by the dataset authors")
                        + "</div>")

                def class_card(k):
                    name = CLASSES[k]
                    sample_id = dataset.example(ds, name)
                    img = ""
                    if sample_id:
                        image, gt = load_image(sample_id, CROP), load_gt(sample_id, CROP)
                        thumb = Image.fromarray(viz.overlay(image, gt, 0.55, {k})).resize((320, 320), Image.BILINEAR)
                        buf = io.BytesIO()
                        thumb.save(buf, format="JPEG", quality=82)
                        img = f'<img src="data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}" alt="{name}">'
                    width = max(shares[k] / shares.max() * 100, 1.5)
                    return (f'<div class="class-card">{img}<div class="body"><div class="name">'
                            f'<span class="swatch" style="background:{PALETTE[k]}"></span>{name}</div>'
                            f'<div class="desc">{dataset.DESCRIPTIONS[name]}</div>'
                            f'<div class="bar"><span style="width:{width:.0f}%;background:{PALETTE[k]}"></span></div>'
                            f'<div class="nums"><span>{shares[k]:.1f}% of labelled pixels</span>'
                            f'<span>in {in_images[k]:.0f}% of images</span></div></div></div>')

                gr.HTML('<div class="section-title">The nine terrain classes</div>'
                        '<div class="stat-sub" style="margin:0 2px 10px">Each example highlights the class in its color '
                        '(test images, human annotation)</div>'
                        f'<div class="class-grid">{"".join(class_card(k) for k in range(NUM_CLASSES))}</div>')

                gr.HTML('<div class="section-title">Very unbalanced classes</div>')
                share_df = pd.DataFrame({"class": CLASSES, "% of labelled pixels": shares.round(2),
                                         "% of images containing it": in_images.round(1)})
                with gr.Row():
                    gr.BarPlot(share_df, x="class", y="% of labelled pixels", color="class", sort="-y",
                               color_map=dict(zip(CLASSES, PALETTE)), title="Share of labelled pixels", height=320,
                               show_label=False)
                    gr.BarPlot(share_df, x="class", y="% of images containing it", color="class", sort="-y",
                               color_map=dict(zip(CLASSES, PALETTE)), title="Images containing the class", height=320,
                               show_label=False)
                gr.HTML('<div class="card stat-sub">Bedrock alone covers about half of all labelled pixels, while '
                        'rover, trace and hole together make up under 2%. Rare classes are the hardest to learn, '
                        'which is why their IoU is lowest in the Results tab.</div>')

                gr.HTML('<div class="section-title">Sparse labels</div>')
                gap_id = "easy/0384ML0015740290200245E01_DXXX"  # a typical test image: ~43% labelled, 5 classes
                gap_image, gap_gt = load_image(gap_id, CROP), load_gt(gap_id, CROP)
                with gr.Row(equal_height=False):
                    gr.Image(gap_image, label="Mastcam image", interactive=False, height=380)
                    gr.Image(viz.colorize(gap_gt), label="Annotation (black = unlabelled)", interactive=False, height=380)
                    gr.HTML(f'<div class="card"><div class="stat-label">Labelled in this image</div>'
                            f'<div class="stat-value">{100 * (gap_gt != 255).mean():.0f}%</div>'
                            '<div class="stat-sub" style="margin-top:8px">Annotators labelled the regions they were sure '
                            'about and left boundaries and ambiguous areas blank. Training and scoring only use labelled '
                            'pixels, but the models still predict a class for every pixel, so their masks fill these '
                            'gaps.</div></div>')

            # ---------------- Beat the Model ----------------
            with gr.Tab("🎯 Beat the Model"):
                questions = quiz.load_or_build(quiz.confusion_path(registry[quiz_model]))
                q_state = gr.State(0)
                score_state = gr.State({"human": 0, "model": 0, "asked": 0})
                intro(f"What terrain is inside the <b>yellow box</b>? Lock in a guess, then see how you and "
                      f"<b>{registry[quiz_model].label}</b> did against the human annotation. "
                      "The classes this model confuses most come up most often.")
                with gr.Row(equal_height=False):
                    with gr.Column(scale=3):
                        q_patch = gr.Image(show_label=False, interactive=False, height=560,
                                           buttons=["fullscreen"])
                    with gr.Column(scale=2):
                        q_scoreboard = gr.HTML()
                        q_choice = gr.Radio([], label="Your guess", elem_classes="guess")
                        with gr.Row():
                            q_submit = gr.Button("Lock in", variant="primary", size="lg")
                            q_next = gr.Button("Next patch →", size="lg")
                        q_result = gr.HTML()
                with gr.Row(visible=False) as q_reveal:
                    q_context = gr.Image(label="Zoomed patch", interactive=False, height=340)
                    q_gt_view = gr.Image(label="Ground truth (annotation)", interactive=False, height=340)
                    q_model_view = gr.Image(label=f"{registry[quiz_model].label} prediction", interactive=False, height=340)

                def scoreboard(s, k):
                    lead_h = " lead" if s["human"] > s["model"] else ""
                    lead_m = " lead" if s["model"] > s["human"] else ""
                    return (f'<div class="score"><div class="side{lead_h}"><div class="num">{s["human"]}</div>'
                            f'<div class="who">Audience</div></div><div class="vs">VS</div>'
                            f'<div class="side{lead_m}"><div class="num">{s["model"]}</div>'
                            f'<div class="who">{registry[quiz_model].label}</div></div></div>'
                            f'<div class="stat-sub" style="text-align:center;margin-top:8px">Patch {k % len(questions) + 1} '
                            f'of {len(questions)} · {s["asked"]} answered</div>')

                def show_question(k, s):
                    q = questions[k % len(questions)]
                    return (quiz.context(load_image(q["id"], CROP), q),
                            gr.update(choices=[CLASSES[c] for c in q["options"]], value=None),
                            "", gr.update(visible=False), scoreboard(s, k))

                def answer(k, s, guess):
                    if guess is None:
                        return s, gr.update(), '<div class="verdict">Pick a class first.</div>', *([gr.update()] * 4)
                    if s.get("answered") == k:
                        return s, *([gr.update()] * 6)
                    q = questions[k % len(questions)]
                    pred = predictor.predict_sample(quiz_model, q["id"], CROP, write_cache=True)
                    gt = load_gt(q["id"], CROP)
                    model_k, conf, pixel_acc = quiz.model_answer(pred, gt, q)
                    human_ok, model_ok = CLASSES.index(guess) == q["gt"], model_k == q["gt"]
                    s = {"human": s["human"] + human_ok, "model": s["model"] + model_ok, "asked": s["asked"] + 1,
                         "answered": k}
                    mark = lambda ok: '<span class="ok">✔</span>' if ok else '<span class="no">✘</span>'
                    text = (f'<div class="verdict"><div class="truth">It\'s {CLASSES[q["gt"]]}</div>'
                            f'{mark(human_ok)} You said <b>{guess}</b><br>'
                            f'{mark(model_ok)} The model said <b>{CLASSES[model_k]}</b> '
                            f'({100 * conf:.0f}% confident · {100 * pixel_acc:.0f}% of pixels right)'
                            + ("<br>⚠️ placeholder weights" if pred.placeholder else "") + "</div>")
                    return (s, scoreboard(s, k), text, gr.update(visible=True), quiz.patch(pred.image, q),
                            quiz.patch(viz.overlay(pred.image, gt, 0.5), q),
                            quiz.patch(viz.overlay(pred.image, pred.mask, 0.5), q))

                q_outputs = [q_patch, q_choice, q_result, q_reveal, q_scoreboard]
                app.load(show_question, [q_state, score_state], q_outputs)
                q_submit.click(answer, [q_state, score_state, q_choice],
                               [score_state, q_scoreboard, q_result, q_reveal, q_context, q_gt_view, q_model_view])
                q_next.click(lambda k: k + 1, q_state, q_state).then(show_question, [q_state, score_state], q_outputs)

            # ---------------- Explore ----------------
            with gr.Tab("🔭 Explore"):
                intro("Pick a Mastcam image and a model. <b>Click any pixel</b> to see what the model thinks is there.")
                sample_state = gr.State(0)
                pred_state, gt_state = gr.State(None), gr.State(None)
                with gr.Row(equal_height=False):
                    with gr.Column(scale=2, min_width=300):
                        gallery = gr.Gallery([(thumbnail(load_image(i)), t) for i, t in zip(sample_ids, sample_titles)],
                                             show_label=False, columns=3, height=420, allow_preview=False,
                                             object_fit="cover")
                        model = gr.Dropdown(choices(), value=default, label="Model")
                        view = gr.Radio(VIEWS, value="Overlay", label="View")
                        with gr.Accordion("More options", open=False):
                            alpha = gr.Slider(0, 1, 0.5, step=0.05, label="Overlay opacity")
                            classes = gr.CheckboxGroup(CLASSES, value=CLASSES, label="Classes shown")
                            crop = gr.Radio(list(CROPS), value=list(CROPS)[0], label="Input")
                            upload = gr.Image(label="Upload your own image", type="numpy", height=150)
                            live = gr.Checkbox(False, label="Force live inference (ignore cache)")
                    with gr.Column(scale=4):
                        status = gr.HTML()
                        main = gr.Image(show_label=False, interactive=False, height=640, buttons=["fullscreen"])
                        hover = gr.AnnotatedImage(show_label=False, visible=False, height=640,
                                                  color_map=dict(zip(CLASSES, PALETTE)))
                        legend = gr.HTML()
                    with gr.Column(scale=1, min_width=230):
                        score = gr.HTML()
                        inspect = gr.HTML('<div class="card stat-sub">Click the image to see the top-3 class '
                                          'probabilities at that pixel.</div>')
                        ious = gr.Dataframe(label="IoU per class (this image)", interactive=False, max_height=330)

                def run_explore(idx, img, model_name, crop_name, force):
                    sample_id = None if img is not None else sample_ids[idx]
                    pred, gt = predict(model_name, sample_id, CROPS[crop_name], force, img)
                    m = viz.image_metrics(pred.mask, gt)
                    s = (stat_card("Image mIoU", f"{m['mIoU']:.1f}", f"pixel accuracy {m['aAcc']:.1f}%") if m else
                         stat_card("Image mIoU", "–", "no ground truth for uploads"))
                    title = "your upload" if sample_id is None else sample_titles[idx]
                    return pred, gt, chips(pred, registry[model_name], [title]), s, metrics_table(m)

                def render_explore(pred, gt, view_name, a, shown):
                    if pred is None:
                        return gr.update(), gr.update(), ""
                    visible = {CLASSES.index(c) for c in shown}
                    img = pred.image
                    help_text = f'<div class="stat-sub" style="margin-top:6px">{VIEW_HELP[view_name]}</div>' if view_name in VIEW_HELP else ""
                    if view_name == "Hover classes":
                        return (gr.update(visible=False),
                                gr.update(value=(img, [a_ for a_ in viz.annotations(pred.mask) if CLASSES.index(a_[1]) in visible]), visible=True),
                                help_text)
                    if view_name == "Overlay":
                        out = viz.overlay(img, pred.mask, a, visible)
                    elif view_name == "Mask only":
                        out = viz.colorize(pred.mask, visible)
                    elif view_name == "Confidence":
                        out = viz.confidence_map(img, pred.conf, a)
                    elif view_name == "Errors vs ground truth":
                        out = viz.error_map(img, pred.mask, gt) if gt is not None else img
                    else:
                        out = viz.overlay(img, gt, a, visible) if gt is not None else img
                    legend_mask = gt if view_name == "Ground truth" and gt is not None else pred.mask
                    return (gr.update(value=out, visible=True), gr.update(visible=False),
                            viz.legend_html(viz.class_areas(legend_mask), visible) + help_text)

                def inspect_explore(pred, gt, model_name, evt: gr.SelectData):
                    if pred is None:
                        return gr.update()
                    x, y = evt.index[:2]
                    return f'<div class="card">{viz.inspect_html(x, y, [(registry[model_name].label, pred.inspect(x, y))], gt)}</div>'

                run_inputs = [sample_state, upload, model, crop, live]
                run_outputs = [pred_state, gt_state, status, score, ious]
                render_inputs = [pred_state, gt_state, view, alpha, classes]
                render_outputs = [main, hover, legend]

                def pick(evt: gr.SelectData):
                    return evt.index, None

                gallery.select(pick, None, [sample_state, upload]).then(
                    run_explore, run_inputs, run_outputs).then(render_explore, render_inputs, render_outputs)
                for trigger in (upload.upload, model.change, crop.change, live.change):
                    trigger(run_explore, run_inputs, run_outputs).then(render_explore, render_inputs, render_outputs)
                for trigger in (view.change, alpha.release, classes.change):
                    trigger(render_explore, render_inputs, render_outputs)
                main.select(inspect_explore, [pred_state, gt_state, model], inspect)
                app.load(run_explore, run_inputs, run_outputs).then(render_explore, render_inputs, render_outputs)

            # ---------------- Compare ----------------
            with gr.Tab("⚖️ Compare"):
                intro("Two models on the same image, or one model against the human annotation. "
                      "<b>Drag the slider</b> to wipe between them and see exactly where they disagree.")
                cmp_preds = gr.State(None)
                with gr.Row():
                    cmp_sample = gr.Dropdown(list(zip(sample_titles, sample_ids)), value=sample_ids[0], label="Image")
                    model_a = gr.Dropdown(choices(), value=default, label="Model A (left)")
                    model_b = gr.Dropdown(choices(), value=second, label="Model B (right)")
                    wipe = gr.Radio(["A vs B", "A vs ground truth"], value="A vs B", label="Slider shows")
                with gr.Row(equal_height=False):
                    with gr.Column(scale=3):
                        slider = gr.ImageSlider(show_label=False, max_height=680, slider_position=50)
                    with gr.Column(scale=1, min_width=260):
                        cmp_stats = gr.HTML()
                        cmp_inspect = gr.HTML('<div class="card stat-sub">Click any of the images below to '
                                              'see what the model(s) and the ground truth say at that pixel.</div>')
                with gr.Row():
                    img_a = gr.Image(label="Model A", interactive=False, height=320)
                    img_b = gr.Image(label="Model B", interactive=False, height=320)
                    img_d = gr.Image(label="Disagreement (coloured by B's class)", interactive=False, height=320)

                gap = '<div style="height:10px"></div>'

                def run_compare(sample_id, a, b, mode):
                    pa = predictor.predict_sample(a, sample_id, CROP, write_cache=True)
                    gt = load_gt(sample_id, CROP)
                    ova = viz.overlay(pa.image, pa.mask)
                    ma = viz.image_metrics(pa.mask, gt)
                    fmt = lambda m: f"{m['mIoU']:.1f}" if m else "–"
                    if mode == "A vs ground truth":
                        # model A against the human annotation; model B is not used
                        labelled = gt != 255
                        acc = 100 * (pa.mask[labelled] == gt[labelled]).mean() if labelled.any() else float("nan")
                        stats = (stat_card("Pixel accuracy", f"{acc:.0f}%", "of annotated pixels match the ground truth")
                                 + gap + stat_card("Image mIoU · A", fmt(ma), registry[a].label)
                                 + gap + stat_card("Annotated", f"{100 * labelled.mean():.0f}%",
                                                   "of this image has a ground-truth label"))
                        ovg = viz.overlay(pa.image, gt)
                        return ((pa, None, gt), stats, (ova, ovg), gr.update(visible=False), ova,
                                gr.update(value=ovg, label="Ground truth (annotation)"),
                                gr.update(value=viz.error_map(pa.image, pa.mask, gt),
                                          label="Errors · green right, red wrong"))
                    pb = predictor.predict_sample(b, sample_id, CROP, write_cache=True)
                    ovb = viz.overlay(pb.image, pb.mask)
                    mb = viz.image_metrics(pb.mask, gt)
                    agree = 100 * (pa.mask == pb.mask).mean()
                    stats = (stat_card("Pixel agreement", f"{agree:.0f}%", "share of pixels with the same class")
                             + gap + stat_card("Image mIoU · A", fmt(ma), registry[a].label)
                             + gap + stat_card("Image mIoU · B", fmt(mb), registry[b].label))
                    return ((pa, pb, gt), stats, (ova, ovb), gr.update(visible=True), ova,
                            gr.update(value=ovb, label="Model B"),
                            gr.update(value=viz.diff_map(pa.image, pa.mask, pb.mask),
                                      label="Disagreement (coloured by B's class)"))

                def inspect_compare(preds, a, b, evt: gr.SelectData):
                    if preds is None:
                        return gr.update()
                    pa, pb, gt = preds
                    x, y = evt.index[:2]
                    rows = [("A: " + registry[a].label, pa.inspect(x, y))]
                    if pb is not None:
                        rows.append(("B: " + registry[b].label, pb.inspect(x, y)))
                    return '<div class="card">' + viz.inspect_html(x, y, rows, gt) + "</div>"

                cmp_inputs = [cmp_sample, model_a, model_b, wipe]
                cmp_outputs = [cmp_preds, cmp_stats, slider, model_b, img_a, img_b, img_d]
                for c in cmp_inputs:
                    c.change(run_compare, cmp_inputs, cmp_outputs)
                app.load(run_compare, cmp_inputs, cmp_outputs)
                for im in (img_a, img_b, img_d):
                    im.select(inspect_compare, [cmp_preds, model_a, model_b], cmp_inspect)

            # ---------------- Panorama sweep ----------------
            with gr.Tab("🌄 Panorama Sweep", visible=False):
                intro("While parked, Curiosity pans its Mastcam across the scene and shoots overlapping tiles of a mosaic. "
                      "We segment one such sequence tile by tile, in capture order, and play it as a sweep. "
                      "The badge is a simple hazard rule on the bottom half of each view: too much "
                      "<b>sand</b>, <b>rock</b> or <b>holes</b> → CAUTION / NO-GO.")
                with gr.Row(equal_height=True):
                    seq = gr.Dropdown([(s["title"], s["prefix"]) for s in samples["sequences"]],
                                      value=samples["sequences"][0]["prefix"], label="Mastcam sequence", scale=2)
                    vid_model = gr.Dropdown(choices(), value=default, label="Model", scale=2)
                    render_btn = gr.Button("▶ Render sweep", variant="primary", size="lg", scale=1)
                with gr.Accordion("Video options", open=False):
                    with gr.Row():
                        fps = gr.Slider(1, 15, 6, step=1, label="Frames per second")
                        max_frames = gr.Number(0 if predictor.device.type == "cuda" else 24, precision=0,
                                               label="Max frames (0 = all; CPU takes ~5 s per frame)")
                seq_info = gr.HTML()
                with gr.Row(equal_height=False):
                    with gr.Column(scale=3):
                        vid = gr.Video(show_label=False, autoplay=True, loop=True, height=520)
                    with gr.Column(scale=2):
                        trav = gr.HTML()
                        comp_plot = gr.LinePlot(x="frame", y="share (%)", color="class", height=420,
                                                title="Predicted terrain composition per view",
                                                color_map=dict(zip(CLASSES, PALETTE)))

                def describe(prefix):
                    ids = sequence_ids(prefix)
                    counts = pd.Series([splits.get(i, "no split") for i in ids]).value_counts().to_dict()
                    parts = [f'<span class="chip accent">{len(ids)} frames</span>'] + \
                            [f'<span class="chip">{v} {k}</span>' for k, v in counts.items()]
                    return f'<div class="chips">{"".join(parts)}<span class="stat-sub">training frames were seen by the models</span></div>'

                def run_video(prefix, model_name, f, n, progress=gr.Progress()):
                    mp4, meta = video.render(predictor, model_name, prefix, cfg["traversability"], int(f),
                                             int(n) or None, progress=progress)
                    return mp4, video.status_summary(meta), video.timeline(meta)

                def show_cached(prefix, model_name, f, n):
                    # show an already rendered sweep straight away, otherwise wait for "Render sweep"
                    cached = video.load_cached(predictor, model_name, prefix, int(f), int(n) or None)
                    if cached is None:
                        return (None, '<div class="card stat-sub">Not rendered yet for this model and sequence: '
                                'press <b>Render sweep</b>.</div>', None)
                    mp4, meta = cached
                    return mp4, video.status_summary(meta), video.timeline(meta)

                vid_inputs, vid_outputs = [seq, vid_model, fps, max_frames], [vid, trav, comp_plot]
                seq.change(describe, seq, seq_info)
                app.load(describe, seq, seq_info)
                for c in vid_inputs:
                    c.change(show_cached, vid_inputs, vid_outputs)
                app.load(show_cached, vid_inputs, vid_outputs)
                render_btn.click(run_video, vid_inputs, vid_outputs)

            # ---------------- Results ----------------
            with gr.Tab("📊 Results"):
                intro("Test-set scores (1024 center crop, 800 images) for every model we trained, from <code>results/</code>.")
                rows = []
                for name, e in registry.entries.items():
                    if e.metrics and os.path.exists(e.metrics):
                        with open(e.metrics) as f:
                            m = json.load(f)
                        rows.append({"model": e.label, "test mIoU": round(m["mIoU"], 1), "mAcc": round(m["mAcc"], 1),
                                     **{c: round(m["IoU"][c], 1) for c in CLASSES}})
                gr.Dataframe(pd.DataFrame(rows).sort_values("test mIoU", ascending=False), show_label=False,
                             interactive=False)
                with gr.Row(equal_height=False):
                    with gr.Column(scale=3):
                        cm_plot = gr.Plot(show_label=False)
                    with gr.Column(scale=2):
                        cm_model = gr.Dropdown(registry.choices([n for n in models if registry[n].metrics]),
                                               value=default, label="Confusion matrix of")
                        gr.HTML('<div class="card stat-sub">Rows are the true class, columns the prediction, as % of '
                                'each true class. Off-diagonal cells show which terrains get mixed up, '
                                'e.g. rock predicted as bedrock.</div>')
                ablation = repo_path("analysis/results/MS-38/ablation_table.csv")
                if os.path.exists(ablation):
                    table = pd.read_csv(ablation).round(1).rename(columns={
                        "change": "Recipe change (vs ResNet-50 short, 40k)", "rock_IoU": "rock IoU",
                        "rock_to_bedrock_pct": "rock → bedrock %", "delta_mIoU": "Δ mIoU", "delta_rock_IoU": "Δ rock IoU"})
                    gr.Dataframe(table, label="Recipe ablations (MS-38)", interactive=False)

                def confusion_fig(name):
                    path = quiz.confusion_path(registry[name])
                    with plt.style.context("default"):
                        fig, ax = plt.subplots(figsize=(7, 6), facecolor="#ffffff")
                        if not path or not os.path.exists(path):
                            ax.text(0.5, 0.5, "no confusion matrix", ha="center"); ax.axis("off")
                            return fig
                        cm = np.load(path).astype(float)
                        pct = 100 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
                        cmap = LinearSegmentedColormap.from_list("mars", ["#ffffff", "#f8c9ad", "#d9622b", "#7a2e10"])
                        ax.imshow(pct, cmap=cmap, vmin=0, vmax=100)
                        for i in range(NUM_CLASSES):
                            for j in range(NUM_CLASSES):
                                if pct[i, j] >= 1:
                                    ax.text(j, i, f"{pct[i, j]:.0f}", ha="center", va="center", fontsize=12,
                                            color="#ffffff" if pct[i, j] > 55 else "#2b2e35")
                        ax.set_xticks(range(NUM_CLASSES), CLASSES, rotation=45, ha="right")
                        ax.set_yticks(range(NUM_CLASSES), CLASSES)
                        ax.set_xlabel("predicted", fontsize=14); ax.set_ylabel("ground truth", fontsize=14)
                        ax.tick_params(labelsize=13)
                        ax.set_title(registry[name].label, fontsize=16)
                        for spine in ax.spines.values():
                            spine.set_visible(False)
                        fig.tight_layout()
                    return fig

                cm_model.change(confusion_fig, cm_model, cm_plot)
                app.load(confusion_fig, cm_model, cm_plot)

            # ---------------- Project story ----------------
            with gr.Tab("🧭 Project Story", visible=False):
                intro("The models we built, in the order we built them, on the same image.")
                with gr.Row(equal_height=True):
                    story_sample = gr.Dropdown(list(zip(sample_titles, sample_ids)), value=sample_ids[0],
                                               label="Image", scale=2)
                    step = gr.Slider(1, max(len(evolution), 2), evolution.index(default) + 1 if default in evolution else 1,
                                     step=1, label="Step", scale=3, interactive=len(evolution) > 1)
                    play = gr.Button("▶ Play", scale=1, size="lg")
                timer = gr.Timer(2.0, active=False)
                with gr.Row(equal_height=False):
                    with gr.Column(scale=3):
                        story_img = gr.Image(interactive=False, height=600, show_label=False)
                    with gr.Column(scale=2):
                        story_text = gr.HTML()
                        story_plot = gr.LinePlot(x="step", y="test mIoU", title="Test mIoU of every model in the project",
                                                 height=280, y_lim=[40, 85])

                def story_frame(sample_id, k):
                    if not evolution:
                        return None, '<div class="card">No project-story model has a checkpoint yet.</div>', None
                    k = min(int(k), len(evolution))
                    entry = registry[evolution[k - 1]]
                    pred = predictor.predict_sample(entry.name, sample_id, CROP, write_cache=True)
                    m = viz.image_metrics(pred.mask, load_gt(sample_id, CROP))
                    prev = registry[evolution[k - 2]].test_miou if k > 1 else None
                    miou = entry.test_miou
                    delta = (f'<span class="{"ok" if miou >= prev else "no"}">{miou - prev:+.1f}</span> vs previous step'
                             if miou is not None and prev is not None else "")
                    text = (f'<div class="verdict"><div class="stat-label">Step {k} of {len(evolution)}</div>'
                            f'<div class="truth">{entry.label}</div><div class="stat-sub">{entry.note}</div></div>'
                            '<div style="height:10px"></div>'
                            + stat_card("Test mIoU", f"{miou:.1f}" if miou is not None else "–", delta)
                            + '<div style="height:10px"></div>'
                            + stat_card("This image", f"{m['mIoU']:.1f}" if m else "–", "mIoU"))
                    rows = [{"step": i + 1, "test mIoU": registry[n].test_miou, "model": registry[n].label}
                            for i, n in enumerate(cfg["evolution"]) if n in registry.entries and registry[n].test_miou is not None]
                    return viz.overlay(pred.image, pred.mask, 0.55), text, pd.DataFrame(rows)

                def tick(k):
                    return int(k) % max(len(evolution), 1) + 1

                def toggle(active):
                    return gr.Timer(active=not active), "⏸ Pause" if not active else "▶ Play", not active

                playing = gr.State(False)
                step.change(story_frame, [story_sample, step], [story_img, story_text, story_plot])
                story_sample.change(story_frame, [story_sample, step], [story_img, story_text, story_plot])
                play.click(toggle, playing, [timer, play, playing])
                timer.tick(tick, step, step)
                app.load(story_frame, [story_sample, step], [story_img, story_text, story_plot])

            # ---------------- Checkpoints (debugging) ----------------
            with gr.Tab("🛠 Checkpoints", visible=False):
                missing = [registry[n].label for n in ordered() if not registry[n].available]
                gr.Markdown("Debugging only. The other tabs list just the models whose checkpoint is on disk."
                            + (f"\n\nNo checkpoint (hidden elsewhere): {', '.join(missing)}." if missing else "")
                            + "\n\nAny `.pth` saved by `train.py` / `train_ssl.py` works: drop it in `demo/checkpoints/` "
                            "(file names in `demo/models.yaml`) and rescan, or load it by path.")
                ckpt_path = gr.Textbox(label="Checkpoint path", placeholder="runs/my_run/best.pth")
                with gr.Row():
                    add_btn = gr.Button("Load checkpoint")
                    refresh_btn = gr.Button("Rescan folders")
                ckpt_msg = gr.Markdown()
                ckpt_table = gr.Dataframe(interactive=False)

                def table():
                    return pd.DataFrame([{"name": n, "label": e.label, "available": e.available,
                                          "path": os.path.relpath(e.checkpoint, repo_path("."))}
                                         for n, e in registry.entries.items()])

                def updated(msg):
                    ch = choices()
                    return (msg, table(), *(gr.update(choices=ch) for _ in range(4)))

                def add(path):
                    try:
                        return updated(f"Added **{registry.add(path)}**.")
                    except FileNotFoundError as e:
                        return updated(f"Not found: `{e}`")

                dropdowns = [model, model_a, model_b, vid_model]
                add_btn.click(add, ckpt_path, [ckpt_msg, ckpt_table, *dropdowns])
                refresh_btn.click(lambda: updated("Rescanned."), None, [ckpt_msg, ckpt_table, *dropdowns])
                app.load(table, None, ckpt_table)
    return app

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    predictor = Predictor(Registry(), args.device)
    build_app(predictor).queue().launch(server_name=args.host, server_port=args.port, share=args.share,
                                        theme=THEME, css=CSS, js=FORCE_LIGHT)
