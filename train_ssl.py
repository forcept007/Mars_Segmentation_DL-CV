import argparse
import json
import logging
import os
import random
import time
import copy
import subprocess
import hashlib

import numpy as np
import torch
import yaml
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

import train
from sam_mix import get_mix_loader, mix_batch

from data import NUM_CLASSES, CLASSES, DATA_ROOT, resolve_train_label_dir
from evaluate import evaluate
from models import build_model
from method1 import (ClassAdaptiveThreshold, ConservativeClassThreshold, guard_logits,
                     trace_conflict_mask, gap_loss_weights, gt_loss_weights,
                     FrozenPixelReliability, gap_only_weights)

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
parser.add_argument("--stop-after", type=int)

def ssl_loss(student_weak: torch.Tensor, student_strong: torch.Tensor, teacher_weak: torch.Tensor, label: torch.Tensor, cfg,
             label_strong: torch.Tensor | None = None, class_thresholds=None, rejection=None, reliability=None):
    # label: ground truth for the weak view (L_sup). label_strong: ground truth aligned with the strong view,
    # which differs from label after SAM-Mix/CutMix pastes partner pixels; None means the views share geometry.
    # Converting float16 tensors to float32 for loss computation to avoid NaNs
    student_weak = student_weak.float()
    student_strong = student_strong.float()
    teacher_weak = teacher_weak.float()

    if label_strong is None:
        label_strong = label
    unlabeled = label_strong == 255
    # unsup_pixels: "unlabeled" = teacher targets on annotation gaps only; "all" = teacher targets on every pixel;
    # "all_gt" = every pixel, with ground truth as the hard target wherever the strong view is labeled, so the
    # teacher never overrides a known label (it cannot learn a class the teacher does not already predict otherwise)
    unsup_pixels = cfg.get("unsup_pixels", "unlabeled")
    if unsup_pixels not in ("unlabeled", "all", "all_gt"):
        raise ValueError(f"Unknown unsup_pixels: {unsup_pixels!r}")
    gt_strong = ~unlabeled if unsup_pixels == "all_gt" else torch.zeros_like(unlabeled)
    if unsup_pixels == "all":
        unlabeled = torch.ones_like(unlabeled)
    labeled = label != 255
    gt_weights = cfg.get("gt_class_weights")
    if labeled.any():
        if gt_weights:
            weak_ce = F.cross_entropy(student_weak, label, ignore_index=255, reduction="none")
            L_sup = (weak_ce * gt_loss_weights(label, gt_weights)).sum() / labeled.sum()
        else:
            L_sup = F.cross_entropy(student_weak, label, ignore_index=255)
    else:
        L_sup = student_weak.sum() * 0.0

    teacher_weak, blocked = guard_logits(teacher_weak, label_strong, cfg.get("gap_exclude"), CLASSES)
    prob = teacher_weak.softmax(dim=1)
    conf, pseudo = prob.max(dim=1)

    if class_thresholds is None:
        hard_threshold = cfg["t_hard"]
    else:
        hard_threshold = class_thresholds[pseudo]

    hard_mask = unlabeled & (conf > hard_threshold)
    soft_mask = unlabeled & (conf < cfg["t_soft"])
    if not cfg.get("pseudo_enabled", True):
        hard_mask.zero_()
        soft_mask.zero_()
    rejection_stats = {}
    if rejection is not None:
        rejected = rejection.bool() & (label_strong == 255)
        for name, mask in (("trace_rejected", rejected), ("trace_rejected_hard", rejected & hard_mask),
                           ("trace_rejected_soft", rejected & soft_mask)):
            rejection_stats[name] = torch.bincount(pseudo[mask], minlength=student_weak.shape[1])
        hard_mask &= ~rejected
        soft_mask &= ~rejected
    num_pixels = unlabeled.numel()
    pixel_weights = (gap_loss_weights(pseudo, label_strong, cfg["gap_class_weights"])
                     if cfg.get("gap_class_weights") else None)
    if reliability is not None:
        factor = gap_only_weights(reliability.detach(), label_strong)
        pixel_weights = factor if pixel_weights is None else pixel_weights * factor

    log_p = F.log_softmax(student_strong, dim=1)

    target = torch.where(gt_strong, label_strong, pseudo)
    hard = F.nll_loss(log_p, target, reduction='none')
    if gt_weights:
        hard = hard * torch.where(gt_strong, gt_loss_weights(label_strong, gt_weights), 1.0)
    if pixel_weights is not None:
        hard = hard * pixel_weights
    hard = (hard * (hard_mask | gt_strong)).sum() / num_pixels

    soft = -(prob * log_p).sum(dim=1)
    if pixel_weights is not None:
        soft = soft * pixel_weights
    soft = (soft * soft_mask).sum() / num_pixels

    # Compute the loss
    loss = L_sup + cfg['lambda_u'] * (hard + cfg['lambda_s'] * soft)

    # Return the number of pixels per class per label
    num_classes = teacher_weak.shape[1]
    stats = {"unlabeled": torch.bincount(pseudo[unlabeled], minlength=num_classes),
             "hard": torch.bincount(pseudo[hard_mask], minlength=num_classes),
             "soft": torch.bincount(pseudo[soft_mask], minlength=num_classes),
             "both": torch.bincount(pseudo[hard_mask & soft_mask], minlength=num_classes),
             "blocked": blocked,
             "labeled": torch.bincount(label[labeled], minlength=num_classes)}

    stats.update(rejection_stats)
    if gt_weights:
        for name, labels, mask in (("gt_upweighted_weak", label, labeled),
                                   ("gt_upweighted_strong", label_strong, gt_strong)):
            selected = mask & (gt_loss_weights(labels, gt_weights) > 1)
            stats[name] = torch.bincount(labels[selected], minlength=num_classes)
    if pixel_weights is not None:
        selected = pixel_weights < 1
        for name, mask in (("gap_downweighted", selected),
                           ("gap_downweighted_hard", selected & hard_mask),
                           ("gap_downweighted_soft", selected & soft_mask)):
            stats[name] = torch.bincount(pseudo[mask], minlength=num_classes)
    return (loss, stats)

# ms-22 AugIN-σ. Augment Instance Normalization seeks to exchange either the mean
# or standard deviation between two images, which generates augmented images for
# more robust training. AugIN-μ exchanges the mean between images while AugIN-σ
# exchanges the standard deviation. Refer to equation (5) in the paper.
def augin(x: torch.Tensor, mode: str, eps: float = 1e-6):
    # Set mode for augment instance normalization (sigma in the paper)
    if mode == 'none':
        return x

    # Find the mean intensity and σ over all images in the batch, for each channel (8x3 = 24)
    mean = x.mean(dim=(2, 3), keepdim=True)
    stddev = x.std(dim=(2, 3), keepdim=True) + eps
    # Randomly permute the images in the batch
    perm = torch.randperm(x.shape[0], device=x.device)
    # Normalize the images in the tensor
    x_norm = (x - mean) / stddev
    if mode == 'sigma':
        # Exhange the stddev and return the augmented images
        return (stddev[perm] * x_norm) + mean
    if mode == 'mu':
        # Exhange the mean and return the augmented images
        return (stddev * x_norm) + mean[perm]
    if mode == 'both':
        # Exhange both the mean and stddev and return the augmented images
        return (stddev[perm] * x_norm) + mean[perm]

    raise ValueError(f'Unkown AugIN mode: {mode!r}')

def ema_momentum(iteration: int, ema_max: float = 0.996):
    # iteration is how many optimizer steps training has taken so far.
    # It's the same counter that train.py already uses for the learning rate schedule.

    # ema_max is a percentage cap of how much the teacher keeps of itself during training.
    # In S^5Mars, the teacher-student model uses a cap of 0.996
    return min(1 - 1 / (iteration + 1), ema_max)

def ema_update(teacher: torch.nn.Module, student: torch.nn.Module, m: float):
    with torch.no_grad():
        # Applying the update value returned from ema_momentum to the weights of teacher and student
        for teacher_w, student_w in zip(teacher.parameters(), student.parameters()):
            teacher_w.copy_(teacher_w * m + (1 - m) * student_w.detach())

        # Applying the update value returned from ema_momentum to the buffers of teacher and student
        for teacher_b, student_b in zip(teacher.buffers(), student.buffers()):
            teacher_b.copy_(teacher_b * m + (1 - m) * student_b.detach())

def zero_counts(device):
    # Per-class pixel counters for one log window, one per key of the stats returned by ssl_loss
    return {key: torch.zeros(NUM_CLASSES, device=device, dtype=torch.long)
            for key in ("unlabeled", "hard", "soft", "both", "blocked", "labeled")}

class DriftMonitor:
    # MS-68 step 3: flags a class whose share of the gap pseudo-labels suddenly jumps, so drift shows up during a run.
    # Shares are measured over windows of `window` iterations. A class is flagged when its share is above `ratio` times
    # its own median share over the previous `history` windows and above `min_share`, once `warmup` iterations have
    # passed. The baseline is the class's own history, not its labeled share: the gaps are mostly ground, so soil sits far
    # above its labeled share all run long. Replayed on MS-60's coverage.jsonl this flags trace at 46k, rock at 87k, sand
    # at 99k and rover at 116k, and never soil. The same rule runs on "blocked" (gap_exclude), so a guarded run still warns.
    def __init__(self, start, window=1000, history=10, ratio=2.0, min_share=0.005, warmup=20000):
        self.window, self.history, self.ratio, self.min_share, self.warmup = window, history, ratio, min_share, warmup
        self.start = start                                   # first iteration of the open window
        self.acc = {key: np.zeros(NUM_CLASSES) for key in ("unlabeled", "blocked", "labeled")}
        self.past = {"gap": [], "blocked": []}               # shares of the last `history` closed windows

    def update(self, done, counts):
        # counts: per-class lists for one log window (keys of zero_counts). Returns None while the window is still open,
        # otherwise (shares, alerts) for the window that just closed.
        for key in self.acc:
            self.acc[key] += np.asarray(counts.get(key, 0), dtype=float)
        if done - self.start < self.window:
            return None
        acc = self.acc
        self.start, self.acc = done, {key: np.zeros(NUM_CLASSES) for key in acc}
        gap_total = acc["unlabeled"].sum()
        if gap_total == 0:
            return None
        shares = {"gap": acc["unlabeled"] / gap_total, "blocked": acc["blocked"] / gap_total,
                  "labeled": acc["labeled"] / max(acc["labeled"].sum(), 1)}
        alerts = []
        for kind, what in (("gap", "of the gap pseudo-labels"), ("blocked", "of gap pixels blocked by gap_exclude")):
            share, past = shares[kind], self.past[kind]
            if done >= self.warmup and len(past) == self.history:
                base = np.median(past, axis=0)
                for c in np.flatnonzero((share > self.min_share) & (share > self.ratio * base)):
                    alerts.append(f"drift at iter {done}: {CLASSES[c]} is {100 * share[c]:.2f}% {what}, up from a median "
                                  f"of {100 * base[c]:.2f}% over the previous {self.history} windows "
                                  f"(labeled share {100 * shares['labeled'][c]:.2f}%)")
            past.append(share)
            del past[:-self.history]
        return shares, alerts

    def state_dict(self):
        return {"start": self.start, "acc": {k: v.tolist() for k, v in self.acc.items()},
                "past": {k: [s.tolist() for s in v] for k, v in self.past.items()}}

    def load_state_dict(self, state):
        self.start = state["start"]
        self.acc = {k: np.array(v, dtype=float) for k, v in state["acc"].items()}
        self.past = {k: [np.array(s, dtype=float) for s in v] for k, v in state["past"].items()}


def main():
    # First ~30 lines are copied over from train.py to build the student model
    args = parser.parse_args()
    cfg = train.load_config(args.config, args.set)
    save_dir = cfg.get("save_dir") or os.path.join("runs", os.path.splitext(os.path.basename(args.config))[0])
    os.makedirs(save_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(os.path.join(save_dir, "train.log")), logging.StreamHandler()])
    log = logging.getLogger()
    config_path = os.path.join(save_dir, "config.yaml")
    if os.path.exists(config_path):
        with open(config_path) as f:
            if yaml.safe_load(f) != cfg:
                raise RuntimeError(f"Run configuration differs from {config_path}; use a new save_dir")
    else:
        if os.path.exists(os.path.join(save_dir, "last.pth")):
            raise RuntimeError("Checkpoint exists without a locked config.yaml")
        with open(config_path, "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
    git_commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    log.info(f"seed {cfg['seed']} git_commit {git_commit}")
    log.info(json.dumps(cfg))

    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = True

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device("mps" if torch.backends.mps.is_available() else device)
    use_amp = cfg["amp"] and device.type == "cuda"
    log.info(f"device {device}, amp {use_amp}")

    train_loader, val_loader = train.build_loaders(cfg["data"], pin_memory=device.type == "cuda")
    if cfg['data'].get('train_label_dir') or cfg['data'].get('label_dir'):
        label_dir = resolve_train_label_dir(cfg['data'].get('root') or DATA_ROOT,
                                            cfg['data'].get('train_label_dir'), cfg['data'].get('label_dir'))
        if not os.path.isdir(label_dir):
            raise FileNotFoundError(f"train_label_dir does not exist: {label_dir}")
        missing = [sample_id for sample_id in train_loader.dataset.ids
                   if not os.path.isfile(os.path.join(label_dir, sample_id + '.png'))]
        if missing:
            raise FileNotFoundError(f"train_label_dir is incomplete: {len(missing)} train entries missing; "
                                    f"first: {missing[0]}")

    # Load SamMix dataset
    mix = cfg['ssl']['mix']
    if mix != 'none':
        if mix == 'sam_mix':
            if not cfg['ssl']['sam_root']:
                raise ValueError('Set sam_root in ssl_s5mars.yaml')
            sam_root = os.path.expanduser(cfg['ssl']['sam_root'])
            transform_args = cfg['ssl']['object_transform']
        else:
            sam_root = None
            transform_args = dict(max_angle=0.0, scale_range=(1.0,1.0), flip_p=0.0)

        if not cfg['data']['root']:
            root = DATA_ROOT
        else:
            root = cfg['data']['root']
        train_loader = get_mix_loader(batch=cfg['data']['batch_size'], num_workers=cfg['data']['num_workers'],
                                      sam_root=sam_root, root=root, scale_range=cfg['data']['scale_range'],
                                      min_pixels=cfg['ssl']['min_pixels'], sigma=cfg['ssl']['mask_sigma'],
                                      pin_memory=(device.type == "cuda"),
                                      train_label_dir=cfg['data'].get('train_label_dir'),
                                      label_dir=cfg['data'].get('label_dir'))

    # Building the student and teacher. Teacher should start as a copy of the student and then is
    # updated with the exponentional moving average (EMA)
    student = build_model(cfg["model"]).to(device)
    teacher = copy.deepcopy(student)
    teacher.requires_grad_(False)
    teacher.eval()

    method1_cfg = cfg.get("method1", {})
    method1_enabled = method1_cfg.get("enabled", False)
    threshold_class = {"original": ClassAdaptiveThreshold,
                       "conservative": ConservativeClassThreshold}.get(method1_cfg.get("variant", "original"))
    if method1_enabled and threshold_class is None:
        raise ValueError(f"Unknown Method 1 variant: {method1_cfg['variant']}")
    threshold_args = dict(
            num_classes=NUM_CLASSES,
            device=device,
            momentum=method1_cfg["momentum"],
            alpha=method1_cfg["alpha"],
            initial_threshold=method1_cfg["initial_threshold"],
            min_threshold=method1_cfg["min_threshold"],
            max_threshold=method1_cfg["max_threshold"],
        ) if method1_enabled else {}
    if method1_enabled and threshold_class is ConservativeClassThreshold:
        threshold_args["min_pixels"] = method1_cfg["min_pixels"]
    threshold_manager = threshold_class(**threshold_args) if method1_enabled else None

    optim_cfg, sched = cfg["optim"], cfg["schedule"]
    groups = student.param_groups(optim_cfg["head_lr_mult"])
    optim_name = optim_cfg.get("name", "sgd").lower()
    if optim_name == "adamw":
        optimizer = torch.optim.AdamW(groups, lr=optim_cfg["lr"], betas=(0.9, 0.999),
                                      weight_decay=optim_cfg["weight_decay"])
    elif optim_name == "sgd":
        optimizer = torch.optim.SGD(groups, lr=optim_cfg["lr"], momentum=optim_cfg["momentum"],
                                    weight_decay=optim_cfg["weight_decay"])
    else:
        raise ValueError(f"Unknown optimizer: {optim_name}")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    writer = SummaryWriter(os.path.join(save_dir, "tb"))

    # Copying the rest of the training loop from train.py, now with student and teacher models
    # infused in the training loop
    start_iter, best_t_miou, best_t_iter, best_s_miou, best_s_iter = 0, 0.0, 0, 0.0, 0
    last_path = os.path.join(save_dir, "last.pth")
    continuation = cfg.get("continuation", {})
    source_iter = 0
    load_path = last_path if os.path.exists(last_path) else continuation.get("checkpoint")
    saved_reliability = None
    monitor_state = None
    if load_path:
        ckpt = torch.load(load_path, map_location=device, weights_only=False)
        student.load_state_dict(ckpt["student"])
        teacher.load_state_dict(ckpt["teacher"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if threshold_manager is not None:
            if "method1_thresholds" not in ckpt:
                raise RuntimeError(
                    "Existing checkpoint has no Method 1 threshold state. "
                    "Use a fresh save_dir for Method 1."
                )
            threshold_manager.load_state_dict(ckpt["method1_thresholds"])
        if ckpt["scaler"]:
            scaler.load_state_dict(ckpt["scaler"])
        if os.path.exists(last_path):
            monitor_state = ckpt.get("drift_monitor")
            saved_reliability = ckpt.get("pixel_reliability")
            source_iter = ckpt.get("source_iter", 0)
            start_iter, best_t_miou, best_t_iter = ckpt["iter"], ckpt["best_t_miou"], ckpt["best_t_iter"]
            best_s_miou, best_s_iter = ckpt["best_s_miou"], ckpt["best_s_iter"]
        else:
            source_iter = ckpt.get("source_iter", 0) + ckpt["iter"]
            if source_iter != continuation["expected_iter"]:
                raise ValueError(f"Expected source iteration {continuation['expected_iter']}, got {source_iter}")
        log.info(f"loaded {load_path}; local iter {start_iter}, source iter {source_iter}, "
                    f"lr {train.poly_lr(optim_cfg['lr'], start_iter, sched['max_iters'], optim_cfg['poly_power']):.8g}")
        del ckpt

    reliability_cfg = cfg.get("pixel_reliability", {})
    reliability_module = None
    if reliability_cfg.get("enabled", False):
        if cfg.get("trace_filter", {}).get("enabled"):
            raise ValueError("Reliability experiments require Trace filtering disabled")
        if os.path.exists(last_path) and saved_reliability is None:
            raise ValueError("Missing reliability reference in resumed checkpoint")
        reliability_module = FrozenPixelReliability(teacher, reliability_cfg, saved_reliability)
    del saved_reliability

    trace_cfg = cfg.get("trace_filter", {})
    anchor = None
    if trace_cfg.get("enabled", False):
        if mix != "cutmix":
            raise ValueError("Trace filtering currently requires CutMix")
        anchor = copy.deepcopy(teacher)
        anchor_state = torch.load(trace_cfg["anchor"], map_location="cpu", weights_only=False)
        if anchor_state["iter"] != 25000:
            raise ValueError("Trace anchor must be the 25k checkpoint")
        anchor.load_state_dict(anchor_state["model"])
        anchor.eval()
        del anchor_state

    monitor_cfg = dict(cfg["ssl"].get("drift_monitor") or {})
    drift_monitor = None
    if monitor_cfg.pop("enabled", True):
        drift_monitor = DriftMonitor(start_iter, **monitor_cfg)
        if monitor_state is not None:
            drift_monitor.load_state_dict(monitor_state)

    max_iters = sched["max_iters"]
    stop_iter = sched["stop_iter"] or max_iters
    if args.stop_after is not None:
        if not start_iter <= args.stop_after <= stop_iter:
            raise ValueError("Runtime stop must lie between the restored step and configured limit")
        stop_iter = args.stop_after
    batches = train.forever(train_loader)
    student.train()
    loss_sum, window, window_start = torch.zeros((), device=device), 0, time.time()
    counts = zero_counts(device)
    if anchor is not None:
        for key in ("trace_rejected", "trace_rejected_hard", "trace_rejected_soft"):
            counts[key] = torch.zeros(NUM_CLASSES, device=device, dtype=torch.long)
    if cfg["ssl"].get("gap_class_weights"):
        for key in ("gap_downweighted", "gap_downweighted_hard", "gap_downweighted_soft"):
            counts[key] = torch.zeros(NUM_CLASSES, device=device, dtype=torch.long)
    if cfg["ssl"].get("gt_class_weights"):
        for key in ("gt_upweighted_weak", "gt_upweighted_strong"):
            counts[key] = torch.zeros(NUM_CLASSES, device=device, dtype=torch.long)
    if reliability_module is not None:
        counts["reliability_sum"] = torch.zeros(NUM_CLASSES, device=device)
    for it in range(start_iter, stop_iter):
        lr = train.poly_lr(optim_cfg["lr"], it, max_iters, optim_cfg["poly_power"])
        for group in optimizer.param_groups:
            group["lr"] = lr * group["lr_mult"]

        batch = next(batches)
        x, y = batch[0].to(device), batch[1].to(device)
        x_strong = augin(x, cfg['ssl']['strong_aug'])
        if it < continuation.get("record_input_steps", 0):
            digest = hashlib.sha256()
            for value in (x, y, x_strong, batch[2]):
                digest.update(value.detach().cpu().contiguous().numpy().tobytes())
            with open(os.path.join(save_dir, "input_checks.jsonl"), "a") as file:
                file.write(json.dumps({"iter": it, "sha256": digest.hexdigest()}) + "\n")

        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            if reliability_module is not None:
                reliability_module.refresh(teacher, it + source_iter)
            teacher_logits = teacher(x)
            reference_logits = (reliability_module.reference(x) if reliability_module is not None and
                                reliability_module.active(it + source_iter) else None)
            rejection = (trace_conflict_mask(anchor, teacher, x, teacher_logits,
                                             trace_cfg["confidence_threshold"]) & (y == 255)
                         if anchor is not None else None)

        class_thresholds = None
        if threshold_manager is not None:
            with torch.no_grad():
                teacher_prob = teacher_logits.float().softmax(dim=1)
                teacher_conf, teacher_pred = teacher_prob.max(dim=1)
                threshold_manager.update(
                    confidence=teacher_conf,
                    prediction=teacher_pred,
                    valid_mask=(y == 255),
                )
            if it + source_iter >= method1_cfg["warmup_iters"]:
                class_thresholds = threshold_manager.thresholds.clone()

        y_strong = None
        if reference_logits is not None:
            teacher_logits = torch.cat((teacher_logits, reference_logits), 1)
            del reference_logits
        if mix != "none":
            sam = batch[2].to(device)
            if rejection is None:
                x_strong, teacher_logits, y_strong = mix_batch(x_strong, teacher_logits, y, sam, **transform_args)
            else:
                x_strong, teacher_logits, y_strong, rejection = mix_batch(
                    x_strong, teacher_logits, y, sam, rejection=rejection, **transform_args)

        reliability = None
        if teacher_logits.shape[1] == 2 * NUM_CLASSES:
            teacher_logits, reference_logits = teacher_logits.split(NUM_CLASSES, 1)
            reliability = reliability_module.weights(teacher_logits, reference_logits)
            teacher_logits = teacher_logits.contiguous()
            del reference_logits

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss, stats = ssl_loss(student_weak=student(x), student_strong=student(x_strong), teacher_weak=teacher_logits,
                                   label=y, cfg=cfg['ssl'], label_strong=y_strong,
                                   class_thresholds=class_thresholds, rejection=rejection, reliability=reliability)
        if reliability_module is not None:
            labels = y if y_strong is None else y_strong
            guarded, _ = guard_logits(teacher_logits.float(), labels, cfg['ssl'].get('gap_exclude'), CLASSES)
            pred = guarded.argmax(1)
            values = torch.ones_like(labels, dtype=torch.float) if reliability is None else reliability
            stats['reliability_sum'] = torch.bincount(pred[labels == 255], weights=values[labels == 255], minlength=NUM_CLASSES)
            del guarded, pred, values

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at iteration {it+1}")
        scaler.step(optimizer)
        scaler.update()

        # Update the teacher
        m = ema_momentum(it + source_iter, cfg['ssl']['ema_max'])
        ema_update(teacher, student, m)

        loss_sum += loss.detach()
        for key in counts:
            counts[key] += stats[key]
        window += 1
        done = it + 1

        if done % sched["log_interval"] == 0:
            avg_loss = loss_sum.item() / window
            sec_per_iter = (time.time() - window_start) / window
            log.info(f"iter {done}/{max_iters} loss {avg_loss:.4f} lr {lr:.8g} {sec_per_iter:.2f}s/it "
                        f"eta {sec_per_iter * (stop_iter - done) / 3600:.1f}h mem {train.gpu_memory_gb(device):.1f}GB")
            writer.add_scalar("train/loss", avg_loss, done)
            writer.add_scalar("train/lr", lr, done)
            writer.add_scalar("train/sec_per_iter", sec_per_iter, done)
            loss_sum, window, window_start = torch.zeros((), device=device), 0, time.time()

            cpu_counts = {key: value.tolist() for key, value in counts.items()}
            with open(os.path.join(save_dir, "coverage.jsonl"), "a") as f:
                f.write(json.dumps({"iter": done, **cpu_counts}) + "\n")

                for key in cpu_counts:
                    if key in ("unlabeled", "blocked", "labeled"):
                        continue
                    for i, c in enumerate(CLASSES):
                        if key.startswith("gt_upweighted_"):
                            writer.add_scalar(f"supervision/{key}/{c}", cpu_counts[key][i], done)
                            continue
                        if cpu_counts["unlabeled"][i] == 0:
                            continue
                        share = cpu_counts[key][i] / cpu_counts["unlabeled"][i]
                        writer.add_scalar(f"coverage/{key}/{c}", share, done)

            gap_total = sum(cpu_counts["unlabeled"])
            for i, c in enumerate(CLASSES):
                if cpu_counts["blocked"][i] and gap_total:
                    writer.add_scalar(f"coverage/blocked/{c}", cpu_counts["blocked"][i] / gap_total, done)
            if drift_monitor is not None:
                closed = drift_monitor.update(done, cpu_counts)
                if closed is not None:
                    shares, alerts = closed
                    for kind in ("gap", "labeled", "blocked"):
                        if kind == "blocked" and not shares[kind].any():
                            continue
                        for c, value in zip(CLASSES, shares[kind]):
                            writer.add_scalar(f"drift/{kind}_share/{c}", value, done)
                    for alert in alerts:
                        log.warning(alert)

            counts = {key: torch.zeros_like(value) for key, value in counts.items()}
            if threshold_manager is not None:
                thresholds = threshold_manager.thresholds.detach().cpu().tolist()
                active = it + source_iter >= method1_cfg["warmup_iters"]
                for class_name, tau in zip(CLASSES, thresholds):
                    writer.add_scalar(f"method1/threshold/{class_name}", tau, done,)
                with open(os.path.join(save_dir, "thresholds.jsonl"), "a") as f:
                    f.write(json.dumps({"iter": done, "active": active, "thresholds": dict(zip(CLASSES, thresholds)),}) + "\n")

        if done % sched["eval_interval"] == 0 or done == stop_iter:
            s_metrics = evaluate(student, val_loader, device)
            t_metrics = evaluate(teacher, val_loader, device)

            if s_metrics["mIoU"] > best_s_miou:
                best_s_miou, best_s_iter = s_metrics["mIoU"], done
                torch.save({"model": student.state_dict(), "model_cfg": cfg["model"], "iter": done,
                            "source_iter": source_iter, "mIoU": best_s_miou},
                            os.path.join(save_dir, "student_best.pth"))

            if t_metrics["mIoU"] > best_t_miou:
                best_t_miou, best_t_iter = t_metrics["mIoU"], done
                torch.save({"model": teacher.state_dict(), "model_cfg": cfg["model"], "iter": done,
                            "source_iter": source_iter, "mIoU": best_t_miou},
                            os.path.join(save_dir, "teacher_best.pth"))

            for name in ("mIoU", "mAcc", "aAcc"):
                writer.add_scalar(f"s_val/{name}", s_metrics[name], done)
                writer.add_scalar(f"t_val/{name}", t_metrics[name], done)
            writer.add_scalar("s_val/rock_IoU", s_metrics["IoU"]["rock"], done)
            writer.add_scalar("t_val/rock_IoU", t_metrics["IoU"]["rock"], done)
            writer.add_scalar("s_val/rock_to_bedrock", s_metrics["rock"]["rock_to_bedrock"], done)
            writer.add_scalar("t_val/rock_to_bedrock", t_metrics["rock"]["rock_to_bedrock"], done)

            with open(os.path.join(save_dir, "s_metrics.jsonl"), "a") as f:
                f.write(json.dumps({"iter": done, **s_metrics}) + "\n")
            log.info(f"student iter {done} val mIoU {s_metrics['mIoU']:.2f} mAcc {s_metrics['mAcc']:.2f} "
                        f"rock IoU {s_metrics['IoU']['rock']:.2f} best mIoU {best_s_miou:.2f} at iter {best_s_iter}")

            with open(os.path.join(save_dir, "t_metrics.jsonl"), "a") as f:
                f.write(json.dumps({"iter": done, **t_metrics}) + "\n")
            log.info(f"teacher iter {done} val mIoU {t_metrics['mIoU']:.2f} mAcc {t_metrics['mAcc']:.2f} "
                        f"rock IoU {t_metrics['IoU']['rock']:.2f} best mIoU {best_t_miou:.2f} at iter {best_t_iter}")

            window_start = time.time()

        if done % sched["save_interval"] == 0 or done % sched["eval_interval"] == 0 or done == stop_iter:
            checkpoint = {"student": student.state_dict(), "teacher": teacher.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                        "model_cfg": cfg["model"], "data_cfg": cfg["data"], "git_commit": git_commit,
                        "seed": cfg["seed"], "iter": done, "source_iter": source_iter,
                        "best_s_miou": best_s_miou, "best_s_iter": best_s_iter,
                        "best_t_miou": best_t_miou, "best_t_iter": best_t_iter}
            if cfg.get("pixel_reliability") is not None:
                checkpoint["runtime"] = {"peak_allocated_gib": torch.cuda.max_memory_allocated()/2**30 if device.type == 'cuda' else 0,
                                         "peak_reserved_gib": torch.cuda.max_memory_reserved()/2**30 if device.type == 'cuda' else 0}
            if threshold_manager is not None:
                checkpoint["method1_thresholds"] = threshold_manager.state_dict()
            if reliability_module is not None:
                checkpoint["pixel_reliability"] = reliability_module.state_dict()
            if drift_monitor is not None:
                checkpoint["drift_monitor"] = drift_monitor.state_dict()
            pending_path = last_path + ".tmp"
            torch.save(checkpoint, pending_path)
            os.replace(pending_path, last_path)
            window_start = time.time()

    writer.close()
    log.info(f"Student finished at iter {stop_iter}; best val mIoU {best_s_miou:.2f} at iter {best_s_iter}")
    log.info(f"Teacher finished at iter {stop_iter}; best val mIoU {best_t_miou:.2f} at iter {best_t_iter}")

if __name__ == "__main__":
    main()
