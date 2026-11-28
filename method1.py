import copy
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset

from data import CLASSES, DATA_ROOT, S5MarsDataset, eval_transform, norm_stats



class ClassAdaptiveThreshold:

    def __init__(self, num_classes: int, momentum: float=0.99, alpha: float=1.0, min_threshold: float=0.4, max_threshold: float=0.7, initial_threshold: float=0.5, device: str='cpu'):
        if not 0 <= momentum < 1:
            raise ValueError('momentum must be in [0, 1)')
        if not min_threshold <= initial_threshold <= max_threshold:
            raise ValueError('initial_threshold must be within threshold bounds')
        self.num_classes = num_classes
        self.momentum = momentum
        self.alpha = alpha
        self.min_threshold = min_threshold
        self.max_threshold = max_threshold
        self.initial_threshold = initial_threshold
        self.thresholds = torch.full((num_classes,), initial_threshold, dtype=torch.float32, device=device)
        self.confidence_ema = torch.full_like(self.thresholds, initial_threshold)
        self.initialized = torch.zeros(num_classes, dtype=torch.bool, device=device)
        self.global_confidence_ema = torch.tensor(initial_threshold, dtype=torch.float32, device=device)
        self.global_initialized = False

    @torch.no_grad()
    def update(self, confidence: torch.Tensor, prediction: torch.Tensor, valid_mask: torch.Tensor):
        confidence = confidence.detach().float()
        prediction = prediction.detach()
        valid_mask = valid_mask.bool()
        valid_conf = confidence[valid_mask]
        if valid_conf.numel() == 0:
            return
        batch_global_mean = valid_conf.mean()
        if not self.global_initialized:
            self.global_confidence_ema.copy_(batch_global_mean)
            self.global_initialized = True
        else:
            self.global_confidence_ema.lerp_(batch_global_mean, 1.0 - self.momentum)
        for c in range(self.num_classes):
            mask = valid_mask & (prediction == c)
            if not mask.any():
                continue
            class_mean = confidence[mask].mean()
            if not self.initialized[c]:
                self.confidence_ema[c] = class_mean
                self.initialized[c] = True
            else:
                self.confidence_ema[c] = self.momentum * self.confidence_ema[c] + (1.0 - self.momentum) * class_mean
        self.thresholds.fill_(self.initial_threshold)
        observed = self.initialized
        temp = self.initial_threshold + self.alpha * (self.confidence_ema[observed] - self.global_confidence_ema)
        self.thresholds[observed] = temp.clamp(min=self.min_threshold, max=self.max_threshold)

    def get_pixel_thresholds(self, prediction: torch.Tensor) -> torch.Tensor:
        return self.thresholds[prediction]

    def state_dict(self):
        return {'thresholds': self.thresholds.clone(), 'confidence_ema': self.confidence_ema.clone(), 'initialized': self.initialized.clone(), 'global_confidence_ema': self.global_confidence_ema.clone(), 'global_initialized': self.global_initialized}

    def load_state_dict(self, state):
        self.thresholds.copy_(state['thresholds'])
        self.confidence_ema.copy_(state['confidence_ema'])
        self.initialized.copy_(state['initialized'])
        self.global_confidence_ema.copy_(state['global_confidence_ema'])
        self.global_initialized = bool(state['global_initialized'])


class ConservativeClassThreshold(ClassAdaptiveThreshold):

    def __init__(self, num_classes, device='cpu', momentum=0.99, alpha=1.0, initial_threshold=0.8, min_threshold=0.8, max_threshold=0.95, min_pixels=1000):
        super().__init__(num_classes, momentum, alpha, min_threshold, max_threshold, initial_threshold, device)
        if min_pixels < 1:
            raise ValueError('min_pixels must be positive')
        self.min_pixels = min_pixels

    @torch.no_grad()
    def update(self, confidence, prediction, valid_mask):
        confidence = confidence.detach().float()
        prediction = prediction.detach()
        valid_mask = valid_mask.bool()
        valid_conf = confidence[valid_mask]
        if valid_conf.numel() == 0:
            return
        mean = valid_conf.mean()
        if self.global_initialized:
            self.global_confidence_ema.lerp_(mean, 1.0 - self.momentum)
        else:
            self.global_confidence_ema.copy_(mean)
            self.global_initialized = True
        for c in range(self.num_classes):
            values = confidence[valid_mask & (prediction == c)]
            if values.numel() < self.min_pixels:
                continue
            class_mean = values.mean()
            if self.initialized[c]:
                self.confidence_ema[c].lerp_(class_mean, 1.0 - self.momentum)
            else:
                self.confidence_ema[c].copy_(class_mean)
                self.initialized[c] = True
        self.thresholds.fill_(self.initial_threshold)
        observed = self.initialized
        delta = (self.confidence_ema[observed] - self.global_confidence_ema).clamp_min(0)
        self.thresholds[observed] = (self.initial_threshold + self.alpha * delta).clamp_(self.min_threshold, self.max_threshold)


def guard_logits(logits, labels, exclude, classes):
    blocked = torch.zeros(logits.shape[1], dtype=torch.long, device=logits.device)
    if not exclude:
        return (logits, blocked)
    if any((name not in classes for name in exclude)) or len(set(exclude)) >= logits.shape[1]:
        raise ValueError(f'Invalid gap_exclude: {exclude}')
    excluded = torch.zeros(logits.shape[1], dtype=torch.bool, device=logits.device)
    excluded[[classes.index(name) for name in exclude]] = True
    gap = labels == 255
    prediction = logits.argmax(1)
    blocked = torch.bincount(prediction[gap & excluded[prediction]], minlength=logits.shape[1])
    return (logits.masked_fill(gap[:, None] & excluded[None, :, None, None], float('-inf')), blocked)


def gap_loss_weights(prediction, labels, class_weights):
    values = torch.ones(len(CLASSES), device=prediction.device)
    for name, weight in class_weights.items():
        if name not in CLASSES or not math.isfinite(weight) or (not 0 <= weight <= 1):
            raise ValueError(f'Invalid gap class weight: {name}={weight}')
        values[CLASSES.index(name)] = weight
    return torch.where(labels == 255, values[prediction], 1.0)


def gt_loss_weights(labels, class_weights):
    values = torch.ones(len(CLASSES), device=labels.device)
    for name, weight in class_weights.items():
        if name not in CLASSES or not math.isfinite(weight) or weight <= 0:
            raise ValueError(f'Invalid GT class weight: {name}={weight}')
        values[CLASSES.index(name)] = weight
    return torch.where(labels == 255, 1.0, values[labels.masked_fill(labels == 255, 0)])


@torch.no_grad()
def trace_conflict_mask(anchor, teacher, image, logits, confidence_threshold=0.8):
    confidence, earlier = anchor(image).float().softmax(1).max(1)
    current = logits.argmax(1)
    candidate = (earlier == 7) & (confidence >= confidence_threshold) & ((current == 3) | (current == 4))
    if not candidate.any():
        return candidate
    earlier_flip = anchor(image.flip(-1)).argmax(1).flip(-1)
    current_flip = teacher(image.flip(-1)).argmax(1).flip(-1)
    return candidate & (earlier_flip == 7) & (current_flip != current)


FEATURE_NAMES = ('confidence', 'logit_confidence', 'margin', 'entropy', 'reference_confidence', 'reference_probability_current', 'current_probability_reference', 'agreement', 'js_divergence', *(f'reference_class_{i}' for i in range(9)))


def pixel_features(current, reference):
    current, reference = (current.float(), reference.float())
    p, q = (current.softmax(1), reference.softmax(1))
    top = p.topk(2, dim=1).values
    confidence, prediction = p.max(1)
    reference_confidence, reference_prediction = q.max(1)
    entropy = -(p * p.clamp_min(1e-07).log()).sum(1)
    entropy = entropy / torch.log(torch.tensor(9.0, device=p.device))
    average = (p + q) / 2
    divergence = (p * (p.clamp_min(1e-07).log() - average.clamp_min(1e-07).log()) + q * (q.clamp_min(1e-07).log() - average.clamp_min(1e-07).log())).sum(1) / 2
    values = [confidence, torch.logit(confidence.clamp(1e-05, 1 - 1e-05)), top[:, 0] - top[:, 1], entropy, reference_confidence, q.gather(1, prediction[:, None]).squeeze(1), p.gather(1, reference_prediction[:, None]).squeeze(1), (prediction == reference_prediction).float(), divergence]
    values.extend(F.one_hot(reference_prediction, 9).unbind(-1))
    return (torch.stack(values, -1), prediction, confidence, p)


class ClassPixelReliability(nn.Module):

    def __init__(self, priors=None, neutral=False):
        super().__init__()
        prior = torch.tensor(priors if priors is not None else [1, 1, 1, 1, 0.25, 0.25, 1, 1, 1], dtype=torch.float32)
        if prior.shape != (9,) or not torch.isfinite(prior).all() or (not ((prior > 0) & (prior <= 1)).all()):
            raise ValueError('Reliability priors must contain nine finite values in (0, 1]')
        self.register_buffer('priors', prior)
        self.register_buffer('mean', torch.zeros(len(FEATURE_NAMES)))
        self.register_buffer('scale', torch.ones(len(FEATURE_NAMES)))
        self.register_buffer('supported', torch.zeros(9, dtype=torch.bool))
        self.weight = nn.Parameter(torch.zeros(9, len(FEATURE_NAMES)))
        self.bias = nn.Parameter(torch.zeros(9) if neutral else torch.logit(prior.clamp(0.01, 0.99)))

    def logits(self, features, prediction):
        features = (features - self.mean) / self.scale
        return (features * self.weight[prediction]).sum(-1) + self.bias[prediction]

    def forward(self, features, prediction):
        return torch.where(self.supported[prediction], self.logits(features, prediction).sigmoid(), self.priors[prediction])


def gap_only_weights(reliability, labels):
    if reliability.shape != labels.shape or not torch.isfinite(reliability).all():
        raise ValueError('Invalid reliability map')
    if not ((reliability >= 0) & (reliability <= 1)).all():
        raise ValueError('Reliability must be in [0, 1]')
    return torch.where(labels == 255, reliability, 1.0)


def blend_reliability(reliability, prediction, class_blend):
    if class_blend.shape != (9,) or not torch.isfinite(class_blend).all() or (not ((class_blend >= 0) & (class_blend <= 1)).all()):
        raise ValueError('Invalid class blend')
    return 1 + class_blend[prediction] * (reliability - 1)


class FrozenPixelReliability:

    def __init__(self, teacher, cfg, saved=None):
        self.cfg = cfg
        device = next(teacher.parameters()).device
        for key in ('gate', 'safety', 'reference'):
            if cfg.get(key) and hashlib.sha256(Path(cfg[key]).read_bytes()).hexdigest() != cfg[key + '_sha256']:
                raise ValueError(f'Reliability artifact changed: {key}')
        state = torch.load(cfg['gate'], map_location='cpu', weights_only=False)
        if tuple(state['feature_names']) != FEATURE_NAMES:
            raise ValueError('Reliability feature order differs')
        self.gate = ClassPixelReliability().to(device)
        self.gate.load_state_dict(state['state_dict'])
        self.gate.eval().requires_grad_(False)
        self.blend = torch.tensor(json.loads(Path(cfg['safety']).read_text())['class_blend'], device=device)
        blend_reliability(torch.ones(1, device=device), torch.zeros(1, dtype=torch.long, device=device), self.blend)
        self.reference = copy.deepcopy(teacher).eval().requires_grad_(False)
        self.ref_step = 0
        if saved is not None:
            self.reference.load_state_dict(saved['reference'])
            self.ref_step = saved['ref_step']
        elif cfg['reference_mode'] == 'fixed':
            self.reference.load_state_dict(torch.load(cfg['reference'], map_location='cpu', weights_only=False)['model'])
        elif cfg['reference_mode'] != 'rolling':
            raise ValueError('Unknown reliability reference mode')

    def active(self, step):
        return step >= self.cfg['warmup_iters']

    @torch.no_grad()
    def refresh(self, teacher, step):
        warmup = self.cfg['warmup_iters']
        if self.cfg['reference_mode'] == 'rolling' and step >= warmup and ((step - warmup) % self.cfg['reference_interval'] == 0):
            self.reference.load_state_dict(teacher.state_dict())
            self.ref_step = step

    @torch.no_grad()
    def weights(self, current, reference):
        maps = []
        for p, q in zip(current, reference):
            p, q = (p[None].float().clone(), q[None].float().clone())
            p[:, 6], q[:, 6] = (-10000, -10000)
            features, prediction, _, _ = pixel_features(p, q)
            reliability = self.gate(features, prediction)
            reliability = torch.where(self.gate.supported[prediction], reliability, 1.0)
            maps.append(blend_reliability(reliability, prediction, self.blend))
        return torch.cat(maps)

    def state_dict(self):
        return {'reference': self.reference.state_dict(), 'ref_step': self.ref_step}


def fit_gate(data, calibration, plan, neutral=False):
    torch.set_num_threads(2)
    model = ClassPixelReliability(plan['prior_weights'], neutral=neutral).double()
    x = torch.from_numpy(data['x'][calibration]).double()
    prediction = torch.from_numpy(data['prediction'][calibration].astype(np.int64))
    target = torch.from_numpy(data['correct'][calibration].astype(np.float64))
    mass = torch.from_numpy(data['mass'][calibration])
    image = data['image'][calibration]
    support = []
    for c in range(9):
        mask = prediction.numpy() == c
        good, bad = (mask & target.numpy().astype(bool), mask & ~target.numpy().astype(bool))
        rule = plan['fit']
        eligible = len(np.unique(image[mask])) >= rule['min_images'] and good.sum() >= rule['min_correct_samples'] and (bad.sum() >= rule['min_incorrect_samples']) and (len(np.unique(image[good])) >= rule['min_correct_images']) and (len(np.unique(image[bad])) >= rule['min_incorrect_images'])
        model.supported[c] = bool(eligible)
        support.append({'class': CLASSES[c], 'images': len(np.unique(image[mask])), 'correct_samples': int(good.sum()), 'incorrect_samples': int(bad.sum()), 'correct_images': len(np.unique(image[good])), 'incorrect_images': len(np.unique(image[bad])), 'learned': bool(eligible)})
    with torch.no_grad():
        model.mean.copy_((x * mass[:, None]).sum(0) / mass.sum())
        model.scale.copy_((((x - model.mean).square() * mass[:, None]).sum(0) / mass.sum()).sqrt().clamp_min(0.05))
    class_mass = torch.bincount(prediction, weights=mass, minlength=9)
    weights = mass / class_mass[prediction].clamp_min(1)
    weights *= model.supported[prediction]
    if not weights.sum():
        raise RuntimeError('No supported calibration classes')
    weights /= weights.sum()
    optimizer = torch.optim.LBFGS(model.parameters(), max_iter=plan['fit']['max_iterations'], history_size=10, line_search_fn='strong_wolfe', tolerance_grad=1e-07)
    history = []

    def objective():
        optimizer.zero_grad()
        logits = model.logits(x, prediction)
        loss = (F.binary_cross_entropy_with_logits(logits, target, reduction='none') * weights).sum()
        loss = loss + plan['fit']['ridge'] * model.weight.square().mean()
        loss.backward()
        assert torch.isfinite(loss) and all((torch.isfinite(p.grad).all() for p in model.parameters()))
        history.append(float(loss.detach()))
        return loss
    optimizer.step(objective)
    assert all((torch.isfinite(p).all() for p in model.parameters()))
    return (model.float().eval(), support, history)


@torch.no_grad()
def predict(model, data):
    output = []
    for start in range(0, len(data['x']), 65536):
        x = torch.from_numpy(data['x'][start:start + 65536])
        c = torch.from_numpy(data['prediction'][start:start + 65536].astype(np.int64))
        output.append(model(x, c).numpy())
    return np.concatenate(output)


def partition_for(cfg):
    path = Path(cfg['partition'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != cfg['partition_sha256']:
        raise ValueError('Calibration partition changed')
    partition = json.loads(path.read_text())
    cal, opt = (partition['calibration_ids'], partition['optimization_ids'])
    groups = lambda ids: {name.split('/')[-1][:4] for name in ids}
    if set(cal) & set(opt) or groups(cal) & groups(opt):
        raise ValueError('Calibration and optimization groups overlap')
    return partition


def safe_fit(data, groups, cfg):
    plan = dict(prior_weights=[1, 1, 1, 1, 0.25, 0.25, 1, 1, 1], fit=cfg['fit'])

    def fit(selection):
        if not selection.any():
            return (ClassPixelReliability(neutral=True).eval(), [], [])
        try:
            with torch.enable_grad():
                return fit_gate(data, selection, plan, neutral=True)
        except RuntimeError as error:
            if str(error) != 'No supported calibration classes':
                raise
            return (ClassPixelReliability(neutral=True).eval(), [], [])
    model, support, history = fit(np.ones(len(data['x']), dtype=bool))
    fold = np.array([int(hashlib.sha256(('fresh-oof/' + str(g)).encode()).hexdigest()[:8], 16) % 3 for g in groups])
    oof = np.ones(len(groups))
    oof_supported = np.ones(9, dtype=bool)
    for k in range(3):
        estimator, _, _ = fit(fold != k)
        oof_supported &= estimator.supported.numpy()
        values = predict(estimator, data)
        values[~estimator.supported.numpy()[data['prediction']]] = 1
        oof[fold == k] = values[fold == k]
    blend = np.zeros(9, dtype=np.float32)
    diagnostics = []
    rng = np.random.default_rng(20261127)
    for c in range(9):
        correct = (data['prediction'] == c) & data['correct']
        wrong = (data['prediction'] == c) & ~data['correct']
        good_groups, bad_groups = (np.unique(groups[correct]), np.unique(groups[wrong]))
        lower = None
        if model.supported[c] and oof_supported[c] and (len(good_groups) >= 5) and (len(bad_groups) >= 5):
            mass = np.array([data['mass'][correct & (groups == g)].sum() for g in good_groups])
            weighted = np.array([(data['mass'][correct & (groups == g)] * oof[correct & (groups == g)]).sum() for g in good_groups])
            draws = rng.integers(len(mass), size=(cfg['bootstrap_samples'], len(mass)))
            lower = float(np.percentile(weighted[draws].sum(1) / mass[draws].sum(1), 2.5))
            blend[c] = min(1.0, (1 - cfg['correct_retention']) / max(1 - lower, 1e-12))
        diagnostics.append(dict(class_name=CLASSES[c], correct_groups=len(good_groups), wrong_groups=len(bad_groups), all_oof_folds_supported=bool(oof_supported[c]), oof_lower95=lower, blend=float(blend[c])))
    return (model, blend, dict(support=support, safety=diagnostics, objective=history[-1] if history else None))


class RunCalibratedReliability(FrozenPixelReliability):

    def __init__(self, teacher, cfg, data_cfg, run, saved=None):
        self.cfg, self.data_cfg, self.run = (cfg, data_cfg, Path(run))
        self.partition = partition_for(cfg)
        self.reference = copy.deepcopy(teacher).eval().requires_grad_(False)
        device = next(teacher.parameters()).device
        self.gate = ClassPixelReliability(neutral=True).to(device).eval().requires_grad_(False)
        self.blend = torch.zeros(9, device=device)
        self.pending = None
        self.ref_step, self.last_fit, self.pending_step = (0, 0, 0)
        if saved is not None:
            if saved['partition_sha256'] != cfg['partition_sha256']:
                raise ValueError('Resumed calibration partition differs')
            self.reference.load_state_dict(saved['reference'])
            self.gate.load_state_dict(saved['gate'])
            self.blend.copy_(saved['blend'])
            self.pending = {k: v.cpu() for k, v in saved['pending'].items()} if saved['pending'] is not None else None
            self.ref_step, self.last_fit, self.pending_step = (saved['ref_step'], saved['last_fit'], saved['pending_step'])

    def active(self, step):
        return self.last_fit > 0 and self.cfg['apply']

    def fit(self, data, groups):
        return safe_fit(data, groups, self.cfg)

    @torch.no_grad()
    def collect(self, teacher, step):
        root = self.data_cfg.get('root') or DATA_ROOT
        dataset = S5MarsDataset('train', eval_transform(self.cfg['crop'], **norm_stats(self.data_cfg)), root)
        index = {name: i for i, name in enumerate(dataset.ids)}
        names = self.partition['calibration_ids'][:self.cfg.get('smoke_images')]
        loader = DataLoader(Subset(dataset, [index[name] for name in names]), batch_size=self.cfg['batch_size'], num_workers=self.cfg['num_workers'], generator=torch.Generator().manual_seed(20261127), pin_memory=True)
        cache = {name: [] for name in ('x', 'prediction', 'correct', 'mass', 'image')}
        device = next(teacher.parameters()).device
        offset = 0
        for images, labels, batch_ids in loader:
            images, labels = (images.to(device), labels.to(device))
            current, reference = (teacher(images).float(), self.reference(images).float())
            current[:, 6], reference[:, 6] = (-10000, -10000)
            features, prediction, _, _ = pixel_features(current, reference)
            correct = prediction == labels
            for j, name in enumerate(batch_ids):
                generator = torch.Generator(device=device).manual_seed(20261127 + offset)
                for c in range(9):
                    for status in (False, True):
                        mask = (labels[j] != 255) & (labels[j] != 6) & (prediction[j] == c) & (correct[j] == status)
                        candidates = mask.flatten().nonzero().flatten()
                        n = candidates.numel()
                        if not n:
                            continue
                        k = min(n, self.cfg['pixels_per_stratum'])
                        selected = candidates[torch.randperm(n, generator=generator, device=device)[:k]]
                        cache['x'].append(features[j].reshape(-1, features.shape[-1])[selected].cpu().numpy())
                        cache['prediction'].append(np.full(k, c, dtype=np.uint8))
                        cache['correct'].append(np.full(k, status, dtype=bool))
                        cache['mass'].append(np.full(k, n / k * self.partition['calibration_image_mass'][name], dtype=np.float64))
                        cache['image'].append(np.full(k, offset, dtype=np.int32))
                offset += 1
        if not cache['x']:
            raise RuntimeError('No labeled calibration pixels')
        data = {key: np.concatenate(value) for key, value in cache.items()}
        groups = np.array([name.split('/')[-1][:4] for name in names])[data['image']]
        return (data, groups)

    @torch.no_grad()
    def refresh(self, teacher, step):
        start, interval = (self.cfg['calibration_start'], self.cfg['calibration_interval'])
        if step < start or (step - start) % interval or self.last_fit == step:
            return
        rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())
        threads = torch.get_num_threads()
        try:
            if self.pending is not None:
                self.reference.load_state_dict(self.pending)
                self.ref_step = self.pending_step
            with torch.autocast(device_type=next(teacher.parameters()).device.type, enabled=False):
                data, groups = self.collect(teacher, step)
            model, blend, diagnostics = self.fit(data, groups)
            self.gate.load_state_dict(model.state_dict())
            self.blend.copy_(torch.as_tensor(blend, device=self.blend.device))
            self.pending = {k: v.detach().cpu().clone() for k, v in teacher.state_dict().items()}
            self.last_fit, self.pending_step = (step, step)
            out = self.run / 'calibration'
            out.mkdir(parents=True, exist_ok=True)
            diagnostics.update(step=step, reference_step=self.ref_step, source='This run only; gradient-held-out train groups', sampled_pixels=len(data['x']), class_blend=blend.tolist(), apply=self.cfg['apply'])
            (out / f'step_{step:08d}.json').write_text(json.dumps(diagnostics, indent=2))
        finally:
            random.setstate(rng[0])
            np.random.set_state(rng[1])
            torch.set_rng_state(rng[2])
            torch.cuda.set_rng_state_all(rng[3])
            torch.set_num_threads(threads)

    def weights(self, current, reference):
        if not self.cfg['apply']:
            return torch.ones_like(current[:, 0], dtype=torch.float32)
        return super().weights(current, reference)

    def state_dict(self):
        return dict(reference=self.reference.state_dict(), gate=self.gate.state_dict(), blend=self.blend, pending=self.pending, ref_step=self.ref_step, last_fit=self.last_fit, pending_step=self.pending_step, partition_sha256=self.cfg['partition_sha256'])


def trace_fit(data, groups, cfg):
    selected = data['prediction'] == 7
    plan = dict(prior_weights=[1.0] * 9, fit=cfg['fit'])

    def fit(mask):
        if mask.any():
            try:
                with torch.enable_grad():
                    return fit_gate(data, mask, plan, neutral=True)
            except RuntimeError as error:
                if str(error) != 'No supported calibration classes':
                    raise
        return (ClassPixelReliability([1.0] * 9, neutral=True).eval(), [], [])
    model, support, history = fit(selected)
    fold = np.array([int(hashlib.sha256(('fresh-oof/' + str(g)).encode()).hexdigest()[:8], 16) % 3 for g in groups])
    scores = np.ones(len(groups))
    fold_support = []
    for k in range(3):
        estimator, _, _ = fit(selected & (fold != k))
        fold_support.append(bool(estimator.supported[7]))
        held = selected & (fold == k)
        if held.any():
            scores[held] = predict(estimator, {name: value[held] for name, value in data.items()})
    good = selected & data['correct']
    bad = selected & ~data['correct']
    good_groups, bad_groups = (len(np.unique(groups[good])), len(np.unique(groups[bad])))
    enabled = bool(model.supported[7]) and all(fold_support) and (good_groups >= 5) and (bad_groups >= 5)
    blend = np.zeros(9, dtype=np.float32)
    blend[7] = float(enabled)
    retained = selected & (scores >= cfg['trace_threshold'])
    weighted = data['mass'] * scores * retained
    total = weighted.sum()
    correct_mass = data['mass'][good].sum()
    wrong_mass = data['mass'][bad].sum()
    diagnostics = dict(policy='trace_precision', threshold=cfg['trace_threshold'], enabled=enabled, fallback='original fixed pseudo weights when calibration support is insufficient', support=support, oof_fold_supported=fold_support, correct_groups=good_groups, wrong_groups=bad_groups, oof_weighted_precision=float(weighted[good].sum() / total) if total else None, oof_correct_contribution_retained=float(weighted[good].sum() / correct_mass) if correct_mass else None, oof_wrong_contribution_retained=float(weighted[bad].sum() / wrong_mass) if wrong_mass else None, objective=history[-1] if history else None)
    return (model, blend, diagnostics)


class FreshTraceReliability(RunCalibratedReliability):

    def __init__(self, teacher, cfg, data_cfg, run, saved=None):
        if cfg['policy'] != 'trace_precision' or not 0 <= cfg['trace_threshold'] <= 1:
            raise ValueError('Invalid fresh Trace policy')
        if cfg['calibration_start'] - cfg['reference_start'] != cfg['calibration_interval'] or cfg['reference_start'] <= 0:
            raise ValueError('Reference must precede first calibration by one interval')
        super().__init__(teacher, cfg, data_cfg, run, saved)
        torch.backends.cudnn.benchmark = cfg['cudnn_benchmark']
        if next(teacher.parameters()).device.type == 'cuda':
            torch.cuda.set_per_process_memory_fraction(cfg['cuda_memory_fraction'])
        self.release_cache = True
        if saved is None:
            digest = hashlib.sha256()
            for key, value in teacher.state_dict().items():
                digest.update(key.encode())
                digest.update(value.detach().cpu().contiguous().numpy().tobytes())
            metadata = dict(teacher_sha256=digest.hexdigest(), segmentation_checkpoint=None, reference_source='This run only', partition_sha256=cfg['partition_sha256'])
            path = Path(run) / 'initialization.json'
            if path.exists() and json.loads(path.read_text()) != metadata:
                raise ValueError('Fresh initialization changed')
            path.write_text(json.dumps(metadata, indent=2))

    def fit(self, data, groups):
        return trace_fit(data, groups, self.cfg)

    @torch.no_grad()
    def refresh(self, teacher, step):
        previous_fit = self.last_fit
        if step == self.cfg['reference_start'] and self.ref_step == 0:
            self.reference.load_state_dict(teacher.state_dict())
            self.ref_step = step
        super().refresh(teacher, step)
        if next(teacher.parameters()).device.type == 'cuda':
            if self.release_cache or previous_fit != self.last_fit or step == self.cfg['reference_start']:
                torch.cuda.empty_cache()
        self.release_cache = False

    @torch.no_grad()
    def weights(self, current, reference):
        if not self.cfg['apply'] or self.blend[7] == 0:
            return torch.ones_like(current[:, 0], dtype=torch.float32)
        score = super().weights(current, reference)
        guarded = current.float().clone()
        guarded[:, 6] = -10000
        return torch.where(guarded.argmax(1) == 7, score * (score >= self.cfg['trace_threshold']), 1.0)
