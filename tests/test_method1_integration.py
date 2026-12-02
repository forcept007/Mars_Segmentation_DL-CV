import copy
import math
import sys
import tempfile
import unittest
import os
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from method1 import FreshTraceReliability, trace_fit
from train import load_config
from train_ssl import ssl_loss
from sam_mix import mix_batch
from data import S5MarsDataset, resolve_train_label_dir, get_dataloaders
from sam_mix import get_mix_loader
from train_ssl import DriftMonitor, zero_counts, augin, ema_update


def examples():
    rng = np.random.default_rng(3)
    image = np.repeat(np.arange(24), 64)
    correct = np.tile(np.arange(64) % 2 == 0, 24)
    x = rng.normal(0, .1, (len(image), 18)).astype(np.float32)
    x[:, 0] = np.where(correct, .9, .4)
    return dict(x=x, prediction=np.full(len(image), 7, dtype=np.uint8), correct=correct,
                mass=np.ones(len(image)), image=image), np.array(['sol' + str(i) for i in image])


class ScoreGate(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('supported', torch.ones(9, dtype=torch.bool))

    def forward(self, features, prediction):
        return features[..., 0]


def runtime():
    module = FreshTraceReliability.__new__(FreshTraceReliability)
    module.cfg = dict(apply=True, trace_threshold=.65)
    module.gate = ScoreGate()
    module.blend = torch.zeros(9)
    module.blend[7] = 1
    return module


class FreshTraceTest(unittest.TestCase):
    def test_matched_configs(self):
        a = load_config('configs/ssl_dinov2_method1_updated_control_40k.yaml')
        b = load_config('configs/ssl_dinov2_method1_updated_40k.yaml')
        expected = copy.deepcopy(a)
        expected['reliability_protocol']['apply'] = True
        expected['save_dir'] = b['save_dir']
        self.assertEqual(expected, b)
        self.assertEqual(a['schedule']['max_iters'], 150000)
        self.assertEqual(a['schedule']['stop_iter'], 40000)
        self.assertNotIn('checkpoint', a['continuation'])
        self.assertEqual(a['pixel_reliability'], dict(enabled=True))
        self.assertEqual(a['ssl']['mix'], 'cutmix')
        self.assertEqual(a['ssl']['gt_class_weights'], dict(rock=2.))
        self.assertEqual(a['ssl']['gap_class_weights'], dict(rock=.25, bedrock=.25))

    def test_trace_fit_support_and_fallback(self):
        cfg = load_config('configs/ssl_dinov2_method1_updated_40k.yaml')['reliability_protocol']
        data, groups = examples()
        model, blend, audit = trace_fit(data, groups, cfg)
        self.assertTrue(audit['enabled'])
        self.assertGreater(audit['oof_weighted_precision'], .99)
        self.assertEqual(blend.tolist(), [0., 0., 0., 0., 0., 0., 0., 1., 0.])
        data['correct'][:] = True
        _, blend, audit = trace_fit(data, groups, cfg)
        self.assertFalse(audit['enabled'])
        self.assertEqual(blend.sum(), 0)

    def test_reference_clock_rng_and_resume(self):
        cfg = load_config('configs/ssl_dinov2_method1_updated_40k.yaml')
        protocol = {**cfg['reliability_protocol'], 'reference_start': 2,
                    'calibration_start': 4, 'calibration_interval': 2}
        parent = ROOT / 'reports/trace_quality_fresh_40k'
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as temporary:
            teacher = torch.nn.Conv2d(3, 9, 1)
            module = FreshTraceReliability(teacher, protocol, cfg['data'], temporary)
            module.collect = lambda *args: examples()
            module.refresh(teacher, 2)
            self.assertEqual(module.ref_step, 2)
            self.assertFalse(module.active(2))
            first = teacher.weight.detach().clone()
            teacher.weight.data.add_(1)
            rng = torch.get_rng_state().clone()
            module.refresh(teacher, 4)
            torch.testing.assert_close(torch.get_rng_state(), rng)
            torch.testing.assert_close(module.reference.weight, first)
            state = copy.deepcopy(module.state_dict())
            resumed = FreshTraceReliability(teacher, protocol, cfg['data'], temporary, state)
            resumed.collect = lambda *args: examples()
            teacher.weight.data.add_(1)
            resumed.refresh(teacher, 6)
            torch.testing.assert_close(resumed.reference.weight, first + 1)
            self.assertEqual((resumed.last_fit, resumed.ref_step, resumed.pending_step), (6, 4, 6))
            self.assertTrue(resumed.active(6))
            control = FreshTraceReliability(teacher, {**protocol, 'apply': False}, cfg['data'], temporary, state)
            self.assertFalse(control.active(4))
            self.assertFalse(any(p.requires_grad for p in resumed.reference.parameters()))

    def test_loss_and_mixed_pixel_alignment(self):
        cur = torch.zeros(2, 9, 4, 4)
        for i, p in enumerate((.6, .8)):
            cur[i, 7] = math.log(7 * p / (1 - p))
        ref = torch.zeros_like(cur)
        x = torch.stack((torch.zeros(3, 4, 4), torch.ones(3, 4, 4)))
        mask = torch.zeros(2, 4, 4)
        mask[:, :, :2] = 1
        mixed, packed, labels = mix_batch(x, torch.cat((cur, ref), 1), x[:, 0].long(), mask,
                                          max_angle=0., scale_range=(1., 1.), flip_p=0.)
        current, reference = packed.split(9, 1)
        factor = runtime().weights(current, reference)
        torch.testing.assert_close(factor, mixed[:, 0] * .8)
        torch.testing.assert_close(labels, mixed[:, 0].long())
        weak = torch.randn_like(cur, requires_grad=True)
        strong = torch.randn_like(cur, requires_grad=True)
        gt = torch.full((2, 4, 4), 255, dtype=torch.long)
        gt[:, 0] = 5
        cfg = dict(t_hard=.4, t_soft=.9, lambda_u=2., lambda_s=1., unsup_pixels='all_gt',
                   gap_exclude=['rover'], gap_class_weights=dict(rock=.25, bedrock=.25), gt_class_weights=dict(rock=2.))
        base, _ = ssl_loss(weak, strong, current, gt, cfg, gt)
        actual, _ = ssl_loss(weak, strong, current, gt, cfg, gt, reliability=factor)
        before = torch.autograd.grad(base, (weak, strong))
        after = torch.autograd.grad(actual, (weak, strong))
        torch.testing.assert_close(before[0], after[0])
        expected = torch.where(gt == 255, factor, 1.)
        torch.testing.assert_close(after[1], before[1] * expected[:, None])

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_cuda_fitted_gate_preserves_gt_and_other_classes(self):
        cfg = load_config('configs/ssl_dinov2_method1_updated_40k.yaml')
        data, groups = examples()
        data['x'][:, 1:] = 0
        model, blend, audit = trace_fit(data, groups, cfg['reliability_protocol'])
        self.assertTrue(audit['enabled'])
        module = runtime()
        module.gate = model.cuda().eval().requires_grad_(False)
        module.blend = torch.from_numpy(blend).cuda()
        current = torch.zeros(1, 9, 1, 5, device='cuda')
        for i, (category, score) in enumerate(zip((7, 7, 5, 8, 7), (.2, .99, .7, .7, .2))):
            current[0, category, 0, i] = math.log(7 * score / (1 - score))
        factor = module.weights(current, torch.zeros_like(current))
        self.assertEqual(factor[0, 0, 0], 0)
        self.assertGreater(factor[0, 0, 1], .9)
        torch.testing.assert_close(factor[0, 0, 2:4], torch.ones(2, device='cuda'))
        labels = torch.tensor([[[255, 255, 255, 255, 5]]], device='cuda')
        weak = torch.randn_like(current, requires_grad=True)
        strong = torch.randn_like(current, requires_grad=True)
        base, _ = ssl_loss(weak, strong, current, labels, cfg['ssl'], labels)
        actual, _ = ssl_loss(weak, strong, current, labels, cfg['ssl'], labels, reliability=factor)
        before = torch.autograd.grad(base, (weak, strong))
        after = torch.autograd.grad(actual, (weak, strong))
        torch.testing.assert_close(before[0], after[0])
        expected = torch.where(labels == 255, factor, 1.)
        torch.testing.assert_close(after[1], before[1] * expected[:, None])
        self.assertTrue(torch.isfinite(actual) and all(torch.isfinite(g).all() for g in after))


class LabelCompatibilityTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.home = Path(self.temporary.name)
        self.root = self.home / 'data'
        self.ids = ['easy/a', 'hard/b']
        for split in ('train', 'val', 'test'):
            path = self.root / 'split' / (split + '.json')
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(self.ids))
        for i, sample in enumerate(self.ids):
            y = np.zeros((64, 64), dtype=np.uint8)
            y[16:48, 16:48] = 6
            filled = np.where(y == 0, 5, y).astype(np.uint8)
            for folder, value, suffix in [('labels', y, '.png'), ('labels_fill', filled, '.png'),
                                           ('images', np.full((64, 64, 3), 60 + i * 80, dtype=np.uint8), '.jpg')]:
                p = self.root / folder / (sample + suffix)
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(value).save(p)

    def tearDown(self):
        self.temporary.cleanup()

    def test_dataset_root_relative_and_absolute_aliases(self):
        reference = S5MarsDataset('train', root=self.root, train_label_dir=self.root / 'labels_fill')
        for kwargs in (dict(label_dir='labels_fill'), dict(train_label_dir='labels_fill'),
                       dict(label_dir=self.root / 'labels_fill'),
                       dict(label_dir='labels_fill', train_label_dir=self.root / 'labels_fill')):
            actual = S5MarsDataset('train', root=self.root, **kwargs)
            torch.testing.assert_close(actual[0][1], reference[0][1])
        self.assertEqual(set(reference[0][1].unique().tolist()), {4, 5})

    def test_original_gt_and_evaluation_are_preserved(self):
        original = S5MarsDataset('train', root=self.root)[0][1]
        filled = S5MarsDataset('train', root=self.root, label_dir='labels_fill')[0][1]
        torch.testing.assert_close(original[original != 255], filled[original != 255])
        for split in ('val', 'test'):
            for key in ('label_dir', 'train_label_dir'):
                actual = S5MarsDataset(split, root=self.root, **{key: 'labels_fill'})[0][1]
                torch.testing.assert_close(actual, original)

    def test_legacy_project_relative_paths_and_ambiguity(self):
        previous = os.getcwd()
        try:
            os.chdir(self.home)
            self.assertEqual(Path(resolve_train_label_dir(self.root, 'data/labels_fill')), self.root / 'labels_fill')
            (self.home / 'labels_fill').mkdir()
            with self.assertRaisesRegex(ValueError, 'Ambiguous'):
                resolve_train_label_dir(self.root, 'labels_fill')
        finally:
            os.chdir(previous)
        with self.assertRaisesRegex(ValueError, 'different'):
            resolve_train_label_dir(self.root, 'labels', 'labels_fill')

    def test_actual_mix_batches_match_for_both_interfaces(self):
        batches = []
        for kwargs in (dict(label_dir='labels_fill'), dict(train_label_dir=str(self.root / 'labels_fill'))):
            random.seed(9)
            np.random.seed(9)
            torch.manual_seed(9)
            loader = get_mix_loader(batch=2, num_workers=0, sam_root=None, root=str(self.root),
                                    scale_range=(1., 1.), **kwargs)
            batch = next(iter(loader))
            self.assertEqual(set(batch[3]), set(self.ids))
            self.assertIn(4, batch[1].unique().tolist())
            self.assertTrue(set(batch[1].unique().tolist()) <= {4, 5, 255})
            self.assertTrue(batch[2].sum() > 0)
            batches.append(batch)
        for left, right in zip(batches[0][:3], batches[1][:3]):
            torch.testing.assert_close(left, right)

    def test_loader_evaluation_gt_and_both_config_interfaces(self):
        for kwargs in (dict(train_label_dir='labels_fill'), dict(label_dir='labels_fill')):
            train, val, test = get_dataloaders(batch=2, eval_batch=1, num_workers=0, root=str(self.root),
                                             eval_crop=64, **kwargs)
            self.assertIn(4, next(iter(train))[1].unique().tolist())
            original = S5MarsDataset('val', root=self.root)[0][1]
            torch.testing.assert_close(next(iter(val))[1][0], original)
            torch.testing.assert_close(next(iter(test))[1][0], original)


class MonitorIntegrationTest(unittest.TestCase):
    def test_zero_counts_match_loss_schema_without_guard(self):
        weak = torch.randn(2, 9, 4, 4, requires_grad=True)
        strong = torch.randn_like(weak, requires_grad=True)
        labels = torch.randint(0, 9, (2, 4, 4))
        labels[:, 0] = 255
        cfg = dict(t_hard=.5, t_soft=.9, lambda_u=2., lambda_s=1., unsup_pixels='all_gt')
        loss, stats = ssl_loss(weak, strong, weak.detach(), labels, cfg)
        self.assertEqual(set(zero_counts('cpu')), {'unlabeled', 'hard', 'soft', 'both', 'blocked', 'labeled'})
        self.assertTrue(set(zero_counts('cpu')) <= set(stats))
        self.assertEqual(stats['labeled'].sum().item(), (labels != 255).sum().item())
        self.assertEqual(stats['blocked'].sum().item(), 0)
        self.assertTrue(torch.isfinite(loss))

    def test_monitor_alert_state_restore_and_rng(self):
        monitor = DriftMonitor(0, window=1, history=2, ratio=2., min_share=.01, warmup=0)
        counts = {k: v.tolist() for k, v in zero_counts('cpu').items()}
        counts['unlabeled'][4] = 100
        counts['labeled'][5] = 10
        for done in (1, 2):
            monitor.update(done, counts)
        restored = DriftMonitor(2, window=1, history=2, ratio=2., min_share=.01, warmup=0)
        restored.load_state_dict(copy.deepcopy(monitor.state_dict()))
        counts['unlabeled'][4] = 50
        counts['unlabeled'][7] = 50
        before = torch.get_rng_state().clone()
        left, right = monitor.update(3, counts), restored.update(3, counts)
        torch.testing.assert_close(before, torch.get_rng_state())
        self.assertTrue(any('trace' in message for message in left[1]))
        self.assertEqual(left[1], right[1])
        self.assertEqual(monitor.state_dict(), restored.state_dict())

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_cuda_ssl_step_keeps_monitor_and_reliability_state(self):
        torch.manual_seed(11)
        student = torch.nn.Conv2d(3, 9, 1).cuda()
        teacher = copy.deepcopy(student).eval().requires_grad_(False)
        optimizer = torch.optim.AdamW(student.parameters(), lr=.001)
        scaler = torch.amp.GradScaler('cuda', init_scale=128.)
        images = torch.randn(2, 3, 16, 16, device='cuda')
        labels = torch.full((2, 16, 16), 255, dtype=torch.long, device='cuda')
        labels[:, :4] = 5
        mask = torch.zeros_like(labels)
        mask[:, :, :8] = 1
        old = student.weight.detach().clone()
        old_teacher = teacher.weight.detach().clone()
        module = runtime()
        module.gate = module.gate.cuda()
        module.blend = module.blend.cuda()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            logits = teacher(images)
            strong, packed, y = mix_batch(augin(images, 'sigma'), torch.cat((logits, logits), 1), labels, mask,
                                         max_angle=0., scale_range=(1., 1.), flip_p=0.)
            current, reference = packed.split(9, 1)
            weights = module.weights(current, reference)
        cfg = dict(t_hard=.4, t_soft=.9, lambda_u=2., lambda_s=1., unsup_pixels='all_gt', gap_exclude=['rover'],
                   gap_class_weights=dict(rock=.25, bedrock=.25), gt_class_weights=dict(rock=2.))
        with torch.autocast('cuda', dtype=torch.float16):
            loss, stats = ssl_loss(student(images), student(strong), current, labels, cfg, y, reliability=weights)
        scaler.scale(loss).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in student.parameters()))
        scaler.step(optimizer)
        scaler.update()
        ema_update(teacher, student, .5)
        self.assertFalse(torch.equal(student.weight, old))
        self.assertFalse(torch.equal(teacher.weight, old_teacher))
        monitor = DriftMonitor(0, window=1)
        monitor.update(1, {k: v.detach().cpu().tolist() for k, v in stats.items()})
        self.assertEqual(monitor.start, 1)
        self.assertTrue(torch.isfinite(loss))


if __name__ == '__main__':
    unittest.main()
