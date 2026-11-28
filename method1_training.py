import hashlib
import json
from pathlib import Path

from data import DATA_ROOT
from method1 import FreshTraceReliability, partition_for, trace_fit


FILES = ('method1.py', 'method1_training.py', 'train_ssl.py', 'train.py', 'data.py', 'models.py', 'sam_mix.py', 'evaluate.py')


def fingerprints():
    return {p: hashlib.sha256(Path(p).read_bytes().replace(b'\r\n', b'\n')).hexdigest() for p in FILES}


def main():
    import train_ssl
    args = train_ssl.parser.parse_args()
    cfg = train_ssl.train.load_config(args.config, args.set)
    if cfg.get('continuation', {}).get('checkpoint') or any((k in cfg['pixel_reliability'] for k in ('gate', 'reference', 'safety'))):
        raise ValueError('Fresh runs cannot initialize from trained segmentation or reliability checkpoints')
    if not cfg['pixel_reliability']['enabled'] or not cfg['ssl'].get('pseudo_enabled', True):
        raise ValueError('Both matched arms require the calibration clock and pseudo supervision')
    directory = Path(cfg['save_dir'])
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'method_code.json'
    code = fingerprints()
    if path.exists() and json.loads(path.read_text()) != code:
        raise ValueError('Training code changed; use a new save_dir')
    if not path.exists():
        path.write_text(json.dumps(code, indent=2))
    protocol = cfg['reliability_protocol']
    if hashlib.sha256(Path(cfg['model']['dinov2_weights']).read_bytes()).hexdigest() != protocol['initial_weights_sha256']:
        raise ValueError('DINOv2 initialization weights changed')
    partition = partition_for(protocol)
    root = Path(cfg['data'].get('root') or DATA_ROOT)
    for split, digest in partition['split_sha256'].items():
        if hashlib.sha256((root / 'split' / (split + '.json')).read_bytes()).hexdigest() != digest:
            raise ValueError('Original split changed: ' + split)
    evaluation = set(json.loads((root / 'split/val.json').read_text())) | set(json.loads((root / 'split/test.json').read_text()))
    if evaluation & (set(partition['calibration_ids']) | set(partition['optimization_ids'])):
        raise ValueError('Official evaluation ID leaked into fresh optimization/calibration')
    allowed = set(partition['optimization_ids'])

    def restrict(loader):
        original = len(loader.dataset.ids)
        loader.dataset.ids = [name for name in loader.dataset.ids if name in allowed]
        if len(loader.dataset) < cfg['data']['batch_size']:
            raise ValueError('Insufficient optimization images')
        if set(loader.dataset.ids) & set(partition['calibration_ids']):
            raise ValueError('Calibration data leaked into a gradient batch source')
        audit = dict(original_entries=original, optimization_entries=len(loader.dataset), optimization_unique=len(set(loader.dataset.ids)), calibration_unique=len(partition['calibration_ids']), calibration_optimization_overlap=0, optimization_id_sha256=hashlib.sha256('\n'.join(loader.dataset.ids).encode()).hexdigest(), official_split_hashes=partition['split_sha256'], historical_split_overlaps=partition['original_split_overlaps'])
        (Path(cfg['save_dir']) / 'data_audit.json').write_text(json.dumps(audit, indent=2))
        return loader
    loaders, mix_loader = (train_ssl.train.build_loaders, train_ssl.get_mix_loader)

    def build_loaders(data_cfg, **kwargs):
        training, validation = loaders(data_cfg, **kwargs)
        if not data_cfg['overfit']:
            restrict(training)
        return (training, validation)
    train_ssl.train.build_loaders = build_loaders
    train_ssl.get_mix_loader = lambda **kwargs: restrict(mix_loader(**kwargs))
    train_ssl.FrozenPixelReliability = lambda teacher, ignored, saved: FreshTraceReliability(teacher, protocol, cfg['data'], cfg['save_dir'], saved)
    train_ssl.main()


if __name__ == '__main__':
    main()
