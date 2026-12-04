"""Fill demo/cache on the GPU box so the app answers instantly (and works on a laptop without checkpoints).

python -m demo.precompute                      # all models with a checkpoint: samples, evolution, quiz, videos
python -m demo.precompute --models dinov2_vitb14_short --no-videos
"""
import argparse

from demo import CACHE_DIR
from demo.common import CROP, load_yaml
from demo.inference import Predictor, Registry
from demo import dataset, quiz, video

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", help="default: every registered model whose checkpoint exists")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--include-placeholders", action="store_true", help="also cache random-weight placeholders")
    parser.add_argument("--full-res", action="store_true", help="also cache full-resolution predictions")
    parser.add_argument("--no-videos", action="store_true")
    parser.add_argument("--fps", type=int, default=6)
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    registry = Registry()
    predictor = Predictor(registry, args.device)
    samples = load_yaml("samples.yaml")
    names = args.models or [n for n, e in registry.entries.items() if e.available or args.include_placeholders]
    print(f"device {predictor.device}, models: {', '.join(names) or 'none (no checkpoints found)'}")

    questions = quiz.load_or_build(quiz.confusion_path(registry[registry.cfg["quiz_model"]]),
                                   picks=registry.cfg.get("quiz_questions"))
    dataset.load_or_compute()
    sample_ids = [s["id"] for s in samples["samples"]] + sorted({q["id"] for q in questions})

    for name in names:
        crops = [CROP, None] if args.full_res else [CROP]
        for crop in crops:
            for sample_id in sample_ids:
                predictor.predict_sample(name, sample_id, crop, force_live=True, write_cache=True)
            print(f"{name}: cached {len(sample_ids)} images at {'full res' if crop is None else crop}")
        if not args.no_videos:
            for seq in samples["sequences"]:
                mp4, _ = video.render(predictor, name, seq["prefix"], registry.cfg["traversability"],
                                      fps=args.fps, max_frames=args.max_frames, force=True)
                print(f"{name}: {mp4}")
    print(f"cache in {CACHE_DIR}")
