"""Generate all formal-test predictions before reading GT for scoring."""

import argparse
import json
import os
from pathlib import Path


def main():
    from maskcue.data import DATASETS, test_images

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        required=True,
        help="Parent of CAMO, COD10K-v3, CHAMELEON, NC4K",
    )
    parser.add_argument(
        "--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS)
    )
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--checkpoint", help="Local SAM3 checkpoint; required for prediction"
    )
    parser.add_argument("--clip-model", help="Local CLIP snapshot")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stage", choices=["all", "predict", "score"], default="all")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    images = {name: test_images(args.dataset_root, name) for name in args.datasets}
    output = Path(args.output).resolve()
    if args.stage in {"all", "predict"}:
        if not args.checkpoint or not args.clip_model:
            parser.error("--checkpoint and --clip-model are required for prediction")
        from maskcue.run import create_run, predict_images
        from maskcue.models import load_models, resolve_clip

        output = create_run(
            output, images, args.checkpoint, resolve_clip(args.clip_model)
        )
        import torch
        import numpy as np

        np.random.seed(0)
        torch.manual_seed(0)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(0)
        model, preprocess, processor, _ = load_models(
            args.checkpoint, args.clip_model, args.device
        )
        from maskcue.pipeline import MaskCue

        predict_images(
            MaskCue(model, preprocess, processor, args.device), images, output
        )
    if args.stage in {"all", "score"}:
        manifest = json.loads((output / "run.json").read_text())
        status_path = output / "status.json"
        state = json.loads(status_path.read_text())["state"]
        if state not in {"predictions_complete", "complete"}:
            raise RuntimeError("All predictions must finish before scoring")
        for name, paths in images.items():
            if manifest["images"].get(name) != [str(p.resolve()) for p in paths]:
                raise ValueError(
                    "Scoring inputs differ from recorded prediction inputs"
                )
        from maskcue.metrics import score_dataset

        summary_path = output / "summary.json"
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        for name, paths in images.items():
            summary[name] = score_dataset(args.dataset_root, name, paths, output)
        summary_path.write_text(json.dumps(summary, indent=2))
        all_scored = manifest["images"].keys() <= summary.keys()
        state = "complete" if all_scored else "predictions_complete"
        status_path.write_text(json.dumps({"state": state}))
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
