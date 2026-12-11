"""Run benchmark inference and save binary masks."""

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
import numpy as np
from PIL import Image
from .config import configuration


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def create_run(output, images_by_name, checkpoint, clip_path):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            "Choose a NEW output directory. Existing results are never overwritten or silently reused."
        )
    output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    clip_files = sorted(
        p
        for p in Path(clip_path).iterdir()
        if p.suffix in {".json", ".bin", ".safetensors"}
    )
    manifest = {
        "configuration": configuration(),
        "checkpoint": str(Path(checkpoint).resolve()),
        "checkpoint_sha256": sha256(checkpoint),
        "clip_snapshot": str(clip_path),
        "clip_file_hashes": {p.name: sha256(p) for p in clip_files},
        "source_hashes": {
            str(p.relative_to(root)): sha256(p)
            for p in sorted(
                [
                    root / "evaluate.py",
                    *(root / "maskcue").glob("*.py"),
                ]
            )
        },
        "images": {k: [str(p.resolve()) for p in v] for k, v in images_by_name.items()},
        "counts": {k: len(v) for k, v in images_by_name.items()},
        "protocol": "Fixed inference; no training, no development-set evaluation or parameter search in this package.",
    }
    (output / "run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return output


def predict_images(predictor, images_by_name, output):
    status = Path(output) / "status.json"
    status.write_text(json.dumps({"state": "predicting"}))
    try:
        for name, images in images_by_name.items():
            folder = Path(output) / name
            (folder / "masks").mkdir(parents=True, exist_ok=True)
            with (folder / "predictions.jsonl").open(
                "w", encoding="utf-8", buffering=1
            ) as stream:
                for i, image_path in enumerate(images, 1):
                    with Image.open(image_path) as handle:
                        image = handle.convert("RGB")
                    start = time.perf_counter()
                    result = predictor.predict(image)
                    mask = result.mask
                    if mask.shape != (image.height, image.width):
                        mask = np.array(
                            Image.fromarray(mask).resize(
                                image.size, Image.Resampling.NEAREST
                            )
                        )
                    Image.fromarray(mask.astype(np.uint8)).save(
                        folder / "masks" / (image_path.stem + ".png")
                    )
                    metadata = {
                        key: value
                        for key, value in asdict(result).items()
                        if key != "mask"
                    }
                    metadata.update(
                        image=image_path.name, seconds=time.perf_counter() - start
                    )
                    stream.write(json.dumps(metadata, ensure_ascii=False) + "\n")
                    if i % 10 == 0 or i == len(images):
                        status.write_text(
                            json.dumps(
                                {
                                    "state": "predicting",
                                    "dataset": name,
                                    "done": i,
                                    "total": len(images),
                                }
                            )
                        )
                        print(f"[{name}] {i}/{len(images)}", flush=True)
        status.write_text(json.dumps({"state": "predictions_complete"}))
    except Exception as exc:
        status.write_text(json.dumps({"state": "failed", "error": str(exc)}))
        raise
