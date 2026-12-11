"""End-to-end CLI workflow on synthetic files; GT access is observed explicitly."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
import evaluate
from maskcue import data
from maskcue.pipeline import Prediction


class WorkflowTests(unittest.TestCase):
    def test_all_predictions_precede_gt_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "datasets/CHAMELEON/Imgs"
            gt = root / "datasets/CHAMELEON/GT"
            images.mkdir(parents=True)
            gt.mkdir(parents=True)
            mask = np.zeros((32, 32), np.uint8)
            mask[8:24, 8:24] = 255
            for i in range(2):
                Image.fromarray(np.repeat(mask[:, :, None], 3, axis=2)).save(
                    images / f"{i}.png"
                )
                Image.fromarray(mask).save(gt / f"{i}.png")
            checkpoint = root / "weights.pt"
            checkpoint.write_bytes(b"synthetic fixture; not real weights")
            clip = root / "clip"
            clip.mkdir()
            (clip / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "clip",
                        "vision_config": {"image_size": 336, "patch_size": 14},
                    }
                )
            )
            predicted = []
            gt_reads = []

            class FakeMaskCue:
                def __init__(self, *args):
                    pass

                def predict(self, image):
                    predicted.append(True)
                    return Prediction(
                        mask.copy(), "owl", 0.5, 1, False, False, False, False, {}
                    )

            original_open = Image.open

            def observed_open(path, *args, **kwargs):
                if isinstance(path, (str, Path)) and Path(path).parent == gt:
                    self.assertEqual(
                        len(predicted), 2, "GT was read before ALL predictions finished"
                    )
                    gt_reads.append(str(path))
                return original_open(path, *args, **kwargs)

            argv = [
                "evaluate.py",
                "--dataset-root",
                str(root / "datasets"),
                "--checkpoint",
                str(checkpoint),
                "--clip-model",
                str(clip),
                "--output",
                str(root / "out"),
                "--device",
                "cpu",
            ]
            with (
                patch.dict(
                    data.DATASETS,
                    {"chameleon": ("CHAMELEON/Imgs", "CHAMELEON/GT", 2)},
                    clear=True,
                ),
                patch(
                    "maskcue.models.load_models", return_value=(None, None, None, clip)
                ),
                patch("maskcue.pipeline.MaskCue", FakeMaskCue),
                patch("PIL.Image.open", side_effect=observed_open),
                patch.object(sys, "argv", argv),
            ):
                evaluate.main()
            self.assertEqual(len(gt_reads), 2)
            records = (root / "out/chameleon/predictions.jsonl").read_text().splitlines()
            self.assertEqual(
                [json.loads(row)["local_reexamination"] for row in records],
                [False, False],
            )
            result = json.loads((root / "out/summary.json").read_text())
            self.assertEqual(result["chameleon"]["MAE"], 0)
            self.assertEqual(result["chameleon"]["n"], 2)
            self.assertEqual(
                json.loads((root / "out/status.json").read_text())["state"], "complete"
            )


if __name__ == "__main__":
    unittest.main()
