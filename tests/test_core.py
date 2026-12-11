"""No model weights or COD images/annotations needed for these tests."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from PIL import Image
from maskcue.config import CONFIG
from maskcue.data import collect_images, check_input_path, test_images, DATASETS
from maskcue.masks import (
    _select_and_merge_sam3_masks,
    _keep_reasonable_components,
    _get_expanded_box_from_mask,
    sam3_predict_raw_probs,
)
from maskcue.recovery import _entropy_weighted_fusion
from maskcue.pipeline import segment_ranked
from maskcue.runtime import reset_runtime_trace


class FakeProcessor:
    """Predictable synthetic SAM-style responses to exercise control flow."""

    def __init__(self, mode="small"):
        self.mode = mode
        self.confidence_threshold = 0.3
        self.calls = []

    def set_image(self, image):
        return {"size": image.size}

    def reset_all_prompts(self, state):
        pass

    def set_text_prompt(self, state, prompt):
        self.calls.append((self.confidence_threshold, prompt, state["size"]))
        w, h = state["size"]
        soft = self.confidence_threshold == 0
        if self.mode == "empty" or (
            not soft and (self.mode in {"weak", "tiny", "lowpeak"} or prompt != "owl")
        ):
            return {"scores": torch.empty(0), "masks": torch.empty((0, 1, h, w))}
        p = np.zeros((h, w), dtype=np.float32)
        if soft:
            y, x = np.mgrid[:h, :w]
            p = (
                0.85
                * np.exp(
                    -((x - w * 0.48) ** 2 + (y - h * 0.52) ** 2)
                    / max(4.0, (min(h, w) * 0.12) ** 2)
                )
            ).astype(np.float32)
            if self.mode == "tiny":
                p[:] = 0.01
                p[h // 2, w // 2] = 0.9
            if self.mode == "lowpeak":
                p *= 0.1
        else:
            if self.mode == "large":
                p[h // 5 : 4 * h // 5, w // 5 : 4 * w // 5] = 1
            else:
                p[
                    h // 3 : h // 3 + max(2, h // 8), w // 3 : w // 3 + max(2, w // 8)
                ] = 1
            if self.mode == "multi":
                q = np.roll(p, w // 3, axis=1)
                return {
                    "scores": torch.tensor([0.8, 0.75]),
                    "masks": torch.from_numpy(np.stack([p, q])[:, None]),
                }
        tensor = torch.from_numpy(p[None, None])
        return {
            "scores": torch.tensor([0.8]),
            "masks": tensor > 0.5,
            "masks_logits": tensor,
        }

    def add_geometric_prompt(self, box, label, state):
        w, h = state["size"]
        cx, cy, bw, bh = box
        p = np.zeros((h, w), dtype=np.float32)
        p[
            max(0, int((cy - bh / 2) * h)) : min(h, int((cy + bh / 2) * h) + 1),
            max(0, int((cx - bw / 2) * w)) : min(w, int((cx + bw / 2) * w) + 1),
        ] = 1
        return {"scores": torch.tensor([0.8]), "masks": torch.from_numpy(p[None, None])}


class CoreTests(unittest.TestCase):
    def setUp(self):
        reset_runtime_trace()
        self.image = Image.fromarray(
            np.random.default_rng(2).integers(0, 256, (80, 96, 3), dtype=np.uint8)
        )
        self.ranked = [("frog", 0.6), ("owl", 0.3), ("lizard", 0.1)]
        self.generic = ["animal", "person", "camouflaged animal", "camouflaged object"]

    def test_frozen_config(self):
        from dataclasses import FrozenInstanceError

        with self.assertRaises(FrozenInstanceError):
            CONFIG.prompt_budget = 9

    def test_merge_disjoint_candidates(self):
        masks = np.zeros((2, 50, 50), dtype=np.uint8)
        masks[0, 5:15, 5:15] = 1
        masks[1, 30:40, 30:40] = 1
        result = _select_and_merge_sam3_masks(masks, [0.9, 0.8])
        self.assertEqual((result > 0).sum(), 200)

    def test_candidate_fallback_is_preserved(self):
        masks = np.ones((1, 20, 20), dtype=np.uint8)
        self.assertTrue((_select_and_merge_sam3_masks(masks, [0.1]) == 255).all())

    def test_components_keep_multiple(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[5:15, 5:15] = 255
        mask[30:38, 30:38] = 255
        mask[90, 90] = 255
        self.assertEqual((_keep_reasonable_components(mask) > 0).sum(), 164)

    def test_single_component_bypass(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[1, 1] = 255
        self.assertTrue(np.array_equal(mask, _keep_reasonable_components(mask)))

    def test_empty_crop(self):
        self.assertIsNone(_get_expanded_box_from_mask(np.zeros((20, 20))))

    def test_entropy_singleton(self):
        p = np.full((5, 5), 0.4, np.float32)
        np.testing.assert_array_equal(_entropy_weighted_fusion([p], [0.4]), p)

    def test_probability_threshold_restored(self):
        proc = FakeProcessor("weak")
        sam3_predict_raw_probs(proc, self.image, "owl")
        self.assertEqual(proc.confidence_threshold, 0.3)

    def test_small_nonempty_uses_crop_not_recovery(self):
        result = segment_ranked(
            FakeProcessor("small"), self.image, self.ranked, self.generic
        )
        self.assertTrue(result.local_reexamination)
        self.assertFalse(result.recovery_attempted)
        self.assertEqual(result.label, "owl")

    def test_large_nonempty_skips_crop_and_recovery(self):
        result = segment_ranked(
            FakeProcessor("large"), self.image, self.ranked, self.generic
        )
        self.assertFalse(result.local_reexamination)
        self.assertFalse(result.recovery_attempted)

    def test_empty_recovery_can_fail(self):
        result = segment_ranked(
            FakeProcessor("empty"), self.image, self.ranked, self.generic
        )
        self.assertTrue(result.recovery_attempted)
        self.assertFalse(result.recovery_succeeded)
        self.assertEqual(result.mask.sum(), 0)

    def test_weak_response_is_recovered(self):
        result = segment_ranked(
            FakeProcessor("weak"), self.image, self.ranked, self.generic
        )
        self.assertTrue(result.recovery_succeeded)
        self.assertEqual(result.trace["tier2_prompt_count"], 6)
        self.assertEqual(result.trace["tta_views"], 2)

    def test_lowpeak_stays_empty(self):
        result = segment_ranked(
            FakeProcessor("lowpeak"), self.image, self.ranked, self.generic
        )
        self.assertFalse(result.recovery_succeeded)

    def test_training_path_blocked(self):
        for value in ["/x/Train/a.jpg", "/x/camo_dev/a.jpg", "/x/training/a.jpg"]:
            with self.assertRaises(ValueError):
                check_input_path(value)

    def test_dev_dataset_not_registered(self):
        with self.assertRaises(ValueError):
            test_images("/datasets", "camo_dev")
        self.assertEqual(set(DATASETS), {"camo", "cod10k", "chameleon", "nc4k"})

    def test_duplicate_stems_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("same.jpg", "same.png"):
                self.image.save(Path(tmp) / name)
            with self.assertRaises(ValueError):
                collect_images(tmp)

    def test_model_receives_no_ground_truth(self):
        import inspect
        from maskcue.pipeline import MaskCue

        self.assertEqual(
            list(inspect.signature(MaskCue.predict).parameters), ["self", "image"]
        )

    def test_metric_perfect_prediction(self):
        from maskcue.metrics import score_dataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gt = root / "CHAMELEON/GT"
            gt.mkdir(parents=True)
            out = root / "out/chameleon/masks"
            out.mkdir(parents=True)
            mask = np.zeros((32, 32), np.uint8)
            mask[8:24, 8:24] = 255
            Image.fromarray(mask).save(gt / "sample.png")
            Image.fromarray(mask).save(out / "sample.png")
            metrics = score_dataset(
                root, "chameleon", [Path("sample.jpg")], root / "out"
            )
            self.assertEqual(metrics["MAE"], 0)
            self.assertEqual(metrics["IoU"], 1)


if __name__ == "__main__":
    unittest.main()
