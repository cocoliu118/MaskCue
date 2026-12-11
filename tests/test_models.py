import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from maskcue.models import configure_image_decoder, resolve_clip


class ModelSettingsTests(unittest.TestCase):
    def test_clip_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for size in (224, 336):
                (root / "config.json").write_text(
                    json.dumps(
                        {
                            "model_type": "clip",
                            "vision_config": {"patch_size": 14, "image_size": size},
                        }
                    )
                )
                if size == 224:
                    with self.assertRaises(ValueError):
                        resolve_clip(root)
                else:
                    self.assertEqual(resolve_clip(root), root.resolve())

    def test_pixel_decoder_uses_paper_setting(self):
        decoder = SimpleNamespace(interpolation_mode="nearest")
        model = SimpleNamespace(
            segmentation_head=SimpleNamespace(pixel_decoder=decoder)
        )
        configure_image_decoder(model)
        self.assertEqual(decoder.interpolation_mode, "bilinear")
