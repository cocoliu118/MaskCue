"""Load the frozen image models used by MaskCue."""

import hashlib
import json
import os
import sys
from pathlib import Path

SAM3_REVISION = "a13e358df479a80938c8bfed0e0754bea8fdb277"
CLIP_REVISION = "ce19dc912ca5cd21c8a653c79e251e808ccabcd1"
SAM3_FILES = {
    "sam3/model_builder.py": "a9ae7c4716f5837010b065e01aeb6aeabe0f6a463180edabe6e445782e01e96f",
    "sam3/model/maskformer_segmentation.py": "bf19bc5a6ffbc9a706a2c7c0eeafafcdd170aa6b44869f3f1326641e25cd10c0",
    "sam3/model/sam3_image_processor.py": "271f25b2d72d4b37579e354a75a52ec96393bb87fe32e1272db3cc2f1e5cee03",
    "assets/bpe_simple_vocab_16e6.txt.gz": "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a",
}


def sam3_checkout():
    default = Path(__file__).resolve().parents[1] / "vendor" / "sam3"
    root = Path(os.environ.get("MASKCUE_SAM3_DIR", default)).expanduser().resolve()
    for rel, expected in SAM3_FILES.items():
        p = root / rel
        if not p.is_file():
            raise FileNotFoundError(
                f"Missing {p}. See the SAM 3 checkout in README.md."
            )
        data = p.read_bytes()
        if p.suffix == ".py":
            data = data.replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected {rel}; use SAM 3 revision {SAM3_REVISION}.")
    return root


def resolve_clip(path=None):
    if path is None:
        raise ValueError("Pass --clip-model with a local CLIP ViT-L/14@336px snapshot.")
    root = Path(path).expanduser().resolve()
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    vision = config.get("vision_config", {})
    if (
        config.get("model_type"),
        vision.get("patch_size"),
        vision.get("image_size"),
    ) != ("clip", 14, 336):
        raise ValueError(
            "Expected openai/clip-vit-large-patch14-336, not the 224px model."
        )
    return root


def configure_image_decoder(model):
    # Table I uses bilinear interpolation when adding adjacent pyramid levels.
    # For bilinear mode, PyTorch's unspecified align_corners is equivalent to False.
    model.segmentation_head.pixel_decoder.interpolation_mode = "bilinear"


def load_models(checkpoint, clip_model=None, device="cuda"):
    root = sam3_checkout()
    sys.path.insert(0, str(root))
    import sam3

    if Path(sam3.__file__).resolve().parent != root / "sam3":
        raise RuntimeError(
            "A different sam3 is already imported; start a fresh process."
        )
    from transformers import CLIPImageProcessor, CLIPModel
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    from .config import CONFIG

    checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
    clip_path = resolve_clip(clip_model)
    model = CLIPModel.from_pretrained(str(clip_path), local_files_only=True)
    preprocess = CLIPImageProcessor.from_pretrained(
        str(clip_path), local_files_only=True
    )
    model.to(device).eval().requires_grad_(False)
    model._clip_backend = "transformers"
    sam = build_sam3_image_model(
        checkpoint_path=str(checkpoint),
        device=device,
        bpe_path=str(root / "assets/bpe_simple_vocab_16e6.txt.gz"),
        load_from_HF=False,
    )
    configure_image_decoder(sam)
    sam.eval().requires_grad_(False)
    processor = Sam3Processor(
        sam, device=device, confidence_threshold=CONFIG.sam3_confidence
    )
    return model, preprocess, processor, clip_path
