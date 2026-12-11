"""Only formal test splits are registered. No development split or GT-based selection."""

from pathlib import Path
import re

DATASETS = {
    "chameleon": ("CHAMELEON/Imgs", "CHAMELEON/GT", 76),
    "camo": ("CAMO/Images/Test", "CAMO/GT/Test", 250),
    "cod10k": ("COD10K-v3/Test/Image", "COD10K-v3/Test/GT_Object", 2026),
    "nc4k": ("NC4K/Imgs", "NC4K/GT", 4121),
}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def check_input_path(path):
    path = Path(path)
    for value in (str(path), str(path.resolve())):
        parts = value.replace("\\", "/").lower().split("/")
        if any(
            re.fullmatch(r"train(?:ing|\d+)?|camo_dev|cod10k_dev", p) for p in parts
        ):
            raise ValueError(f"Training/development input is not permitted: {path}")
    return path.resolve()


def collect_images(path):
    path = check_input_path(path)
    if not path.is_dir():
        raise NotADirectoryError(f"Expected a benchmark image directory: {path}")
    images = sorted(
        p for p in path.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS
    )
    if not images:
        raise ValueError(f"No images in {path}")
    stems = [p.stem for p in images]
    if len(stems) != len(set(stems)):
        raise ValueError("Duplicate image stems would overwrite masks")
    for p in images:
        check_input_path(p)
    return images


def test_images(dataset_root, name):
    if name not in DATASETS:
        raise ValueError(f"Not a formal test set: {name}")
    image_suffix, _, count = DATASETS[name]
    root = check_input_path(Path(dataset_root) / image_suffix)
    images = collect_images(root)
    if name == "cod10k":
        images = [p for p in images if "-CAM-" in p.name]
    if len(images) != count:
        raise ValueError(f"{name}: expected {count}, found {len(images)}")
    if any(not p.resolve().is_relative_to(root) for p in images):
        raise ValueError("Image symlink escapes the formal test directory")
    return images


def ground_truth_path(dataset_root, name, image):
    """Called only by the separate scoring stage."""
    _, suffix, _ = DATASETS[name]
    root = check_input_path(Path(dataset_root) / suffix)
    path = root / (image.stem + ".png")
    if not path.is_file():
        candidates = [
            p for p in root.glob(image.stem + ".*") if p.suffix.lower() in EXTENSIONS
        ]
        if len(candidates) != 1:
            raise FileNotFoundError(f"Ambiguous/missing ground truth for {image}")
        path = candidates[0]
    if not check_input_path(path).is_relative_to(root):
        raise ValueError("Ground-truth symlink escapes the formal test directory")
    return path
