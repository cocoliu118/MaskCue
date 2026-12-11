"""One public inference route: mask-feedback prompting and local re-examination; PMR only for empty Stage I."""

from dataclasses import dataclass
import numpy as np
from .config import CONFIG
from .prompts import _DEFAULT_CAMO_LABELS_CORE, split_specific_and_generic_labels
from .runtime import reset_runtime_trace, get_runtime_trace
from .semantic import ordered_retry, spatial_recheck
from .recovery import sam3_adaptive_percentile_rescue


@dataclass
class Prediction:
    mask: np.ndarray
    label: str
    score: float
    tried: int
    retried: bool
    local_reexamination: bool
    recovery_attempted: bool
    recovery_succeeded: bool
    trace: dict


def segment_ranked(processor, image, ranked, generic):
    """Infer from ranked concepts. No ground-truth or dataset argument exists."""
    if not ranked:
        raise ValueError("At least one ranked semantic concept is required")
    mask, label, score, tried, retried = ordered_retry(
        processor, image, ranked, generic
    )
    mask, crop_tried, crop_retried, reexamined = spatial_recheck(
        processor, image, mask, ranked, generic
    )
    tried += crop_tried
    retried = retried or crop_retried
    attempted = bool(mask.sum() == 0)
    recovered = False
    if attempted:
        candidate, new_label, peak, rescued = sam3_adaptive_percentile_rescue(
            processor,
            image,
            ranked,
            generic,
            target_area_ratio=CONFIG.fallback_target_area,
            min_area_ratio=CONFIG.tiny_area,
            min_peak_prob=CONFIG.minimum_peak,
            entropy_fusion_topk=CONFIG.entropy_topk,
            prompt_budget=CONFIG.prompt_budget,
            tta_views=CONFIG.tta_views,
        )
        if rescued:
            mask, label, score, recovered = candidate, new_label, peak, True
    return Prediction(
        mask,
        label,
        float(score),
        int(tried),
        bool(retried),
        bool(reexamined),
        attempted,
        recovered,
        get_runtime_trace(),
    )


class MaskCue:
    """Sequential single-process predictor; processor state is not thread-safe."""

    def __init__(self, clip_model, preprocess, processor, device="cuda"):
        self.clip_model, self.preprocess = clip_model, preprocess
        self.processor, self.device = processor, device
        self.labels, self.generic = split_specific_and_generic_labels(
            _DEFAULT_CAMO_LABELS_CORE
        )

    def predict(self, image):
        from .clip_ranking import clip_predict_label

        image = image.convert("RGB")
        reset_runtime_trace()
        ranked = clip_predict_label(
            self.clip_model,
            self.preprocess,
            image,
            self.labels,
            device=self.device,
            topk=CONFIG.topk,
        )
        return segment_ranked(self.processor, image, ranked, self.generic)
