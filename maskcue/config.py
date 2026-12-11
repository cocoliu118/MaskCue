"""Current fixed configuration, not a parameter-search interface."""

from dataclasses import asdict, dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class Config:
    topk: int = 5
    sam3_confidence: float = 0.3
    local_reexamination_max_area: float = 0.15
    local_reexamination_expansion: float = 1.8
    prompt_budget: int = 6
    tta_views: int = 2
    entropy_topk: int = 5
    minimum_peak: float = 0.15
    tiny_area: float = 0.003
    fallback_target_area: float = 0.05


CONFIG = Config()
MASK_OPTIONS = MappingProxyType(
    {
        "merge_multiple_masks": True,
        "keep_multiple_components": True,
        "mask_min_score": 0.15,
        "mask_score_ratio": 0.55,
        "mask_duplicate_iou": 0.75,
        "component_min_area_ratio": 0.001,
        "component_min_relative": 0.15,
    }
)


def configuration():
    return {
        "pipeline": asdict(CONFIG),
        "mask_options": dict(MASK_OPTIONS),
        "semantic_ensemble": False,
        "local_reexamination_mode": "legacy",
        "recovery_trigger": "stage1_empty_only",
        "clip_backend": "transformers_local_slow_image_processor",
        "entropy": True,
        "tta": True,
        "hfc": True,
        "box_refine": True,
        "percentile_fallback": True,
    }
