import numpy as np
from PIL import Image
from .config import CONFIG
from .prompts import (
    _GENERIC_FALLBACKS,
    _GENERIC_RESCUE_FALLBACKS,
    _build_prompt_variants,
)
from .masks import sam3_predict_mask_single, _get_expanded_box_from_mask


def sam3_predict_mask_with_fallback(
    processor,
    image_pil,
    label_list,
    generic_fallbacks=None,
    mask_threshold=0.5,
    use_prompt_variants=False,
):
    """带 fallback 的分割：依次尝试 top-K 标签，再尝试泛类兜底，直到得到非空 mask

    label_list: [(label, prob), ...] 由 clip_predict_label 返回的 top-K 列表
    返回: (mask_bin, used_label, used_prob, tried_count)
    """
    if generic_fallbacks is None:
        generic_fallbacks = _GENERIC_FALLBACKS

    inference_state = None
    # 第一轮：尝试 CLIP top-K 具体标签
    for i, (label, prob) in enumerate(label_list):
        prompts = _build_prompt_variants(label) if use_prompt_variants else [label]
        for prompt in prompts:
            mask_bin, inference_state = sam3_predict_mask_single(
                processor,
                image_pil,
                prompt,
                inference_state,
                mask_threshold=mask_threshold,
            )
            if mask_bin.sum() > 0:
                return mask_bin, label, prob, i + 1
    # 第二轮：尝试泛类兜底标签 (animal / person)
    tried = len(label_list)
    for generic in generic_fallbacks:
        tried += 1
        prompts = _build_prompt_variants(generic) if use_prompt_variants else [generic]
        for prompt in prompts:
            mask_bin, inference_state = sam3_predict_mask_single(
                processor,
                image_pil,
                prompt,
                inference_state,
                mask_threshold=mask_threshold,
            )
            if mask_bin.sum() > 0:
                return mask_bin, generic, 0.0, tried
    # 全部尝试后仍然空白
    w, h = image_pil.size
    return np.zeros((h, w), dtype=np.uint8), label_list[0][0], label_list[0][1], tried


def ordered_retry(processor, image, ranked, generic):
    """Try prompts in order and return the first non-empty mask."""
    schedule = [
        (0.5, False, generic),
        (0.4, True, generic),
        (0.35, True, generic + _GENERIC_RESCUE_FALLBACKS),
    ]
    total = 0
    retried = False
    for index, (threshold, variants, fallbacks) in enumerate(schedule):
        mask, label, score, tried = sam3_predict_mask_with_fallback(
            processor,
            image,
            ranked,
            generic_fallbacks=fallbacks,
            mask_threshold=threshold,
            use_prompt_variants=variants,
        )
        total += tried
        retried = index > 0
        if mask.sum() > 0:
            return mask, label, score, total, retried
    return mask, label, score, total, retried


def spatial_recheck(processor, image, base_mask, ranked, generic):
    """One context crop enclosing all predicted foreground, not per-instance crops."""
    foreground = int((base_mask > 0).sum())
    if foreground == 0:
        return base_mask, 0, False, False
    height, width = base_mask.shape[:2]
    ratio = foreground / float(height * width + 1e-9)
    if ratio > CONFIG.local_reexamination_max_area:
        return base_mask, 0, False, False
    box = _get_expanded_box_from_mask(
        base_mask, expand_ratio=CONFIG.local_reexamination_expansion
    )
    if box is None:
        return base_mask, 0, False, False
    x0, y0, x1, y1 = box
    crop = image.crop(box)
    crop_mask, _, _, tried, retried = ordered_retry(processor, crop, ranked, generic)
    if int((crop_mask > 0).sum()) == 0:
        return base_mask, tried, retried, False
    target_w, target_h = x1 - x0, y1 - y0
    if crop_mask.shape != (target_h, target_w):
        crop_mask = np.array(
            Image.fromarray(crop_mask).resize((target_w, target_h), Image.NEAREST),
            dtype=np.uint8,
        )
    refined = base_mask.copy()
    refined[y0:y1, x0:x1] = np.maximum(refined[y0:y1, x0:x1], crop_mask)
    return refined, tried, retried, True
