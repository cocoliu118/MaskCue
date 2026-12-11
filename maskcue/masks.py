import numpy as np
import torch
from .runtime import _trace_add
from .config import MASK_OPTIONS as _INFERENCE_OPTIONS


def _mask_iou(mask_a, mask_b):
    a = mask_a > 0
    b = mask_b > 0
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / max(union, 1))


def _normalize_mask_prob(mask):
    mask = np.squeeze(mask).astype(np.float32)
    if mask.min() < 0 or mask.max() > 1:
        mask = 1.0 / (1.0 + np.exp(-mask.astype(np.float64)))
    return mask.astype(np.float32)


def _select_and_merge_sam3_masks(
    masks_np,
    scores_np,
    mask_threshold=0.5,
    min_score=0.15,
    score_ratio=0.55,
    min_area_ratio=0.001,
    max_area_ratio=0.65,
    duplicate_iou=0.75,
    max_masks=5,
):
    """Keep multiple reliable SAM3 masks for the same prompt and union them."""
    _trace_add("sam3_calls")
    min_score = _INFERENCE_OPTIONS["mask_min_score"]
    score_ratio = _INFERENCE_OPTIONS["mask_score_ratio"]
    duplicate_iou = _INFERENCE_OPTIONS["mask_duplicate_iou"]
    scores_np = np.asarray(scores_np, dtype=np.float32).reshape(-1)
    masks_np = np.asarray(masks_np)
    if masks_np.ndim == 2:
        masks_np = masks_np[None, ...]
    elif masks_np.ndim > 3:
        masks_np = np.squeeze(masks_np)
        if masks_np.ndim == 2:
            masks_np = masks_np[None, ...]

    if len(scores_np) == 0 or masks_np.shape[0] == 0:
        return None

    n = min(len(scores_np), masks_np.shape[0])
    _trace_add("multi_mask_candidates", n)
    order = np.argsort(-scores_np[:n])
    best_score = float(scores_np[order[0]])
    score_cutoff = max(min_score, best_score * score_ratio)

    selected = []
    fallback = None
    for idx in order:
        prob = _normalize_mask_prob(masks_np[idx])
        mask_bin = (prob >= mask_threshold).astype(np.uint8) * 255
        area_ratio = float((mask_bin > 0).sum()) / float(mask_bin.size)

        if fallback is None:
            fallback = mask_bin

        if scores_np[idx] < score_cutoff:
            continue
        if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
            continue
        if any(_mask_iou(mask_bin, prev) >= duplicate_iou for prev in selected):
            continue

        selected.append(mask_bin)
        if len(selected) >= max_masks:
            break

    if not selected:
        return fallback

    _trace_add("multi_mask_selected", len(selected))
    if len(selected) > 1:
        _trace_add("multi_mask_calls")
    if not _INFERENCE_OPTIONS["merge_multiple_masks"]:
        return selected[0]

    merged = np.zeros_like(selected[0], dtype=np.uint8)
    for mask_bin in selected:
        merged = np.maximum(merged, mask_bin)
    return merged


def _keep_reasonable_components(
    mask_bin,
    min_area_ratio=0.001,
    min_rel_largest=0.15,
    max_components=6,
):
    """Preserve multiple plausible objects while dropping tiny fragments."""
    min_area_ratio = _INFERENCE_OPTIONS["component_min_area_ratio"]
    min_rel_largest = _INFERENCE_OPTIONS["component_min_relative"]
    mask01 = (mask_bin > 0).astype(np.uint8)
    if mask01.sum() == 0:
        return mask_bin

    comps = _connected_components_numpy(mask01)
    _trace_add("component_filter_calls")
    _trace_add("components_before", len(comps))
    if len(comps) <= 1:
        _trace_add("components_after", len(comps))
        return mask_bin

    total = float(mask01.size)
    largest = max(len(ys) for ys, _ in comps)
    min_abs = max(1, int(round(total * min_area_ratio)))
    kept = []
    for ys, xs in comps:
        area = len(ys)
        if area >= min_abs and area >= largest * min_rel_largest:
            kept.append((ys, xs, area))

    if not kept:
        ys, xs = max(comps, key=lambda c: len(c[0]))
        kept = [(ys, xs, len(ys))]

    kept.sort(key=lambda item: -item[2])
    if not _INFERENCE_OPTIONS["keep_multiple_components"]:
        kept = kept[:1]
    clean = np.zeros_like(mask01)
    for ys, xs, _area in kept[:max_components]:
        clean[ys, xs] = 1
    _trace_add("components_after", min(len(kept), max_components))
    return (clean * 255).astype(np.uint8)


def sam3_predict_mask_single_scored(
    processor,
    image_pil,
    prompt_label,
    inference_state=None,
    mask_threshold=0.5,
):
    """Return a prompt mask, shared image state, and strongest SAM3 score."""
    if inference_state is None:
        inference_state = processor.set_image(image_pil)
    # 重置之前的 prompt，再设新的
    processor.reset_all_prompts(inference_state)
    output = processor.set_text_prompt(state=inference_state, prompt=prompt_label)

    masks = output.get("masks")
    scores = output.get("scores")

    if scores is None or (torch.is_tensor(scores) and scores.numel() == 0):
        w, h = image_pil.size
        return np.zeros((h, w), dtype=np.uint8), inference_state, 0.0

    scores_np = (
        scores.detach().cpu().to(torch.float32).numpy()
        if torch.is_tensor(scores)
        else np.asarray(scores)
    )
    masks_np = (
        masks.detach().cpu().to(torch.float32).numpy()
        if torch.is_tensor(masks)
        else np.asarray(masks)
    )

    mask_bin = _select_and_merge_sam3_masks(
        masks_np,
        scores_np,
        mask_threshold=mask_threshold,
    )
    if mask_bin is None:
        w, h = image_pil.size
        mask_bin = np.zeros((h, w), dtype=np.uint8)
    return mask_bin, inference_state, float(np.max(scores_np))


def sam3_predict_mask_single(
    processor,
    image_pil,
    prompt_label,
    inference_state=None,
    mask_threshold=0.5,
):
    """Return a binary SAM3 mask while optionally reusing image features."""
    mask, inference_state, _ = sam3_predict_mask_single_scored(
        processor,
        image_pil,
        prompt_label,
        inference_state=inference_state,
        mask_threshold=mask_threshold,
    )
    return mask, inference_state


def sam3_predict_raw_probs(processor, image_pil, prompt_label, inference_state=None):
    """与 sam3_predict_mask_single 相同，但返回原始 soft 概率图(float32 0~1)。

    关键区别：临时将 confidence_threshold 设为 0，这样即使 SAM3 对该 prompt
    的置信度很低，也不会被内部过滤掉，从而可以拿到 soft mask 做自适应阈值。

    Returns: (probs_hw, sam3_score, inference_state)
    """
    if inference_state is None:
        inference_state = processor.set_image(image_pil)

    orig_thresh = processor.confidence_threshold
    processor.confidence_threshold = 0.0

    try:
        processor.reset_all_prompts(inference_state)
        output = processor.set_text_prompt(state=inference_state, prompt=prompt_label)

        masks_logits = output.get("masks_logits")
        scores = output.get("scores")

        if scores is None or (torch.is_tensor(scores) and scores.numel() == 0):
            w, h = image_pil.size
            return np.zeros((h, w), dtype=np.float32), 0.0, inference_state

        scores_np = (
            scores.detach().cpu().to(torch.float32).numpy()
            if torch.is_tensor(scores)
            else np.asarray(scores)
        )

        if (
            masks_logits is not None
            and torch.is_tensor(masks_logits)
            and masks_logits.numel() > 0
        ):
            logits_np = masks_logits.detach().cpu().to(torch.float32).numpy()
        else:
            masks = output.get("masks")
            if masks is None or (torch.is_tensor(masks) and masks.numel() == 0):
                w, h = image_pil.size
                return np.zeros((h, w), dtype=np.float32), 0.0, inference_state
            logits_np = masks.detach().cpu().to(torch.float32).numpy()

        best_idx = int(scores_np.argmax())
        probs = np.squeeze(logits_np[best_idx])

        if probs.min() < 0 or probs.max() > 1:
            probs = 1.0 / (1.0 + np.exp(-probs.astype(np.float64)))

        return probs.astype(np.float32), float(scores_np[best_idx]), inference_state
    finally:
        processor.confidence_threshold = orig_thresh


def _connected_components_numpy(mask01):
    """Return connected components as lists of (ys, xs)."""
    H, W = mask01.shape
    visited = np.zeros((H, W), dtype=np.uint8)
    components = []
    neighbors = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    for y in range(H):
        for x in range(W):
            if mask01[y, x] == 0 or visited[y, x] == 1:
                continue
            stack = [(y, x)]
            visited[y, x] = 1
            ys = []
            xs = []
            while stack:
                cy, cx = stack.pop()
                ys.append(cy)
                xs.append(cx)
                for dy, dx in neighbors:
                    ny = cy + dy
                    nx = cx + dx
                    if ny < 0 or ny >= H or nx < 0 or nx >= W:
                        continue
                    if mask01[ny, nx] == 0 or visited[ny, nx] == 1:
                        continue
                    visited[ny, nx] = 1
                    stack.append((ny, nx))
            components.append(
                (np.array(ys, dtype=np.int32), np.array(xs, dtype=np.int32))
            )
    return components


def _get_expanded_box_from_mask(mask_bin, expand_ratio=1.8, min_size=32):
    ys, xs = np.where(mask_bin > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())

    w = max(1, x1 - x0 + 1)
    h = max(1, y1 - y0 + 1)
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5

    new_w = max(min_size, int(round(w * expand_ratio)))
    new_h = max(min_size, int(round(h * expand_ratio)))

    H, W = mask_bin.shape[:2]
    nx0 = int(round(cx - new_w * 0.5))
    ny0 = int(round(cy - new_h * 0.5))
    nx1 = nx0 + new_w
    ny1 = ny0 + new_h

    if nx0 < 0:
        nx1 -= nx0
        nx0 = 0
    if ny0 < 0:
        ny1 -= ny0
        ny0 = 0
    if nx1 > W:
        shift = nx1 - W
        nx0 = max(0, nx0 - shift)
        nx1 = W
    if ny1 > H:
        shift = ny1 - H
        ny0 = max(0, ny0 - shift)
        ny1 = H

    if nx1 <= nx0 or ny1 <= ny0:
        return None
    return nx0, ny0, nx1, ny1
