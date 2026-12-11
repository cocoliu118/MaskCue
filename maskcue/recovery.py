import numpy as np
import torch
from PIL import Image
from .runtime import _trace_add
from .prompts import (
    _GENERIC_FALLBACKS,
    _GENERIC_RESCUE_FALLBACKS,
    _build_prompt_variants,
)
from .masks import (
    sam3_predict_raw_probs,
    _keep_reasonable_components,
    _connected_components_numpy,
)


def _extract_hfc_saliency(image_pil):
    "High-frequency texture/edge response used as a spatial weight; it is not a foreground detector."
    import cv2

    img_np = np.array(image_pil)
    if img_np.ndim == 3:
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    else:
        gray = img_np
    gray_f = gray.astype(np.float32) / 255.0

    lap = np.abs(cv2.Laplacian(gray_f, cv2.CV_32F, ksize=5))

    blur = cv2.GaussianBlur(lap, (0, 0), sigmaX=max(3, min(gray.shape) // 60))

    mx = blur.max()
    if mx > 1e-6:
        blur = blur / mx

    return blur.astype(np.float32)


def _tta_flip_ensemble(
    processor,
    image_pil,
    prompt_label,
    inference_state=None,
    view_count=4,
):
    "Align flipped soft maps and take their geometric mean. The public pipeline uses exactly original + horizontal flip (view_count=2)."
    from PIL import ImageOps

    _trace_add("tta_calls")
    _trace_add("tta_views", view_count)

    views = [
        ("orig", image_pil, lambda p: p),
        ("hflip", ImageOps.mirror(image_pil), lambda p: np.fliplr(p)),
        ("vflip", ImageOps.flip(image_pil), lambda p: np.flipud(p)),
        (
            "hvflip",
            ImageOps.flip(ImageOps.mirror(image_pil)),
            lambda p: np.flipud(np.fliplr(p)),
        ),
    ]
    views = views[:view_count]

    all_probs = []
    best_score = 0.0
    inf_state_orig = inference_state

    for name, view_img, reverse_fn in views:
        if name == "orig":
            probs, score, inf_state_orig = sam3_predict_raw_probs(
                processor, view_img, prompt_label, inference_state
            )
        else:
            probs, score, _ = sam3_predict_raw_probs(
                processor, view_img, prompt_label, None
            )
        best_score = max(best_score, score)

        unflipped = reverse_fn(probs)

        h_orig, w_orig = image_pil.size[1], image_pil.size[0]
        if unflipped.shape != (h_orig, w_orig):
            from PIL import Image as _Img

            unflipped = np.array(
                _Img.fromarray(unflipped).resize((w_orig, h_orig), _Img.BILINEAR),
                dtype=np.float32,
            )

        all_probs.append(np.clip(unflipped, 1e-7, 1.0))

    log_sum = np.zeros_like(all_probs[0], dtype=np.float64)
    for p in all_probs:
        log_sum += np.log(p.astype(np.float64))
    fused = np.exp(log_sum / len(all_probs)).astype(np.float32)

    return fused, best_score, inf_state_orig


def _entropy_weighted_fusion(prompt_probs_list, prompt_peaks_list):
    "Peak-weighted average modulated by mean per-map Bernoulli entropy. This is not a measure of disagreement between prompts."
    _trace_add("entropy_fusion_calls")
    if len(prompt_probs_list) == 1:
        return prompt_probs_list[0]

    eps = 1e-7
    stacked = np.stack(prompt_probs_list, axis=0).astype(np.float64)
    peaks = np.array(prompt_peaks_list, dtype=np.float64)

    peak_weights = peaks / (peaks.sum() + eps)

    weighted_mean = np.zeros_like(stacked[0])
    for i in range(len(prompt_probs_list)):
        weighted_mean += peak_weights[i] * stacked[i]

    pixel_entropies = np.zeros_like(weighted_mean)
    for i in range(len(prompt_probs_list)):
        p = np.clip(stacked[i], eps, 1.0 - eps)
        pixel_entropies += peak_weights[i] * (-p * np.log(p) - (1 - p) * np.log(1 - p))

    max_entropy = np.log(2.0)
    confidence = 1.0 - pixel_entropies / max_entropy
    confidence = np.clip(confidence, 0.0, 1.0)

    fused = (weighted_mean * confidence).astype(np.float32)

    mx = fused.max()
    if mx > eps:
        fused = fused / mx

    return fused


def sam3_adaptive_percentile_rescue(
    processor,
    image_pil,
    label_list,
    generic_fallbacks=None,
    target_area_ratio=0.05,
    min_area_ratio=0.003,
    min_peak_prob=0.15,
    enable_entropy_fusion=True,
    enable_tta=True,
    enable_hfc=True,
    enable_box_refine=True,
    enable_percentile_fallback=True,
    entropy_fusion_topk=5,
    prompt_budget=6,
    tta_views=2,
):
    "Recover an empty Stage-I prediction using a fixed prompt budget, entropy modulation, aligned two-view evidence, texture weighting, thresholding and region processing."
    if generic_fallbacks is None:
        generic_fallbacks = _GENERIC_FALLBACKS

    inference_state = None
    best_label = label_list[0][0] if label_list else "animal"

    all_prompts = []
    seen = set()
    for label, _prob in label_list:
        for v in _build_prompt_variants(label):
            if v not in seen:
                seen.add(v)
                all_prompts.append((v, label))
    for fb in list(dict.fromkeys(generic_fallbacks + _GENERIC_RESCUE_FALLBACKS)):
        for v in _build_prompt_variants(fb):
            if v not in seen:
                seen.add(v)
                all_prompts.append((v, fb))
    initial_budget = min(
        len(all_prompts),
        prompt_budget
        if prompt_budget is not None and prompt_budget > 0
        else len(all_prompts),
    )
    # --- Phase 1: collect probability maps from the fixed prompt budget ---
    prompt_results = []
    for prompt, label in all_prompts[:initial_budget]:
        probs, _sam3_score, inference_state = sam3_predict_raw_probs(
            processor, image_pil, prompt, inference_state
        )
        peak = float(probs.max())
        if peak > 0:
            prompt_results.append((probs, peak, label, prompt))

    if not prompt_results:
        w, h = image_pil.size
        return np.zeros((h, w), dtype=np.uint8), best_label, 0.0, False

    _trace_add("tier2_prompt_count", initial_budget)

    prompt_results.sort(key=lambda x: -x[1])
    best_peak = prompt_results[0][1]
    best_label = prompt_results[0][2]
    best_prompt = prompt_results[0][3]

    if best_peak < min_peak_prob:
        w, h = image_pil.size
        return np.zeros((h, w), dtype=np.uint8), best_label, 0.0, False

    # --- Phase 2: Entropy-weighted multi-prompt fusion ---
    topk_items = prompt_results[:entropy_fusion_topk]
    if enable_entropy_fusion and len(topk_items) > 1:
        fused_probs = _entropy_weighted_fusion(
            [p for p, _, _, _ in topk_items],
            [pk for _, pk, _, _ in topk_items],
        )
    else:
        fused_probs = topk_items[0][0]

    # --- Phase 3: configurable flip-TTA ensemble ---
    if enable_tta:
        tta_probs, _, inference_state = _tta_flip_ensemble(
            processor,
            image_pil,
            best_prompt,
            inference_state,
            view_count=tta_views,
        )
        fused_probs = 0.5 * fused_probs + 0.5 * tta_probs

    # --- Phase 4: HFC saliency weighting ---
    if enable_hfc:
        hfc_weight = _extract_hfc_saliency(image_pil)
        h_p, w_p = fused_probs.shape[:2]
        if hfc_weight.shape != (h_p, w_p):
            import cv2

            hfc_weight = cv2.resize(hfc_weight, (w_p, h_p))
        fused_probs = fused_probs * (0.6 + 0.4 * hfc_weight)
        _trace_add("hfc_calls")

    # --- Phase 5: Adaptive thresholding ---
    fused_peak = float(fused_probs.max())
    adaptive_thresh = max(fused_peak * 0.5, min_peak_prob)
    mask_bin = (fused_probs >= adaptive_thresh).astype(np.uint8) * 255

    total_pixels = fused_probs.size
    if (
        enable_percentile_fallback
        and mask_bin.sum() / 255 < min_area_ratio * total_pixels
    ):
        _trace_add("percentile_fallback_calls")
        pct_thresh = np.percentile(fused_probs, 100.0 * (1.0 - target_area_ratio))
        pct_thresh = max(pct_thresh, min_peak_prob * 0.5)
        mask_bin = (fused_probs >= pct_thresh).astype(np.uint8) * 255

    # Keep multiple plausible object components instead of only the largest one.
    if mask_bin.sum() > 0:
        mask_bin = _keep_reasonable_components(mask_bin)

    # --- Phase 6: Box-guided refinement via SAM3 geometric prompt ---
    if (
        enable_box_refine
        and mask_bin.sum() > 0
        and len(_connected_components_numpy((mask_bin > 0).astype(np.uint8))) <= 1
    ):
        _trace_add("box_refine_calls")
        box_refined = _box_guided_refine(
            processor, image_pil, mask_bin, inference_state
        )
        if box_refined is not None and box_refined.sum() > 0:
            refined_area = (box_refined > 0).sum()
            original_area = (mask_bin > 0).sum()
            ratio = refined_area / max(original_area, 1)
            if 0.2 < ratio < 5.0:
                mask_bin = box_refined
                _trace_add("box_refine_accepted")

    return mask_bin, best_label, best_peak, (mask_bin.sum() > 0)


def _box_guided_refine(processor, image_pil, mask_bin, inference_state):
    "Decode a geometric box prompt from the recovered component; acceptance is checked by the caller."
    ys, xs = np.where(mask_bin > 0)
    if len(xs) == 0:
        return None

    w_img, h_img = image_pil.size
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())

    # Expand box by 10% for context
    bw = x1 - x0
    bh = y1 - y0
    x0 = max(0, x0 - bw * 0.1)
    y0 = max(0, y0 - bh * 0.1)
    x1 = min(w_img - 1, x1 + bw * 0.1)
    y1 = min(h_img - 1, y1 + bh * 0.1)

    cx = (x0 + x1) / 2.0 / w_img
    cy = (y0 + y1) / 2.0 / h_img
    nw = (x1 - x0) / w_img
    nh = (y1 - y0) / h_img

    processor.reset_all_prompts(inference_state)
    output = processor.add_geometric_prompt(
        box=[cx, cy, nw, nh], label=True, state=inference_state
    )
    masks = output["masks"]
    if masks is None:
        return None
    masks_np = (
        masks.detach().cpu().to(torch.float32).numpy()
        if torch.is_tensor(masks)
        else np.asarray(masks)
    )
    if not masks_np.size:
        return None
    scores = output["scores"]
    scores_np = (
        scores.detach().cpu().to(torch.float32).numpy()
        if torch.is_tensor(scores)
        else np.asarray(scores)
    )
    if scores is None or scores_np.size != len(masks_np):
        raise ValueError("Expected one SAM3 object score per box-prompt mask")
    best_idx = int(scores_np.argmax())
    mask = np.squeeze(masks_np[best_idx])
    if mask.min() < 0 or mask.max() > 1:
        mask = 1.0 / (1.0 + np.exp(-mask))
    return (mask >= 0.5).astype(np.uint8) * 255
