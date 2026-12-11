import torch
import open_clip

_CLIP_TEXT_FEATURE_CACHE = {}


def clip_predict_label(model, preprocess, image_pil, labels, device="cpu", topk=5):
    """Zero-shot classification. Supports both open_clip and transformers CLIP models."""
    backend = getattr(model, "_clip_backend", "open_clip")
    cache_key = (id(model), backend, str(device), tuple(labels))

    if backend == "transformers":
        img_input = preprocess(images=image_pil, return_tensors="pt").to(device)
        with torch.no_grad():
            vision_out = model.vision_model(pixel_values=img_input.pixel_values)
            img_feat = model.visual_projection(vision_out.pooler_output)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
        cached = _CLIP_TEXT_FEATURE_CACHE.get(cache_key)
        if cached is None:
            texts = [f"a photo of a {label}" for label in labels]
            oc_tokens = open_clip.tokenize(texts).to(device)
            attention_mask = (oc_tokens != 0).long()
            with torch.no_grad():
                text_out = model.text_model(
                    input_ids=oc_tokens,
                    attention_mask=attention_mask,
                )
                txt_feat = model.text_projection(text_out[1])
                txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
                logit_scale = model.logit_scale.exp()
            cached = (txt_feat, logit_scale)
            _CLIP_TEXT_FEATURE_CACHE[cache_key] = cached
        txt_feat, logit_scale = cached
        probs = (logit_scale * img_feat @ txt_feat.T).softmax(dim=-1)[0].cpu().detach()
        topk_vals, topk_idxs = probs.topk(min(topk, len(labels)))
        return [(labels[idx], float(val)) for idx, val in zip(topk_idxs, topk_vals)]
    else:
        img = preprocess(image_pil).unsqueeze(0).to(device)
        with torch.no_grad():
            image_features = model.encode_image(img)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = _CLIP_TEXT_FEATURE_CACHE.get(cache_key)
        if text_features is None:
            texts = [f"a photo of a {label}" for label in labels]
            text_tokens = open_clip.tokenize(texts).to(device)
            with torch.no_grad():
                text_features = model.encode_text(text_tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            _CLIP_TEXT_FEATURE_CACHE[cache_key] = text_features
        probs = (100.0 * image_features @ text_features.T).softmax(dim=-1)[0].cpu()
        topk_vals, topk_idxs = probs.topk(min(topk, len(labels)))
        return [(labels[idx], float(val)) for idx, val in zip(topk_idxs, topk_vals)]
