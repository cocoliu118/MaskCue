_RUNTIME_TRACE = {}


def reset_runtime_trace():
    global _RUNTIME_TRACE
    _RUNTIME_TRACE = {
        "sam3_calls": 0,
        "multi_mask_calls": 0,
        "multi_mask_candidates": 0,
        "multi_mask_selected": 0,
        "component_filter_calls": 0,
        "components_before": 0,
        "components_after": 0,
        "box_refine_calls": 0,
        "box_refine_accepted": 0,
        "entropy_fusion_calls": 0,
        "tta_calls": 0,
        "tta_views": 0,
        "hfc_calls": 0,
        "percentile_fallback_calls": 0,
        "tier2_prompt_count": 0,
    }


def get_runtime_trace():
    return dict(_RUNTIME_TRACE)


def _trace_add(key, value=1):
    _RUNTIME_TRACE[key] = _RUNTIME_TRACE.get(key, 0) + value
