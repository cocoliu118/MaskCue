"""Scoring only: this module never selects prompts or changes model parameters."""

import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .data import ground_truth_path


def score_dataset(dataset_root, name, images, output):
    from py_sod_metrics import Emeasure, Fmeasure, MAE, Smeasure, WeightedFmeasure

    output = Path(output)
    masks = output / name / "masks"
    mae, sm, em = MAE(), Smeasure(), Emeasure()
    fm, wfm = Fmeasure(beta=0.3), WeightedFmeasure(beta=0.3)
    rows = []
    for image in images:
        pred = np.array(Image.open(masks / (image.stem + ".png")).convert("L"))
        gt = np.array(
            Image.open(ground_truth_path(dataset_root, name, image)).convert("L")
        )
        if pred.shape != gt.shape:
            raise ValueError(f"Prediction/GT dimensions differ: {image.name}")
        for metric in (mae, sm, em, fm, wfm):
            metric.step(pred, gt, normalize=True)
        p, g = pred > 127, gt > 127
        union = np.logical_or(p, g).sum()
        iou = float(np.logical_and(p, g).sum() / max(union, 1e-9))
        rows.append(
            {
                "image": image.name,
                "iou": iou,
                "binary_mae": float(np.abs(p.astype(float) - g.astype(float)).mean()),
                "blank": int(not p.any()),
            }
        )
    summary = {
        "n": len(rows),
        "blank": sum(r["blank"] for r in rows),
        "S_m": float(sm.get_results()["sm"]),
        "wF": float(wfm.get_results()["wfm"]),
        "F_m": float(np.mean(fm.get_results()["fm"]["curve"])),
        "E_m": float(np.mean(em.get_results()["em"]["curve"])),
        "MAE": float(mae.get_results()["mae"]),
        "IoU": float(np.mean([r["iou"] for r in rows])),
    }
    with (output / name / "per_image_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / name / "metrics.json").write_text(json.dumps(summary, indent=2))
    return summary
