# Evaluation

The same vocabulary and inference settings are used across the four test sets. Ground-truth masks are used for scoring, not for choosing a prompt.

| Dataset key | Images (relative to `--dataset-root`) | Ground truth | Images evaluated |
|:--|:--|:--|--:|
| `chameleon` | `CHAMELEON/Imgs` | `CHAMELEON/GT` | 76 |
| `camo` | `CAMO/Images/Test` | `CAMO/GT/Test` | 250 |
| `cod10k` | `COD10K-v3/Test/Image` | `COD10K-v3/Test/GT_Object` | 2,026 |
| `nc4k` | `NC4K/Imgs` | `NC4K/GT` | 4,121 |

Use the original filenames and match each image to its annotation by stem. COD10K scoring uses the camouflaged subset (`-CAM-` in the filename), not every image in the Test folder. The evaluation script checks that each selected test split has the image count listed above.

## Score a single benchmark

```bash
python evaluate.py --dataset-root datasets --datasets camo --stage predict \
  --checkpoint checkpoints/sam3/sam3.pt --clip-model checkpoints/clip-336 \
  --output outputs/camo

python evaluate.py --dataset-root datasets --datasets camo --stage score \
  --output outputs/camo
```

Scoring uses the same image paths and run directory as prediction; it does not load either model. Each dataset directory contains `masks/`, `predictions.jsonl`, `per_image_metrics.csv`, and `metrics.json`. The run-level `summary.json` contains S-measure, weighted F-measure, mean F-measure, mean E-measure, MAE, and mean IoU. Mean F and mean E are the averages of the respective threshold curves, not adaptive or maximum scores. Run manifests contain local input paths; share reference results rather than raw manifests if those paths are private.

## Implementation details

- **Prompts.** CLIP ViT-L/14@336px uses the template `a photo of a {label}` and the OpenCLIP 2.32.0 tokenizer. The vocabulary in [prompts.py](../maskcue/prompts.py) is fixed and includes COD10K category names; the runner does not read a per-image test label.
- **Mask-Feedback Prompting.** Local re-examination is triggered when the initial mask covers more than 0% but no more than 15% of the image. It repeats the prompt search on a crop formed by enlarging the foreground bounding box by a factor of 1.8, then maps the crop prediction back to the image and merges it with the initial mask. If the resulting mask is non-empty, MaskCue returns it directly.
- **Recovery.** Only empty Stage-I masks enter PMR. It collects soft responses from up to six prompts, combines them across prompts and two aligned views, and applies the spatial weighting and threshold rules in [recovery.py](../maskcue/recovery.py).
- **SAM 3.** For still images, the paper uses bilinear rather than nearest-neighbor upsampling in the mask head's pixel decoder. [The loader](../maskcue/models.py) sets this option on the frozen model after loading the checkpoint. No weight update is involved. The processor, checkpoint and tokenizer are loaded locally.

## Reference results

[table1.csv](../results/table1.csv) contains the full-precision values for Table I of the manuscript.
