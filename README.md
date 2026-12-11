# MaskCue

**Adaptive Inference with Mask Evidence for Zero-Shot Camouflaged Object Detection**

Yuji Liu, Guopu Zhu, Zixuan Yu, Yiu-ming Cheung, Yicong Zhou, Hongli Zhang, and Sam Kwong

## ABSTRACT

Zero-shot camouflaged object detection draws on pretrained knowledge to segment objects that closely resemble their surroundings. However, several existing methods rely heavily on a single initial concept, which limits localization. Weak foreground responses may also be discarded during binarization, leaving the prediction empty, while spatially separated regions may be removed during post-processing. To address these issues, we propose MaskCue, a training-free framework that employs mask evidence to guide prompt selection and adapt subsequent inference to the prediction state. Specifically, we introduce Mask-Feedback Prompting, which tests alternative concepts using mask responses and re-examines local regions to recover missed foreground. For predictions that remain empty, we design Progressive Mask Recovery, which integrates soft responses across prompts and aligned image views to recover previously undetected foreground. Moreover, to reduce the loss of detected regions, we develop Structure-Preserving Mask Construction, which merges complementary masks under the same prompt and retains multiple regions after recovery. MaskCue requires no camouflage-specific training images or annotations and keeps all pretrained models frozen. Extensive experiments show that MaskCue achieves state-of-the-art performance in zero-shot camouflaged object detection across all four benchmarks.

[![MaskCue framework](docs/figure2.png)](docs/figure2.png)

## Installation

Use Linux with an NVIDIA GPU for model inference. Run the commands below from the repository root. A CPU-only setup is sufficient for the unit tests and for scoring saved predictions.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install a matching CUDA build of **PyTorch 2.11.0 and torchvision 0.26.0** using the [PyTorch installation instructions](https://pytorch.org/get-started/locally/), then install the remaining packages and check out the image model:

```bash
python -m pip install -r requirements.txt
git clone https://github.com/facebookresearch/sam3.git vendor/sam3
git -C vendor/sam3 checkout --detach a13e358df479a80938c8bfed0e0754bea8fdb277
```

MaskCue reads SAM 3 directly from this checkout. Do not substitute a different PyPI package named `sam3`. If the checkout is elsewhere, set `MASKCUE_SAM3_DIR` to its root. The loader verifies the image builder, processor, pixel decoder and tokenizer asset before loading the model.

## Weights

Request access to [SAM 3](https://huggingface.co/facebook/sam3) and sign in with `hf auth login` if needed. Download its image checkpoint and the [336-pixel CLIP snapshot](https://huggingface.co/openai/clip-vit-large-patch14-336). Do not use the 224-pixel CLIP model.

```bash
hf download facebook/sam3 sam3.pt --local-dir checkpoints/sam3
hf download openai/clip-vit-large-patch14-336 \
  config.json preprocessor_config.json pytorch_model.bin \
  --revision ce19dc912ca5cd21c8a653c79e251e808ccabcd1 \
  --local-dir checkpoints/clip-336
```

After setup, inference uses local files. The SAM 3 checkpoint SHA-256 is `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e`.

## Reproduce Table I

Arrange CHAMELEON, CAMO-Test, COD10K-Test, and NC4K as shown in [the evaluation guide](docs/evaluation.md). From the repository root, run the following command with a fresh output directory:

```bash
python evaluate.py --dataset-root datasets \
  --checkpoint checkpoints/sam3/sam3.pt --clip-model checkpoints/clip-336 \
  --output outputs/four-benchmarks
```

The script first saves MaskCue's binary predictions, then scores them against the ground truth. Compare `outputs/four-benchmarks/summary.json` with the **MaskCue row** of Table I:

| Dataset | Sₘ ↑ | Weighted F ↑ | Mean F ↑ | Mean E ↑ | MAE ↓ |
|:--|--:|--:|--:|--:|--:|
| CHAMELEON | .902 | .883 | .894 | .944 | .023 |
| CAMO-Test | .854 | .841 | .852 | .909 | .052 |
| COD10K-Test | .888 | .853 | .862 | .940 | .023 |
| NC4K | .895 | .888 | .894 | .940 | .030 |

[Full-precision reference results](results/table1.csv) · [Evaluation and reproducibility](docs/evaluation.md)

## Citation and acknowledgments

Author and title metadata are available in [CITATION.cff](CITATION.cff). MaskCue uses [SAM 3](https://github.com/facebookresearch/sam3), [CLIP](https://github.com/openai/CLIP), the [OpenCLIP tokenizer](https://github.com/mlfoundations/open_clip), and [PySODMetrics](https://github.com/lartpang/PySODMetrics). Their code, weights, and the benchmark images are not redistributed here. See [third-party notices](THIRD_PARTY.md).
