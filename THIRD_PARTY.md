# Third-party software and data

| Resource | How MaskCue uses it |
|:--|:--|
| [Meta SAM 3](https://github.com/facebookresearch/sam3) · [license](https://github.com/facebookresearch/sam3/blob/a13e358df479a80938c8bfed0e0754bea8fdb277/LICENSE) | Frozen, promptable image segmenter. Obtain access to the official checkpoint and follow its terms. |
| [OpenAI CLIP](https://github.com/openai/CLIP) · [model card](https://huggingface.co/openai/clip-vit-large-patch14-336) | Frozen image and text embeddings, loaded through Transformers. |
| [OpenCLIP](https://github.com/mlfoundations/open_clip/tree/v2.32.0) | Tokenization of the class vocabulary. Installed as a dependency. |
| [PySODMetrics](https://github.com/lartpang/PySODMetrics) | Salient-object segmentation metrics. Installed as a dependency. |

Model weights, third-party source trees, and benchmark images or annotations are not part of this repository. Obtain the datasets from their authors and follow their respective distribution terms. Third-party terms do not grant a license to MaskCue's own code.
