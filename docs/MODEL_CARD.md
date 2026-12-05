---
license: mit
library_name: mlx
base_model:
- inclusionAI/Ming-Image-0.2-Design-Layer
- inclusionAI/Ming-Image-0.2-Design
pipeline_tag: image-text-to-image
tags:
- mlx
- apple-silicon
- layer-decomposition
- rgba
- image-editing
inference: false
---

# Ming-Image-0.2-Design-Layer-MLX

An independently packaged, reproducible checkpoint set for the native [Ming Layer MLX](https://github.com/kikutadev/ming-layer-mlx) runtime on Apple Silicon.

[Interactive gallery](https://kikutadev.github.io/ming-layer-mlx/) · [Performance comparisons](https://kikutadev.github.io/ming-layer-mlx/performance/)

This is **not a newly trained model**. The runtime streams the original BF16 diffusion transformer and uses a compatible Q8 MLLM. The checkpoint set uses a repacked BF16 DiT, Q8 language weights, and official vision/connector/MLP/VAE weights. Some files retain their upstream layout and are converted at load time.

## Quality comparison

| Official published result | Native MLX result |
| --- | --- |
| ![Official character](https://raw.githubusercontent.com/kikutadev/ming-layer-mlx/main/gallery/comparison/rigging/official/published.webp) | ![MLX character](https://raw.githubusercontent.com/kikutadev/ming-layer-mlx/main/gallery/comparison/rigging/mlx-comparison.webp) |
| ![Official poster](https://raw.githubusercontent.com/kikutadev/ming-layer-mlx/main/gallery/comparison/poster/official/published.webp) | ![MLX poster](https://raw.githubusercontent.com/kikutadev/ming-layer-mlx/main/gallery/comparison/poster/mlx-comparison.webp) |
| ![Official bounding-box example](https://raw.githubusercontent.com/kikutadev/ming-layer-mlx/main/gallery/comparison/interior-bbox/official/published.webp) | ![MLX bounding-box output](https://raw.githubusercontent.com/kikutadev/ming-layer-mlx/main/gallery/comparison/interior-bbox/mlx-comparison.webp) |

Matching input pixels and prompts; official images are published previews rather than raw RGBA. MLX results are actual generated RGBA layers arranged for display. See the [official comparison and source links](https://kikutadev.github.io/ming-layer-mlx/comparison/). Complex overlaps can still mix parts or produce inaccurate hidden regions. High-resolution, multi-layer generation can take tens of minutes on M1 Max.

![Identical BF16 full-generation output](https://raw.githubusercontent.com/kikutadev/ming-layer-mlx/main/docs/assets/exact-quality.webp)

![Optional fast profile with actual RGBA layers](https://raw.githubusercontent.com/kikutadev/ming-layer-mlx/main/docs/assets/speed-quality.webp)

The six-step example is a case-specific approximate profile, with reused conditions and measurements from separate runs. It is not a universal speed or quality claim.

## Installation

On an Apple Silicon Mac with macOS 26 or later (MLX 0.32.2), use Python 3.11+:

```sh
git clone https://github.com/kikutadev/ming-layer-mlx.git
cd ming-layer-mlx
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt huggingface_hub
hf download kikuta/Ming-Image-0.2-Design-Layer-MLX --revision e54f4fdd2577c4ad52affe1e2e87e5bb7d405d2d --include 'weights/*' --local-dir .
shasum -a 256 -c configs/weights.sha256
python -m ming_layer.pipeline \
  --image inputs/gallery/snow-village.png \
  --prompt-file examples/snow-village.txt \
  --layers 5 --resolution 512 --steps 12 --cfg 2 --seed 42 \
  --stream-dit --stream-refiners --ffn-chunk 2048 --vae-eval-resnets \
  --out outputs/snow-village
```

The package is approximately 37.6 GB on disk. Benchmarks use M1 Max with 32 GB unified memory; DiT memory usage is not total system RAM. Standard 12-step generation is the reference. Hidden content is synthesized and may be inaccurate; inspect all RGBA layers.

## Weight provenance and license

- Original model: [inclusionAI/Ming-Image-0.2-Design-Layer](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design-Layer), revision `8cee63bf56703672f8a3a3b0a92fb34b9424d1ec`: connector, MLP, tokenizer, VAE, and extracted vision subset.
- Q8 MLLM: [amarck/Ming-Image-0.2-Design-MLX](https://huggingface.co/amarck/Ming-Image-0.2-Design-MLX), revision `167212531758b9eabe443fdddc548c11d2281e22`.
- BF16 DiT: [StudioYebisu-ship-it/Ming-Image-0.2-Design-Layer-FineQuant-ComfyUI](https://huggingface.co/StudioYebisu-ship-it/Ming-Image-0.2-Design-Layer-FineQuant-ComfyUI), revision `134b4b8e41226895daec98e2e23d30157ef3d05f`.
- All three weight sources carry MIT licenses; see LICENSE and licenses/ for the original notices. SHA-256 checksums and original file paths are in configs/.

The custom runtime is maintained separately; this model repository is not a Transformers or mlx-lm plug-in.
