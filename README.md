# Ming Layer MLX

Native Apple Silicon inference for **Ming-Image-0.2-Design-Layer**. Turn a flattened image into editable RGBA layers — including plausible content behind overlapping objects — without PyTorch or CUDA at inference time.

[Model weights on Hugging Face](https://huggingface.co/kikuta/Ming-Image-0.2-Design-Layer-MLX) · [Interactive gallery](https://kikutadev.github.io/ming-layer-mlx/) · [Official output comparison](https://kikutadev.github.io/ming-layer-mlx/comparison/) · [Performance](https://kikutadev.github.io/ming-layer-mlx/performance/)

## Reproducing the original model's layer decomposition

**Character rigging — 11 native RGBA layers.** Front and back hair, eyes, eyebrows, mouth, face base, clothing, arms, legs and background are individually editable.

| Official published result | Native MLX result |
| --- | --- |
| ![Official 11-layer character example](gallery/comparison/rigging/official/published.webp) | ![Actual MLX 11-layer output](gallery/comparison/rigging/mlx-comparison.webp) |
| ![Official design poster](gallery/comparison/poster/official/published.webp) | ![Actual MLX design poster](gallery/comparison/poster/mlx-comparison.webp) |
| ![Official bounding-box example](gallery/comparison/interior-bbox/official/published.webp) | ![Actual MLX bounding-box output](gallery/comparison/interior-bbox/mlx-comparison.webp) |

The three examples use matching source pixels and layer instructions. The left images are unchanged upstream previews; the right images are montages of actual MLX RGBA outputs. They show comparable qualitative separation, not a claim of pixel-exact CUDA parity. Official previews, individual layers and source links are available in the [comparison gallery](https://kikutadev.github.io/ming-layer-mlx/comparison/).

<details><summary>More challenging high-resolution illustrations</summary>

![Star witch native layers](docs/assets/star-witch-layers.webp)

![Silver-haired adventurer native layers](docs/assets/fantasy-character-layers.webp)

These 832 × 1248 examples use BF16 DiT and 12 steps. Complex overlaps can leave hands on held objects, merge garments or blur synthesized background details. They are raw results, not finished animation rigs.

</details>

## Why MLX?

- **Low memory without quantizing the diffusion transformer.** Stream BF16 DiT weights one block at a time; share block weights across the two CFG branches.
- **Native inference pipeline.** MLX vision encoder, Q8 MoE language model, connector, DiT and RGBA VAE. No PyTorch or Transformers runtime.
- **Numerically verified optimizations.** Layer-wise loading, FFN token chunking, attention head chunking, and incremental VAE evaluation. Cache and fusion alternatives are opt-in.
- **Prompt-controlled decomposition.** Design layers, character parts and bounding-box-guided object layers, with configurable layer count and 512/1024 resolution buckets.
- **Editable results.** Native RGBA PNGs and a recomposite. The interactive gallery also offers OpenRaster examples.

![Ming Layer MLX: memory and speed optimizations](docs/assets/benchmark-overview.png)

![Resident vs streamed BF16 DiT peak memory](docs/assets/memory.svg)

**92.6% lower DiT peak memory** in the matched 512 / 2-layer first-update test (11.99 → 0.89 GiB; 21.94 → 21.96 s). All four chart comparisons produced bit-identical first-update latents. A separate 3-layer greenhouse run also matched the final latent and every RGBA layer exactly. These are M1 Max measurements, not a comparison to CUDA or the minimum system RAM. See the [performance page](https://kikutadev.github.io/ming-layer-mlx/performance/) for timing scope, full-image comparisons and limitations.

### Quality and speed in actual outputs

![Identical full-generation outputs from resident and streamed BF16 DiT](docs/assets/exact-quality.webp)

![12-step reference vs optional 6-step greenhouse candidate with isolated RGBA layers](docs/assets/speed-quality.webp)

The 6-step example uses shift 3 and is an optional approximate profile, not the quality-preserving default. Timing is from separate runs with reused conditions. The same settings can damage hidden regions in other images; see the [full-layer comparisons](https://kikutadev.github.io/ming-layer-mlx/performance/#full-section).

![Native staged inference pipeline](docs/assets/pipeline.svg)

## Quick start

On an Apple Silicon Mac with macOS 26 or later (MLX 0.32.2), use Python 3.11+ and install the dependencies. The fresh-install smoke test used Python 3.12:

```sh
git clone https://github.com/kikutadev/ming-layer-mlx.git
cd ming-layer-mlx
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt huggingface_hub
```

Download the complete, pinned checkpoint set from Hugging Face (approximately 37.6 GB on disk):

```sh
hf download kikuta/Ming-Image-0.2-Design-Layer-MLX --revision e54f4fdd2577c4ad52affe1e2e87e5bb7d405d2d --include 'weights/*' --local-dir .
shasum -a 256 -c configs/weights.sha256
```

Run the low-memory BF16 profile using the included snow village example:

```sh
python -m ming_layer.pipeline \
  --image inputs/gallery/snow-village.png \
  --prompt-file examples/snow-village.txt \
  --layers 5 --resolution 512 --steps 12 --cfg 2 --seed 42 \
  --stream-dit --stream-refiners --ffn-chunk 2048 --vae-eval-resnets \
  --out outputs/snow-village
```

Write your own layer instructions in a text file, in front-to-back order. Use `--help` for other options. Output includes individual RGBA layers, a recomposite, condition tensors and timing metadata. Benchmarks use an M1 Max with 32 GB unified memory; the reported DiT peak is not total process or system RAM.

## Limits and credits

High-resolution multi-layer inference can take tens of minutes on M1 Max. Occluded regions are generated, not recovered ground truth. Fine text, transparent materials, shadows and independent body parts can be imperfect; inspect each layer before use. The default 12-step schedule is retained; faster approximate profiles are not guaranteed to preserve every layer.

Based on [inclusionAI/Ming-Image](https://github.com/inclusionAI/Ming-Image) and [Ming-Image-0.2-Design-Layer](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design-Layer). Weight provenance: [amarck](https://huggingface.co/amarck/Ming-Image-0.2-Design-MLX) (Q8 MLLM), [StudioYebisu](https://huggingface.co/StudioYebisu-ship-it/Ming-Image-0.2-Design-Layer-FineQuant-ComfyUI) (BF16 DiT); official connector, MLP, tokenizer, vision subset and VAE. See [notices](docs/NOTICES.md) and the pinned [manifest](configs/checkpoint-manifest.json).

[Development roadmap](docs/ROADMAP.md). MIT license. This is an independent MLX port, not a new trained checkpoint or an official inclusionAI release.
