# Ming native runtime (development)

Native Rust/MLX DiT and RGBA VAE implementation for the existing Ming-Image-0.2-Design-Layer BF16 checkpoint. This is an experimental migration, not the default image-generation pipeline. The VAE, vision encoder, Q8 MoE, tokenizer and connector run natively. Native image resizing and seeded noise generation are implemented, with a unified experimental command. FP32 noise is not yet bit-exact to the Python reference.

## Build and test

From the repository root on Apple Silicon:

```sh
cargo build --release --locked --manifest-path rust/Cargo.toml
cargo test --release --locked --manifest-path rust/Cargo.toml
```

The Rust bindings are pinned to mlx-rs 0.34.0 (MLX core 0.32.2). No model conversion or additional model download is needed.

## Reproduce the native block comparison

Using the existing completed native-resolution witch run:

```sh
mkdir -p outputs/rust-migration
python tools/export_rust_block_fixture.py \
  gallery/cases/star-witch/original.png \
  outputs/showcase-star-witch-7-native1024-s42 \
  --out outputs/rust-migration/witch-block

rust/target/release/ming-layer-native \
  weights/dit/ming_image_0.2_design_layer_bf16.safetensors \
  outputs/rust-migration/witch-block/input.safetensors \
  outputs/rust-migration/witch-block/rust-fused.safetensors \
  1 10 2048 2
```

The final four arguments are joint-block count, head chunk, FFN chunk, and repeat count. An optional final `unfused` argument disables the fused rotary kernels.

## Reproduce the complete DiT first-update comparison

```sh
python tools/export_rust_dit_fixture.py \
  gallery/cases/poster/original.png \
  outputs/gallery-poster-6-bf16-512-s42 \
  --out outputs/rust-migration/poster-dit --oracle

rust/target/release/ming-dit \
  weights/dit/ming_image_0.2_design_layer_bf16.safetensors \
  outputs/rust-migration/poster-dit/input.safetensors \
  outputs/rust-migration/poster-dit/rust.safetensors \
  12 1 2 0 0
```

Arguments are schedule steps, executed nonzero updates, CFG, head chunk, and FFN chunk. A chunk of zero uses the full dimension. For the standard 12-step schedule, 11 nonzero updates constitute the full denoising pass. Output is a full latent tensor, not a decoded image. The executable never launches Python.

See [the initial benchmark report](../docs/benchmarks/rust-native-initial.json) for measured errors and timings. The subsequent [DiT parity report](../docs/benchmarks/rust-dit-parity.json) establishes bit-identical first-update latents on the official six-layer poster with the native canonical rotary tables. Full generation and speed superiority remain unverified; no production defaults have changed.

The canonical rotary coefficients are embedded in the binary (2,818,048 bytes; fixed model position ranges). They are deterministic reference constants, not model weights. The regeneration tool is `tools/generate_rust_rope_tables.py`; the checked-in SHA-256 in the parity report is authoritative because NumPy trigonometric rounding can vary across platforms. The normal native executable does not require NumPy or Python.

For diagnostic stage comparisons, append a new trace directory to the `ming-dit` command, then run `python tools/compare_rust_dit_stages.py INPUT TRACE_DIRECTORY NATIVE_LATENT --out REPORT`. Trace mode is not a performance benchmark.

## Native RGBA VAE

Decode a previously saved complete set of layer latents (or a full native DiT tensor, dropping frame zero):

```sh
rust/target/release/ming-vae decode weights/vae.safetensors \
  outputs/showcase-star-witch-7-native1024-s42/latents.safetensors \
  outputs/rust-vae-witch
```

Encode a PNG already resized to the model's bucket using reference bilinear resampling:

```sh
rust/target/release/ming-vae encode-png weights/vae.safetensors \
  BUCKET.png reference.safetensors
```

The tensor-input `encode` mode accepts BF16 NHWC RGBA in [-1,1], with key `rgba`. The encoder writes a BCHW tensor under `reference`. The decoder exports original-size RGBA layers and their composite without Python. See [native VAE parity](../docs/benchmarks/rust-vae-parity.json) for the pixel-exact seven-layer result. Input resizing and full-pipeline integration are not yet native.

## Native vision and conditioning

```sh
rust/target/release/ming-vision weights/vision.safetensors RESIZED_RGB.png vision.safetensors
rust/target/release/ming-connector weights/official HIDDEN.safetensors conditions.safetensors N_TEXT
```

Vision input must already have the reference processor resize geometry (both dimensions divisible by 28). Connector input contains BF16 hidden states keyed by 5, 12, and 20, with the prompt length supplied separately; the 256 query rows follow the prompt start token. These are component commands, not yet a complete image-to-layers runtime. See [measured parity](../docs/benchmarks/rust-vision-connector-parity.json).

## Native Q8 MLLM

```sh
rust/target/release/ming-llm weights vision.safetensors metadata.json hidden.safetensors
rust/target/release/ming-connector weights/official hidden.safetensors conditions.safetensors N_TEXT
```

The metadata JSON contains the vision grid [1, H/14, W/14] and the original prompt. The vision file contains `image_embeds`. The tokenizer is loaded directly from `weights/official/tokenizer.json`; no precomputed token IDs are needed. An optional input `ids` tensor and metadata `n_text` are checked against the native tokenizer if present. The optional final argument `trace` exports diagnostic per-layer tensors and first-MoE intermediates, not suitable for latency measurements.

Reproduce the complete native conditioning parity check on the actual cafe input:
```sh
python tools/check_rust_conditioning.py gallery/cases/cafe-hair/original.png \
  outputs/cafe-3-bf16-512-s42 --out outputs/conditioning-parity.json
```

See [measured conditioning parity](../docs/benchmarks/rust-conditioning-parity.json). The input resize remains reference-prepared. The native LLM rotary table can be regenerated with `tools/generate_rust_rope_tables.py --llm` and NumPy 2.2.6.

## Native image-to-layers command

```sh
rust/target/release/ming-generate weights INPUT.png PROMPT.txt OUT 2 512 12 42
```

Arguments after OUT are layer count, resolution bucket (512 or 1024), schedule steps, and seed. The optional final `prepare` flag exports diagnostic inputs and resized PNGs instead of denoising. Normal mode uses resident BF16 weights with batched CFG and exports RGBA layers, composite, latents, and stage timings/MLX peaks. No Python runtime is required.

For a long diagnostic run, the existing `ming-dit` command supports resuming a range: append `- START_UPDATE RESUME_LATENT` after the FFN chunk argument. The updates argument is the exclusive end index in the same schedule; use the identical prepared inputs, checkpoint and CFG. The saved latent is the complete tensor, including frame zero. Decode the final tensor with `ming-vae decode`. This is a diagnostic range interface, not a validated general checkpoint format.

[Full snow-village comparison](../docs/benchmarks/rust-full-snow-comparison.json) · [Visual comparison](../docs/benchmarks/rust-full-snow-comparison.webp). All native stages were exercised through the standard schedule, using separate native commands because the uninterrupted unified run was interrupted. Both Python and Rust missed the requested distant forest. The resident Rust configuration has a much higher memory peak than the historical streamed Python configuration; native streaming and a fresh matched comparison are documented below.

Append `--stream` to `ming-generate` or `ming-dit` to load and release each BF16 block without retaining all DiT weights. The default remains resident. Optional `--split-cfg` evaluates positive and negative branches separately; in the unified CLI it also selects 10-head and 2048-token FFN chunks. This more aggressive memory mode has only first-update validation and is not bit-identical to batched CFG. See [streaming parity](../docs/benchmarks/rust-streaming-parity.json).

## Matched Python/Rust comparison

Both unified pipelines completed an independent three-layer cafe-hair generation with the same source, seed, BF16/Q8 weights, streamed DiT/refiners and batched CFG. [All paired images](../docs/benchmarks/rust-python-matched-cafe.webp) · [Measured speed, memory, quality and storage](../docs/benchmarks/rust-python-matched-cafe.json). Wall time 388.57 s vs 269.15 s, with substantial early Python timing variation; the median update was 24.53 vs 23.62 s. Rust process peak was higher (2.90 vs 2.49 GiB), while DiT peaks were nearly identical. Visual quality is comparable in this case, not bit-identical or a general quality guarantee.
