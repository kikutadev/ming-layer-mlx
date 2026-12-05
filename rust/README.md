# Ming native runtime (development)

Native Rust/MLX DiT implementation for the existing Ming-Image-0.2-Design-Layer BF16 checkpoint. This is an experimental migration, not the default image-generation pipeline. Conditioning, seeded initial noise, and the RGBA VAE are still provided by the Python reference for parity checks.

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

See [the initial benchmark report](../docs/benchmarks/rust-native-initial.json) for measured errors and timings. The full graph is not yet bit-identical, nor faster than the Python reference; no production defaults have changed.
