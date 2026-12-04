# Roadmap

Goal: a native Apple Silicon implementation of Ming-Image-0.2-Design-Layer, preserving the model's design decomposition, character parts and bounding-box conditioning. Improve generic inference, not individual demo images.

## Next: memory and throughput profiles
- Keep the validated BF16 streaming path as the low-memory reference. Compare resident BF16, projection fusion, packed QKV, last-block trimming, evaluation interval, CFG batching, and hybrid block residency independently. No residual cache, reduced steps or quantization in the initial exactness comparison.
- Use the same input, seed, conditions, 12-step scheduler, CFG, and weight revisions. Compare first-step hashes and numerical differences, then complete latent and every RGBA layer. Record wall time (including load and condition generation separately), MLX peak, macOS lifetime physical footprint, warm/cold cache and concurrent workloads. Do not sum stage peaks.
- Test at least 512/1024, simple 2–3 layers, complex 5–6 layers, and 11-layer rigging. Select a speed profile only if repeat measurements show an advantage within the actual memory budget. Test on 8/16 GB hardware before claiming support.
- Then evaluate Q8/Q6/Q4 DiT, solver and schedule changes, CFG reuse and residual caches as approximate options. Judge independently across new images, including occluded regions and alpha boundaries. Fixed-position visible-mask editing has different acceptance criteria from complete layer separation.
- Investigate true token sparsity only after measuring mask acquisition overhead and effects on attention and VAE; no claim of acceleration from postprocessing alone.

## Coverage and acceptance
- Design: poster, UI, typography, comic lettering/effects, illustrations, product photography and transparency.
- Character decomposition: face parts, clothing, accessories, limbs, overlapping hair, symmetric/asymmetric poses and many layers.
- Bounding boxes: overlapping objects, ambiguous objects, precise and imperfect coordinates.
- For each case retain native RGBA, source, prompt, weight provenance and timing; review individual layers, removal and overlap. No image-specific repairs. Use ego for new input illustrations and Muse only when video is needed.
- Gallery documents successful and limited uses, with performance on a separate page. Video and editable-file workflows must not be confused with the model's direct output.
- Upstream CUDA/PyTorch equivalence, reproducible cold-cache timing and additional hardware validation remain open.

The previous investigation is available in Git at revision 13fd115. Published case data and comparisons remain in gallery/. Research-only code and intermediate data are not shipped in the current tree.

## Showcase refresh
- Generate a new original full-body fantasy character via ego; use native 1024 BF16 / 12 Euler / CFG2, without approximate cache or DiT quantization. Inspect every native RGBA and recompose before publishing.
- Use a character input / individual layers / recomposite visual in README and the interactive gallery. Do not retouch model outputs or claim rigging completeness.
- Publish image-led performance comparisons: exact BF16 streaming vs resident and the optional faster six-step greenhouse example, with actual wall-time scope and quality caveats.

Showcase input: `inputs/gallery/fantasy-character.png` (ego-generated 1024×1536 original), prompt `examples/fantasy-character.txt`, SHA-256 `5582f09c72baf295d40aabdea4e1902eb390bda633ad41698e57303914de07a4`. Native run: `outputs/showcase-fantasy-character-8-native1024-s42`, 8 layers, 1024 bucket, BF16, 12 Euler, CFG2, seed42, stream all, FFN 2048, attention 10 heads, VAE ResNet evaluation, per-step checkpoint. Run started; awaiting completed native layers and visual QA before replacing the README hero. Existing speed-quality and exact-quality graphics use the published greenhouse outputs.

Interim character showcase: previously generated ego A-pose (user reference), original SHA-256 936c9a13de205d0a5b981837b75009bfa7afc530de38e3fb121eac677730fa8c, native 9-layer BF16 416×640. Source and unmodified RGBA in gallery/cases/character-parts. New fantasy-character 1024 run is a separate pending result.

- New fantasy showcase collection: forest elf, moon spirit, star witch, flower fairy, snow sorceress. Five independently generated ego originals with natural scenery and distinct silhouettes; review each original before selecting native BF16 1024 layer specifications. Original artwork previews must be distinguished from completed Ming decomposition.

Five new fantasy originals completed and visually reviewed: inputs/gallery/fantasy/ (1024×1536 each; manifest includes SHA-256), overview docs/assets/fantasy-collection.webp. These are source illustrations, not Ming outputs. Prior native 1024 run still in progress; use one GPU job at a time. Next choose the forest elf and star witch for clothing/accessory separation, moon spirit and fairy for translucent detail, snow sorceress for coat/staff/background.

### Five fantasy native runs
Use `examples/fantasy/jobs.json` and the corresponding prompts in order: star witch (7), forest elf (6), moon spirit (5), flower fairy (6), snow sorceress (6). Each uses the original image, 1024 resolution bucket, BF16 DiT, official 12 Euler steps, CFG2, seed42, streamed blocks/refiners, FFN chunk 2048, attention head chunk 10 and incremental VAE evaluation. No approximate cache or reduced steps. One GPU job at a time, checkpoint every step. The prior silver-haired eight-layer run remains independent; don't interrupt it. Review all raw RGBA, composite, and ablations before publishing; never replace model output with image-specific correction. Record actual stage timings and quality limits.

- Completed and visually reviewed the native silver-haired 8-layer and star-witch 7-layer runs (832×1248, BF16, 12 steps). Full timings 4578.002 / 3816.207 s; DiT peaks 2.859 / 2.791 GiB; source recomposite RGB MAE 4.892 / 8.663 on 0–255 scale. Native layers packaged without retouching. Adventurer boots include legs and rear hair contains residual clothing colors; witch staff includes part of hand, cloak and skirt share a layer and hidden library is blurred. Both examples published with limitations, witch first in README. Forest elf in progress; other three queued. No claim of controlled speed comparison between different artworks.

## Throughput priority: high-resolution multi-layer generation

The completed 832×1248 witch (7 layers) spends 3799.818 of 3816.207 seconds in denoising (99.57%); adventurer (8 layers) spends 4559.423 of 4578.002 seconds. The original exact streamed/resident 1024 three-layer benchmark was 155.787 vs 149.575 s per update, so weight residency alone is not the root fix. Earlier packed Q4/Q6/Q8 block tests were slower than BF16; do not assume lower weight precision accelerates compute.

At 832×1248 the 16-pixel image token grid is 52×78 = 4056 tokens/frame. Output layers + generated unexported frame 0 + reference give 36504/40560 image tokens at 7/8 layers, before text and padding. Thirty joint blocks, 3840 hidden width, 10240 FFN width, full CFG two branches and 11 nonzero updates imply about 22.0/26.2 PFLOP of joint-block dense arithmetic (2 FLOP per multiply-add; excludes text, padding, refiners, norms, loads, etc.). Attention QK and AV account for about 61%/64% of this arithmetic, not a measured wall-time fraction.

Goal: substantially reduce high-resolution wall time, not further minimize already-small MLX peak. Use 15-minute 7-layer 1024-class output as an aspirational quality-constrained target (not achieved or guaranteed). Preserve the exact BF16 12-step baseline and never publish an approximate speedup without layer-wise evaluation.

1. Profile actual activations at 9k/21k/36k/40k tokens, separating QKV/attention/output projection/FFN/norm/weight-load synchronization. Compare warmed unchunked vs 10-head SDPA, fused projections, mod-norm, CFG batch and resident/hybrid variants within the available physical RAM, recording bitwise/error parity, 3 repeated timings, peak, and load scope. Do this after the current sequential showcase GPU work rather than benchmarking under contention.
2. Test adaptive block-sparse attention, inspired by Sparse VideoGen/SVG2 and SpargeAttention, specifically using the layer-frame and spatial structure of Ming. Probe real Q/K attention mass across layers, heads, and timesteps; retain global heads, text, reference and needed cross-layer blocks. Measure selection overhead and actual GPU kernel time. A dense boolean mask alone does not reduce dense arithmetic; implement a tiled sparse Metal path only after the measured patterns justify it. Compare with dense SDPA at matched input.
3. Test conservative per-step CFG residual reuse and block-specific adaptive caching instead of globally reusing whole tails, with early/final full refresh. Prior whole-tail cache and 6-step snow output failed semantic layer quality; use existing failures as regression cases. Evaluate the 6/8-step shift choices separately from sparse/cached attention. Test the existing FP16 attention/projection variants as approximate alternatives, not assumed exact.
4. Only if inference-time changes cannot reach the target, evaluate consistency/trajectory distillation or a smaller trained student as separate model work. Do not describe distillation as a runtime-only change.
5. Gate on several unseen inputs, including witch/adventurer accessories, poster text, overlapping forest and translucent material. Compare native RGBA, visible/occluded alpha, removal ablations, identity/detail and recomposition; compare same-resolution wall time under matched conditions. No manual asset repair. Keep approximate profiles opt-in until quality is demonstrated. Publish measured speed and failures separately from targets.

References: https://proceedings.mlr.press/v267/xi25c.html ; https://papers.neurips.cc/paper_files/paper/2025/hash/8bd5148caced2d73cea7b6961a874a49-Abstract-Conference.html ; https://proceedings.mlr.press/v267/zhang25ch.html ; https://huggingface.co/docs/diffusers/en/optimization/cache .

First sparse feasibility gate: use actual witch checkpoint weights and first-joint-block inputs reconstructed from the pinned source, conditions, seed and schedule. Sample queries across every image frame and all heads; compare block-centroid ranking against exact dense probability mass and attention output. Preserve text and reference blocks. Test a gathered native SDPA prototype (real key omission, not a dense mask) before investing in custom Metal. Measure sparse density and numerical error separately from end-to-end quality. The ongoing forest reference must not be interrupted; pause the pending showcase dispatcher after that reference so the profiling run can use the GPU alone.
