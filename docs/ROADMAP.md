# Roadmap

Status: paused at user request. No jobs are scheduled or running.

Goal: native Apple Silicon inference for Ming-Image-0.2-Design-Layer, preserving design decomposition, character parts and bounding-box conditioning. The desired end-to-end latency is about 30 seconds on M1 Max / 32 GB; it is not achieved at validated quality. Use the available memory for speed where measurements justify it. Do not substitute a newly trained student or low-resolution scaffold/refinement workflow for Ming inference.

## Current release

- Official 512/1024 buckets, BF16 DiT and Q8 MLLM. The validated streamed profile and resident alternatives remain available. The public checkpoint bundle, provenance, README and gallery are unchanged.
- Twelve published cases include the native high-resolution witch, silver-haired adventurer and forest elf. Three other original fantasy illustrations and prompts are retained; their queued jobs were cancelled.
- Exact memory-reduction results and full-generation comparisons are on the gallery performance page. Additional native measurements remain in docs/benchmarks.

## Native optimization findings

- Witch 832×1248 / 7 layers: 3816.207 s (3799.818 s denoising). Six-step shift-3 candidate 1953.215 s, but semantic mixing and body soft alpha IoU 40.94%; not a quality-preserving replacement.
- Matched first-joint-block measurements (37,600 tokens): chunked BF16 5.594 s; fused wide BF16 5.391 s (exact), scaled FP16 attention 4.622 s (relative RMSE .000178). These are not end-to-end speeds.
- Gathered sparse attention was slower than dense. Unconditional spatial KV pooling had substantial errors. No production sparse kernel implemented.
- Grouped residual cache reduced greenhouse 512/3-layer time from 366.052 to 251.010 s (separate runs); person alpha IoU .9959, occluded alpha IoU .9909. One case only. CFG forecasting rejected every prediction under the tested guard. Both remain opt-in.
- Rejected separate direct-latent and RGBA students: fresh-input latency 8–15 s but unusable layer separation; increasing capacity and small external training corpus did not resolve it. User discontinued this direction and the 256-class scaffold/refinement direction. Experimental code, weights, dataset and outputs removed. The final low-resolution native run took 47.014 s with reused conditions; quality was not evaluated. Historical source and measurements are in Git at 3a4feb2; previous investigation at 13fd115.

## Conditions for any future native optimization

Only resume on user instruction. Keep the original weights and default native inference; compare the same source, prompt, seed, conditions, resolution, layers and schedule. Measure cold/warm end-to-end latency and memory pressure, plus per-layer RGBA, visible/occluded regions, removal ablations and source fidelity across multiple images. No image-specific repair, no unsupported speed or quality claims. 8/16 GB hardware validation and direct upstream CUDA equivalence remain open.
