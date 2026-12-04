# Roadmap

Status: native inference optimization resumed; independent student and low-resolution directions remain discontinued.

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

## Token-level native inference experiment
Keep all original weights, output grid, layer count and 12-step CFG schedule. First implement selected-query joint blocks: refresh all K/V from current states, compute Q, output projection and FFN only for selected rows, retain the previous full block residual for stable rows. Reference, text and alignment rows always refresh. Rank stability separately in each generated frame using compressed input signatures; cap reuse per frame and reject large changes. Refresh initial/final steps and at least every other step. Bound cache allocation using a fixed byte budget and evenly spaced eligible blocks. This is approximate; compare full RGBA and hidden regions, not just composite. First run 512 greenhouse on original seed and conditions to measure real wall time and memory; compare with baseline. Full-resolution sparse K/V or Metal fusion is a later step, contingent on this evidence. Do not run another student or reduced-resolution model.

Selected-query native block implemented in `ming_layer/token_cache.py`; actual 37,600-token first positive witch joint block, same original BF16 weights, 3 warmed repetitions: 0/25/50/75/90% of generated query rows omitted gave medians 5.555/4.361/3.334/2.183/1.508s, with exactly equal active output rows in every comparison. All K/V and reference/caption queries remain; 90% generated omission corresponds to 77.66% of total rows. This kernel benchmark selects random rows and excludes stability selection and residual reconstruction; it says nothing about skipped-row quality or whole-generation acceleration. Peak 4.210→2.714 GiB on one resident block. Existing MLX kernels suffice for the selected-query prototype. Next actual native greenhouse 512/3-layer experiment: maximum .75 reuse per generated frame, signature change threshold .25, total cache budget 8 GiB, 12 steps/full CFG/seed42/BF16/streamed weights; forced first/last two effective updates, no consecutive reuse. Store full-refresh counterfactual residual errors. Same input, prompt, conditions and FFN chunk as archived reference. Compare complete RGBA and occluded regions before considering more aggressive caching or sparse K/V. No default change.
