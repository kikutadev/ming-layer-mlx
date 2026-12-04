# Notices

- Original Ming-Image code and model: Copyright (c) 2026 inclusionAI. MIT license; the original notice is retained in LICENSE and licenses/inclusionAI-Ming-Image-MIT.txt. Official source code revision 041945f5c36d20cbf0fc6debc0a810a747e19644; Layer model revision 8cee63bf56703672f8a3a3b0a92fb34b9424d1ec.
- Q8 MLLM: amarck/Ming-Image-0.2-Design-MLX, revision 167212531758b9eabe443fdddc548c11d2281e22. MIT notice retained in licenses/amarck-MIT.txt. This is the existing compatible Design MLLM conversion, not a quantization performed by this project.
- BF16 DiT: StudioYebisu-ship-it/Ming-Image-0.2-Design-Layer-FineQuant-ComfyUI, revision 134b4b8e41226895daec98e2e23d30157ef3d05f. MIT notice retained in licenses/StudioYebisu-MIT.txt. Original tensor names are converted at load time.
- MLX-LM reference implementation (Bailing MoE and switch linear): Copyright © 2023 Apple Inc.; MIT notice retained in licenses/mlx-lm-MIT.txt.
- Some upstream Ming source files carry their own Apache-2.0 notices; the Apache license text is included in licenses/Apache-2.0.txt. Existing third-party licenses are not superseded by this port's MIT license.
- Official gallery input assets retain their source URLs and, where applicable, source license files alongside the case. Other gallery inputs are generated illustrations.

The exact weight hashes and source revisions are recorded in configs/checkpoint-manifest.json and configs/weights.sha256. The vision subset is extracted from the pinned official MLLM checkpoint without numerical conversion (vision. and linear_proj. prefixes).
