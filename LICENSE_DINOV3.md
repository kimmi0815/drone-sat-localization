# Model Weights License Notice (DINOv3 & RoMa Derivatives)

While the source code, documentation, benchmark reports, and interactive explorer in this repository are released under the [MIT License](LICENSE), the fine-tuned model weights attached to GitHub Releases inherit the licenses of their respective upstream foundation models:

## 1. Stage-1 Retrieval Checkpoint (`real_l5_step2000.pt`)

`real_l5_step2000.pt` is a fine-tuned derivative of **Meta's DINOv3** (`vit_large_patch16_dinov3.lvd1689m`).

- Distribution and use of `real_l5_step2000.pt` and any further derivatives are governed by the **Meta DINOv3 License**.
- Full official license text: <https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md>
- Key obligations under the DINOv3 License include:
  1. Redistributing the model or derivative weights requires retaining the DINOv3 License terms and attribution.
  2. Compliance with all prohibited end-use restrictions in the DINOv3 License (including restrictions against military, warfare, espionage, and unlawful uses).

## 2. Stage-2 Matcher Checkpoint (`corr_v7_step4500.pt`)

`corr_v7_step4500.pt` is a fine-tuned derivative of **RoMa** (`Parskatt/RoMa`, MIT License), which uses a **DINOv2** backbone (Apache License 2.0).

- RoMa repository & license: <https://github.com/Parskatt/RoMa/blob/main/LICENSE>
- DINOv2 license: <https://github.com/facebookresearch/dinov2/blob/main/LICENSE>

## 3. Intended Use

All checkpoints and scripts in this repository are provided strictly for offline computer vision research, archival media verification, and reproducible academic evaluation.
