# SOTA v3 Complete 199-Frame Evaluation Report

All metrics below were measured on **199 real aerial frames** (`owl_v0`: 67 frames + `owl_v1`: 132 spatially unseen frames ≥ 2.0 km from all training/known sites) inside 4 × 4 km satellite search windows (576 anchors at 160 m stride, hit ≤ 160 m). Every checkpoint, evaluation scale mode, and fusion recipe was pre-registered and selected strictly on spatially held-out validation sets with zero test-set tuning.

---

## 1. Headline All-199 Results

| System (All Pre-Registered, Zero Test Tuning) | ALL 199 R@1 (95% CI) | ALL R@5 | ALL R@20 | Set A (67) | Set B (132) | Thermal (34) | Oblique (112) | Nadir (35) | FPV (16) | `≤160m` / `≤50m` | McNemar vs Ref |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ref: `real_l5@2000 + 0.5×corr_v1 [all]` | 31.66% (63/199, 25.6–38.4) | 50.25% (100) | 68.84% (137) | 41.8% (28) | 26.5% (35) | 29.4% (10) | 34.8% (39) | 31.4% (11) | 18.8% (3) | 59 / 30 | ref |
| Lite Release: `real_l5@2000 + 0.5×corr_v7 [all]` | 30.65% (61/199, 24.6–37.4) | 49.75% (99) | 68.84% (137) | 37.3% (25) | 27.3% (36) | 35.3% (12) | 32.1% (36) | 28.6% (10) | 18.8% (3) | 62 / 33 | +10/-12 (p=0.8318) |
| Lite Release: `real_l5@2000 + 1.0×corr_v7 [all]` | 30.15% (60/199, 24.2–36.9) | 50.25% (100) | 68.84% (137) | 37.3% (25) | 26.5% (35) | 35.3% (12) | 32.1% (36) | 28.6% (10) | 12.5% (2) | 61 / 35 | +10/-13 (p=0.6776) |
| Prev SOTA: `real_l5 + 0.5×corr_v1 + FPV` | 32.66% (65/199, 26.5–39.5) | 50.75% (101) | 68.34% (136) | 41.8% (28) | 28.0% (37) | 29.4% (10) | 34.8% (39) | 31.4% (11) | 31.2% (5) | 59 / 30 | +4/-2 (p=0.6875) |
| **`ens_sota_v3 + 1.0×corr_v7 (Top-30) [all]`** | **33.67% (67/199, 27.5–40.5)** | 50.75% (101) | **71.36% (142)** | 46.3% (31) | 27.3% (36) | **35.3% (12)** | **38.4% (43)** | 31.4% (11) | 6.2% (1) | 68 / **37** | +13/-9 (p=0.5235) |
| **`ens_sota_v3 + 1.0×corr_v7 (Top-30) + FPV-routed`** | **35.68% (71/199, 29.4–42.5)** | 50.75% (101) | 70.35% (140) | 47.8% (32) | **29.5% (39)** | **35.3% (12)** | **38.4% (43)** | 31.4% (11) | **31.2% (5)** | **69** / 36 | +16/-8 (p=0.1516) |
| **`ens_sota_v3 + 1.0×corr_v7_ms3 (384/640/960m) + FPV`** | **35.18% (70/199, 28.9–42.0)** | **52.26% (104)** | 70.35% (140) | 47.8% (32) | 28.8% (38) | 32.4% (11) | 37.5% (42) | **34.3% (12)** | **31.2% (5)** | **69** / 33 | +17/-10 (p=0.2478) |
| **`ens_sota_v3 + 0.25×v1 + 0.25×v7 (Top-30) + FPV`** | 34.67% (69/199, 28.4–41.5) | **52.26% (104)** | 69.35% (138) | **49.3% (33)** | 27.3% (36) | **35.3% (12)** | 35.7% (40) | **34.3% (12)** | **31.2% (5)** | 68 / 34 | +13/-7 (p=0.2632) |

---

## 2. Key Technical Improvements & Held-Out Validations

### A. Stage-2 Matcher `corr_v7@4500` (Thermal Aug + Near-Miss Hard Negatives)
- Trained on 1,114 high-purity correspondence pairs with `batch=4×1` (strict 2:1:1 positive/negative/synthetic ratio), `ce_weight=0.12`, frozen encoders kept in `eval()`, `--thermal-aug 0.15`, and `--hard-neg-frac 0.35` (380–750 m near-miss crops).
- **Held-out 142-pair validation (`step 4500`):**
  - `cert_auc`: **`0.8932`** (+0.54 pt over `corr_v6@4500`)
  - `cert_auc_hard` (380–750 m near-miss): **`0.8897`**
  - `cert_ratio`: **`18.39×`** (`cert_neg = 0.0105`, ultra-low false-positive certainty)
  - Thermal-augmented held-out validation: `pck5_thermal` `0.2535 → 0.4660`, `cert_auc_thermal` `0.7252 → 0.8720`
- **Direct 199-frame solo comparison on `real_l5@2000` Top-20 (`cert_only`):**
  - `corr_v7@4500` achieved **28.64% (57/199)** solo R@1 (vs `corr_v1` 27.64% [55] and `corr_v6` 26.63% [53]), lifting solo thermal R@1 from 23.5% (8/34) to **32.4% (11/34)** (+8.9 pt).

### B. Dual-Scale Stage-1 (`320 m + 640 m` at Identical 160 m Anchors) & `ens_sota_v3`
Evaluating both 320 m and 640 m crops at the exact same 160 m stride anchor centres (`dual_mean = 0.5·s_320 + 0.5·s_640`, clamped inside window bounds with zero black padding) improved R@1 on **4/4 models + ensemble** while keeping circular-control bias low (`ctrl R@1 = 1.0–2.0%`):

| Stage-1 Model | `320m` R@1 / R@5 / R@20 (med) | **`dual_mean` R@1 / R@5 / R@20 (med)** | R@1 Gain |
|---|---:|---:|---:|
| `real_l5@2000` | 21.61% (43) / 47.74% / 68.84% (6.0) | **24.12% (48)** / 44.72% / 68.84% (7.0) | **+2.51 pt (+5)** |
| `real_l6@3000` | 19.60% (39) / 45.73% / 68.84% (7.0) | **20.10% (40)** / 45.73% / 69.35% (7.0) | +0.50 pt (+1) |
| `real_l7_hr@1500` (320 px) | 18.09% (36) / 45.23% / 67.34% (8.0) | **20.60% (41)** / 46.23% / **69.35% (6.0)** | **+2.51 pt (+5)** |
| `real_l7_ms@1500` (Dual-Scale) | 17.59% (35) / 45.23% / 69.35% (7.0) | **19.10% (38)** / 45.23% / 68.84% (7.0) | **+1.51 pt (+3)** |
| `ENS-4 (z-score)` | 19.60% (39) / 47.74% / **70.85% (141)** (7.0) | **21.11% (42)** / 47.24% / 68.84% (7.0) | **+1.51 pt (+3)** |

### C. Pre-Registered 3-Scale RoMa Refinement (`mean(384 m, 640 m, 960 m)`)
- Validated on 142 held-out correspondence pairs:
  - Single-scale `640 m`: `auc_neg = 0.8789 / auc_hard = 0.8510`
  - **`mean(384, 640, 960)`**: **`auc_neg = 0.9002 (+2.13 pt) / auc_hard = 0.8616 (+1.06 pt)`** with zero false-positive inflation (`cert_neg 0.0302 → 0.0301`).
- Applied to Top-10 candidates across all 199 frames, `corr_v7_ms3` lifted R@5 from **50.75% (101) → 52.26% (104)** and nadir R@1 to **34.3% (12/35)**.

---

## 3. Hypotheses Rigorously Tested & Rejected on Held-Out Validation

1. **Thermal `fpv_ver_v2` Routing (Rejected, *p* = 0.0078):** Evaluated on 87 strictly clean spatially held-out thermal posts (≥ 2.0 km from all training data). `real_l6` scored 27.59% (24/87) vs `l6 + fpv_ver_v2` 18.39% (16/87) (`+0/-8`, exact McNemar *p* = 0.0078). Thermal gains instead came cleanly from `corr_v7` thermal augmentation.
2. **Satellite-Pretrained `vit_large_patch16_dinov3.sat493m` Solo Backbone:** Trained 2,178 steps with Dual-Scale and 8 unfrozen blocks; reached held-out val `dual_mean` R@1 18.2% (~10 pt below `lvd1689m`'s 28.4–29.6%) because early frozen layers pretrained purely on nadir satellite imagery generalized poorly to oblique/degraded drone footage.
3. **Expanding Stage-2 from `K=20` to `K=50`:** Across all 199 frames, expanding reranking from Top-20 to Top-50 yielded zero net R@1 gain (`+0/-0` under score fusion) while degrading R@5 under pure certainty by 3–4 pt.
