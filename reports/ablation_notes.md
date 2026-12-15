# Ablation Studies & Negative Results

A concise summary of the diagnostic probes that shaped the final two-stage architecture — including approaches that looked promising in theory but failed on real degraded footage.

---

## 1. Footprint Scale Probe (Why Single-Scale Retrieval Struggles on Wide Views)

On 110 held-out correspondence pairs with measured ground footprint side lengths (median **285 m**, IQR **145–521 m**, 95th percentile **2,729 m**), evaluating single-scale `320 m` retrieval (`real_l4@2500`) revealed a steep accuracy cliff by footprint width:

| True Footprint Side | N | `s160` R@1 | `s320` R@1 | `s640` R@1 | `s1280` R@1 | `dual_mean (320+640)` R@1 |
|---|---:|---:|---:|---:|---:|---:|
| `< 150 m` (narrow) | 28 | 32.1% | **53.6%** | 35.7% | 7.1% | **53.6%** |
| `150–450 m` (medium) | 52 | 30.8% | 38.5% | 32.7% | 15.4% | **42.3%** |
| `> 450 m` (wide) | 30 | 10.0% | 23.3% | **30.0%** | 20.0% | — |
| **All held-out pairs** | **110** | 25.5% | 38.2% | 32.7% | 14.5% | **40.9%** |

**Takeaway:** Models trained solely on 320 m cells lose precision when forced to use a single mismatched cell size (`s160`, `s640`, `s1280` alone all drop overall R@1), even when given an oracle footprint-size selector (`31.8%` vs `38.2%`). However, **averaging 320 m + 640 m similarities at identical 160 m anchors (`dual_mean`)** consistently outperformed single-scale across both held-out pairs and all 4 Stage-1 models on the 199-frame benchmark.

---

## 2. Historical Satellite Multi-Reference (Esri Wayback)

Because public satellite basemaps are often 1–3+ years older than aerial footage (median lag ~27 months), we tested fetching 3–6 dated historical snapshots per test window (67 frames, Set A) and matching by closest capture date, closest season, or multi-reference score fusion:

| Reference Strategy (`real_l4@2500`, 320 m) | All (67) R@1 | R@5 | R@20 | Median Rank |
|---|---:|---:|---:|---:|
| `current` (default basemap) | **26.9%** | **55.2%** | **74.6%** | **4** |
| `closest_date` | 26.9% | 55.2% | 74.6% | 4 |
| `closest_season` | 22.4% | 44.8% | 68.7% | 7 |
| `oldest` | 25.4% | 47.8% | 70.1% | 6 |
| `fuse_max` (across dates) | 26.9% | 49.3% | 70.1% | 6 |
| `fuse_mean` (across dates) | 25.4% | 49.3% | 74.6% | 6 |

**Takeaway:** Wayback archives only hold *older* imagery than the current basemap, never fresher imagery. Matching season at the cost of older imagery hurt R@1 by −4.5 pt and R@5 by −10.4 pt. Imagery freshness matters more than seasonal alignment.

---

## 3. RoMa Certainty Calibration Collapse & Fix

During matcher iteration (`corr_v1` → `corr_v5` → `corr_v6` → `corr_v7`), increasing dataset size while relaxing batch composition caused a subtle calibration collapse:
- `corr_v5` achieved higher geometric keypoint accuracy (`PCK`), yet performed worse at 199-frame reranking because negative-pair certainty drifted up 4× (`0.0106 → 0.0432`), letting false positives outscore true matches.
- Restoring **strict `batch=4, grad_accum=1` (exact 2 positive : 1 negative : 1 synthetic per step)**, keeping frozen backbone encoders in `.eval()`, and setting `ce_weight=0.12` (`corr_v6` / `corr_v7`) restored `cert_neg = 0.0105` (`cert_ratio = 18.4×`) while preserving high geometric accuracy (`pck5 = 0.559`, `<= 50 m` hits rising from 30 → 37).

---

## 4. Dedicated FPV Branch & View Routing

On low-altitude, high-pitch FPV footage (16/199 frames):
- Generic Stage-1 retrieval (`real_l5`/`real_l6`) retrieves the right cell inside Top-20 for **60–75%** of FPV frames, but planar RoMa reranking destroys those hits (R@1 drops to **0–6%**).
- Using horizon-leveled directional frustum retrieval + a 3DoF `(x, y, yaw)` cross-attention verifier (`fpv_ret_v3 + fpv_ver_v2`) and **hard-routing only FPV frames** lifted FPV R@1 to **31.2% (5/16)** (and **66.7% [4/6]** on unseen Set B) with zero regression on the 183 non-FPV frames.
- On a 576-anchor × 16-frustum (`9,216` fp16 entries) index, CPU search latency was **5.0 ms**, demonstrating feasibility for much wider search corridors (50–2,500 km²).

---

## 5. Summary of Approaches That Did Not Transfer to Real Footage

- **Zero-shot matchers** (stock RoMa, MINIMA-RoMa, DINOv3 patch matching) on degraded video frames
- **Synthetic-only retrieval training** and **Game4Loc** (zero-shot): strong on synthetic orthomosaic benchmarks, weak on real H.264/broadcast-degraded footage
- **Single-image camera calibration** on degraded oblique aerial frames
- **Frame cropping / naive multi-frame averaging / learned patch-token verifier (`ver_v1`)** without dense correspondence supervision
- **VLM-based grid cell selection**: too slow and expensive relative to fine-tuned DINOv3 + RoMa
