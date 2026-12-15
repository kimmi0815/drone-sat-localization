# drone-sat-localization

**Aerial-to-Satellite Visual Geolocation for Degraded Drone & Aircraft Footage**

Given a single degraded aerial frame (oblique, nadir, thermal, or low-altitude FPV) captured somewhere inside a roughly known region (2–200 km) with no street-level imagery, locate it against standard satellite imagery alone.

- **199-frame real aerial benchmark** (4 × 4 km windows, 576 anchors at 160 m stride, hit ≤ 160 m): improved R@1 from **11.6%** (frozen DINOv3 ViT-L) to **35.7% (71/199)** with **69/199** frames localized within 160 m and **36/199** within 50 m.
- **Lite Release (`v0.1.0`) weights included** via GitHub Releases (`real_l5_step2000.pt` + `corr_v7_step4500.pt`, ~713 MB total) + a self-contained CLI demo you can run locally in ~1 minute.
- **Interactive 199-Frame Benchmark Explorer** (`explorer/index.html`): zero dependencies, runs directly in your browser on anonymized evaluation metrics.

> **Research Scope & Data Notice:** This repository contains experimental reports, anonymized numeric evaluation metrics, visualization tools, and lightweight inference code for offline computer vision and archival geolocation research. **No raw footage, training datasets, source URLs, or geographic coordinates are redistributed.**

---

## System Architecture

```mermaid
flowchart LR
    Q["Query Aerial Frame<br/>(Oblique / Nadir / Thermal / FPV)"] --> S1["Stage 1: Dual-Scale Retrieval<br/>Fine-tuned DINOv3 ViT-L<br/>320 m + 640 m crops at 160 m anchors"]
    SAT["Satellite Search Window<br/>(Esri World Imagery, ~1 m/px)"] --> S1
    S1 --> TOPK["Top-K Candidate Anchors<br/>(K = 20–30 of 576 cells)"]
    TOPK --> VR{"View Router"}

    VR -- "Oblique / Nadir / Thermal" --> S2A["Stage 2A: Dense Matching<br/>Proof-Mark Fine-Tuned RoMa (corr_v7)<br/>640 m crop × 4 quarter turns<br/>(optional 3-Scale: 384 / 640 / 960 m)"]
    S2A --> FUSE["Score Fusion<br/>sim + w × cert_mean<br/>+ USAC-MAGSAC Homography"]

    VR -- "Low-Altitude FPV" --> S2B["Stage 2B: Frustum Branch<br/>Horizon-Leveled Retrieval +<br/>3DoF (x, y, yaw) Cross-Attn Verifier"]

    FUSE --> OUT["Predicted Location (lat, lon)<br/>Footprint Polygon + Confidence"]
    S2B --> OUT
```

See [`docs/architecture.md`](docs/architecture.md) for detailed diagrams of the Dual-Scale anchor grid, the proof-mark correspondence extraction pipeline, RoMa calibration fixes, and the FPV frustum branch.

---

## Try It Locally

### 1. Interactive Benchmark Explorer (No GPU / No Install)

Open [`explorer/index.html`](explorer/index.html) directly in any browser (works over `file://` or GitHub Pages):

- Drag the **score fusion slider (`sim + w × cert`)** and toggle **FPV routing** to see R@1, R@5, R@20, and metre-level accuracy (`≤ 50 m`, `≤ 160 m`) update live across all 199 frames.
- Sweep the **RoMa certainty threshold** to inspect the Precision–Coverage curve (*"knowing when it knows"*).
- Run **Head-to-Head exact McNemar tests** between any two pipeline variants with a 199-frame win/loss matrix.

### 2. Run the Standalone Inference Demo (Lite Release Weights)

Install dependencies (Python 3.11–3.12, `uv` or `pip`):

```bash
uv venv && source .venv/bin/activate
uv pip install -e .
```

**Option A — Zero-asset self-test (no drone photo needed):**
Fetches a public satellite window at any coordinates, synthesizes a rotated, perspective-warped, JPEG-degraded oblique query from it, downloads the Lite Release checkpoints (`real_l5_step2000.pt` + `corr_v7_step4500.pt`), runs Dual-Scale Stage-1 + RoMa Stage-2, and writes an interactive `viewer.html`:

```bash
python demo/localize_demo.py \
  --lat 35.4875 --lon 138.7958 --window-m 1600 \
  --synthetic-test --top-k 6 --download --out demo_out
```

**Option B — Localize your own aerial image against an approximate search region:**

```bash
python demo/localize_demo.py \
  --frame path/to/aerial_frame.jpg \
  --lat 35.4875 --lon 138.7958 --window-m 4000 \
  --top-k 20 --download --out demo_out
```

**Option C — Localize against a local north-up satellite GeoTIFF/JPEG (known metres/pixel):**

```bash
python demo/localize_demo.py \
  --frame path/to/aerial_frame.jpg \
  --sat path/to/satellite_window.jpg --mpp 1.0 \
  --top-k 20 --download --out demo_out
```

Add `--zeroshot` to compare frozen DINOv3-L + stock RoMa against the fine-tuned Lite weights on the same input.

---

## 199-Frame Benchmark Results

Evaluated on **199 real aerial frames** split into Set A (`owl_v0`, 67 frames) and Set B (`owl_v1`, 132 spatially unseen frames ≥ 2.0 km from all training/known sites), inside 4 × 4 km windows (576 anchors at 160 m stride, hit ≤ 160 m, chance R@1 = 0.5%). All checkpoints and fusion recipes were selected strictly on spatially held-out validation splits with zero test-set tuning.

| System | Set A (`owl_v0`, 67) R@1 | Set B (`owl_v1`, 132) R@1 | **All 199 R@1 (95% CI)** | **All 199 R@5** | **All 199 R@20** | `≤ 160 m` / `≤ 50 m` |
|---|---:|---:|---:|---:|---:|---:|
| Frozen DINOv3 ViT-L (zero-shot) | 16.4% | 9.1% | 11.6% | 23.6% | 48.2% | — |
| `real_l3@1500` (Stage-1 only) | 20.9% | 17.4% | 18.6% | 44.7% | 62.8% | — |
| `real_l5@2000` (Stage-1, 320 m) | 25.4% | 21.2% | 22.6% (17.4–28.9) | 47.2% | 68.8% | 49 / 23 |
| `real_l5@2000` (Stage-1, Dual-Scale 320+640 m) | 34.3% | 18.9% | 24.1% (48/199) | 44.7% | 68.8% | — |
| `real_l5@2000 + 0.5×corr_v1` (Ref Baseline) | 41.8% | 26.5% | 31.7% (63/199, 25.6–38.4) | 50.3% | 68.8% | 59 / 30 |
| **`real_l5@2000 + 0.5×corr_v7` (Lite Release)** | **37.3%** | **27.3%** | **30.7% (61/199, 24.6–37.4)** | **49.8%** | **68.8%** | **62 / 33** |
| **`real_l5@2000 + 1.0×corr_v7` (Lite Release)** | **37.3%** | **26.5%** | **30.2% (60/199, 24.2–36.9)** | **50.3%** | **68.8%** | **61 / 35** |
| `ens_sota_v3 + 1.0×corr_v7` (unrouted) | 46.3% | 27.3% | 33.7% (67/199, 27.5–40.5) | 50.8% | **71.4%** | 68 / **37** |
| `ens_sota_v3 + 1.0×corr_v7_ms3` (3-Scale) + FPV | 47.8% | 28.8% | 35.2% (70/199, 28.9–42.0) | **52.3%** | 70.4% | **69** / 33 |
| **`ens_sota_v3 + 1.0×corr_v7` + FPV-routed (SOTA v3)** | **47.8%** | **29.5%** | **35.7% (71/199, 29.4–42.5)** | 50.8% | 70.4% | **69** / 36 |

**View-type breakdown (`ens_sota_v3 + 1.0×corr_v7 + FPV-routed`):**
- **Oblique** (112 frames): **38.4%** (43/112)
- **Thermal** (34 frames): **35.3%** (12/34)
- **Nadir** (35 frames): **31.4%** (11/35; **34.3%** with 3-Scale RoMa)
- **FPV** (16 frames): **31.2%** (5/16; **66.7%** on unseen Set B)

---

## Key Findings: What Worked & What Failed

### What Worked
1. **Learning dense correspondences from human-annotated geolocation proofs (`corr_v1` → `corr_v7`):**
   Geolocators routinely prove locations by drawing matching colored boxes/lines on both the aerial frame and a satellite screenshot. Recovering ~1,114 clean correspondence pairs from these proofs (and inpainting out the drawn marks before training) turned RoMa from a *hurting* zero-shot reranker (19% → 15% R@1) into the largest single lever (+9–11 pt R@1, *p* ≤ 0.0014) and unlocked metre-level precision (`≤ 50 m`).
2. **Strict positive/negative batch calibration in RoMa (`batch=4×1`, `ce_weight=0.12`):**
   Adding `--thermal-aug 0.15` and 380–750 m near-miss hard negatives (`--hard-neg-frac 0.35`) while keeping frozen encoders in `eval()` cut false-positive certainty 4× (`cert_ratio 18.4×`) and lifted solo thermal matching from 23.5% to **32.4%** (35.3% fused).
3. **Dual-Scale Stage-1 (`320 m + 640 m` at identical 160 m anchors):**
   Evaluating both scales at the same grid centres with zero black padding improved R@1 on **every model tested (4/4 models + ensemble)** on all 199 frames while keeping spatial-prior control bias at 1–2%.
4. **Hard View-Routing for Low-Altitude FPV:**
   Planar homography fails on near-horizontal low-altitude FPV imagery (crushing Stage-1 retrieval hits down to 0–6%). Hard-routing only FPV frames to a horizon-leveled frustum branch raised FPV R@1 to **31.2%** with zero regression on the other 183 frames.

### What Failed (Tested & Rejected)
- **Zero-shot feature matchers** (stock RoMa, MINIMA, DINOv3 patch matching) on real degraded footage: worse than Stage-1 retrieval alone.
- **Synthetic-only training & Game4Loc**: gains on synthetic aerial benchmarks did not transfer to real degraded video frames.
- **Historical satellite multi-reference (Esri Wayback)**: older imagery reduced recall; freshness matters more than seasonal matching (see [`reports/ablation_notes.md`](reports/ablation_notes.md)).
- **Satellite-only pretrained DINOv3 (`sat493m`) as a solo backbone**: lagged `lvd1689m` by ~10 pt on held-out oblique drone footage because early frozen layers lacked oblique/natural-image invariances.
- **Routing thermal frames to the FPV verifier**: degraded held-out thermal R@1 from 27.6% → 18.4% (exact McNemar *p* = 0.0078); rejected in favor of thermal augmentation inside `corr_v7`.

---

## Released Checkpoints (`v0.1.0` Lite Release)

Download manually from [GitHub Releases (`v0.1.0`)](https://github.com/kimmi0815/drone-sat-localization/releases/tag/v0.1.0) or pass `--download` to `demo/localize_demo.py`.

| File | Role | Base Model | Size | SHA-256 |
|---|---|---|---:|---|
| `real_l5_step2000.pt` | Stage-1 Dual-Scale Retriever (last 6 blocks fine-tuned) | `vit_large_patch16_dinov3.lvd1689m` | 288 MB | `42950cbfad03a2b9235e00f8b3fdde05dfefe2f5c3a23e722d56b60beff041c7` |
| `corr_v7_step4500.pt` | Stage-2 Dense Matcher (thermal-aug + hard-neg) | RoMa outdoor (DINOv2) | 425 MB | `94a4ee41a1b407963c8813746184278b41bed3115d54ef0694a17f309228d236` |

---

## Repository Contents

- [`explorer/index.html`](explorer/index.html) — Self-contained interactive 199-frame benchmark explorer
- [`data/benchmark_199.json`](data/benchmark_199.json) — Anonymized numeric benchmark metrics (zero images/coordinates/IDs)
- [`demo/localize_demo.py`](demo/localize_demo.py) — Standalone two-stage inference CLI + HTML overlay viewer
- [`docs/architecture.md`](docs/architecture.md) — Detailed architecture diagrams & calibration notes
- [`reports/sota_v3_summary.md`](reports/sota_v3_summary.md) — Complete SOTA v3 evaluation report
- [`reports/ablation_notes.md`](reports/ablation_notes.md) — Scale probe, multi-date imagery, FPV routing, and rejected hypotheses

---

## License & Responsible Use

- **Code, Explorer, and Reports:** Licensed under the [MIT License](LICENSE).
- **Stage-1 Weights (`real_l5_step2000.pt`):** Derivative of Meta's DINOv3 model and subject to the **DINOv3 License** — see [`LICENSE_DINOV3.md`](LICENSE_DINOV3.md) for required terms and prohibited end-uses.
- **Stage-2 Weights (`corr_v7_step4500.pt`):** Derivative of [Parskatt/RoMa](https://github.com/Parskatt/RoMa) (MIT) with DINOv2 backbone (Apache-2.0).
- **Satellite Tiles:** The optional `--lat`/`--lon` demo mode queries Esri World Imagery tiles on the fly for research visualization; users are responsible for complying with Esri's terms of use (or providing their own local imagery via `--sat`).
- **Intended Use:** Offline computer vision research, archival media verification, and academic benchmarking. Not intended for real-time guidance, targeting, or military applications.
