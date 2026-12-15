# Architecture & Training Methodology

This document details the two-stage cross-view localization architecture, the proof-mark correspondence extraction pipeline, Stage-2 certainty calibration, and the hard-routed FPV frustum branch.

---

## 1. End-to-End Inference Pipeline

```mermaid
flowchart TD
    subgraph Input["Inputs"]
        IMG["Query Frame (H×W RGB)<br/>aspect preserved, ~224×400 tokens"]
        WIN["Satellite Search Window<br/>4×4 km @ ~1 m/px (North-up)"]
    end

    subgraph S1["Stage 1: Dual-Scale Retrieval (576 Anchors, 160 m Stride)"]
        A320["320 m Clamped Crops<br/>(zero black padding, 224×224)"]
        A640["640 m Clamped Crops<br/>(zero black padding, 224×224)"]
        ENC["Fine-Tuned DINOv3 ViT-L<br/>(last 6–8 blocks + LN trained,<br/>mean patch-token L2 embedding)"]
        WIN --> A320 --> ENC
        WIN --> A640 --> ENC
        IMG --> ENC
        ENC --> DUAL["dual_mean = 0.5·sim_320 + 0.5·sim_640<br/>(optional z-score 4-model ensemble)"]
    end

    subgraph Route["View-Aware Stage 2"]
        DUAL --> TOPK["Top-K Candidates (K=20–30)"]
        TOPK --> VR{"View Type?"}

        VR -- "Oblique / Nadir / Thermal" --> CROP["640 m Crop × 4 Quarter Turns<br/>(0°, 90°, 180°, 270°) @ 560×560"]
        CROP --> ROMA["Fine-Tuned RoMa (corr_v7)<br/>Dense Warp + Certainty Map"]
        ROMA --> MS3["Optional 3-Scale Refinement (Top-10)<br/>mean(384 m, 640 m, 960 m)"]
        MS3 --> HOMO["USAC-MAGSAC Homography<br/>+ Fused Score: sim + w·cert_mean"]

        VR -- "FPV (low-altitude oblique)" --> PREP["Sky/HUD Masking +<br/>Horizon Roll Leveling"]
        PREP --> FRUST["8-Heading × 2-Scale Frustum Index<br/>+ 3DoF (x, y, yaw) Cross-Attn Verifier"]
    end

    HOMO --> OUT["Ranked Candidates + Footprint Polygon + Certainty Gate"]
    FRUST --> OUT
```

### Why Dual-Scale Anchors Work
In single-scale retrieval (`320 m`), wide-footprint oblique frames (footprint > 450 m) underperform narrow frames (< 150 m) by over 30 percentage points (`23%` vs `54%` R@1). Evaluating both **320 m** and **640 m** crops centred on the **exact same 160 m stride anchor grid** (clamped cleanly inside the window boundary without black padding) preserves fine localization sharpness while giving wide views surrounding road/treeline context. Averaging cosine similarities (`0.5·s_320 + 0.5·s_640`) improved R@1 on **4/4 individual Stage-1 models** and on the ensemble without increasing spatial-prior bias (`circular-control R@1 = 1.0–2.0%`).

---

## 2. Correspondence Supervision from Geolocator Proofs

A core challenge in aerial-to-satellite matching is the lack of dense pixel-level ground truth between real, degraded, non-nadir footage and out-of-date satellite imagery. Synthetic renders alone fail to transfer.

Instead, we recover real frame-to-satellite homographies from published geolocation proofs where analysts drew matching colored annotations (boxes, lines, ellipses) on both the footage frame and a satellite screenshot:

```mermaid
flowchart LR
    PROOF["Published Proof Pair<br/>(Marked Frame + Marked Sat Screenshot)"] --> SEG["Color-Mark Extraction<br/>(Isolate matching annotation strokes)"]
    PROOF --> REG["Screenshot-to-Basemap Registration<br/>Multi-width × 4 Quarter Turns<br/>→ Georeferenced Esri Window"]
    SEG --> MATCH["Cross-Image Mark Correspondence<br/>+ Homography Fitting & QC"]
    REG --> MATCH
    MATCH --> INP["Inpaint / Remove Drawn Marks<br/>from Training Frames"]
    INP --> TRAIN["1,114 High-Purity Pairs (owl_corr_v5)<br/>Strict Spatial Isolation from Test Sets"]
    TRAIN --> ROMA_FT["RoMa Fine-Tuning (corr_v7)<br/>batch=4×1 (2 pos : 1 hard-neg : 1 synth)<br/>ce_weight=0.12, thermal_aug=0.15"]
```

### Critical Training & Calibration Details (`corr_v7`)
1. **Mark removal:** All human-drawn boxes/arrows are masked and inpainted prior to training so the matcher cannot cheat by matching colored overlays.
2. **Strict batch composition (`batch=4, grad_accum=1`):** Maintaining an exact 2:1:1 positive / negative / synthetic ratio with frozen encoders kept in `eval()` mode was essential for certainty calibration. Relaxing this ratio inflated negative certainty 4× (`0.0106 → 0.0432`), severely hurting reranking despite higher PCK.
3. **Near-miss hard negatives (`--hard-neg-frac 0.35`):** Sampling negatives 380–750 m away from the true footprint teaches RoMa to reject nearby look-alike tree rows and field intersections (`cert_auc_hard = 0.8897`, `cert_ratio = 18.39×`).
4. **Thermal augmentation (`--thermal-aug 0.15`):** Randomly rendering grayscale/inverted-polarity thermal-like frames during matcher training lifted held-out thermal `cert_auc` from `0.7252 → 0.8720` and real benchmark thermal R@1 from `23.5% → 32.4%` (solo) / `35.3%` (fused).
5. **3-Scale RoMa inference (`384 m, 640 m, 960 m`):** Evaluating the Top-10 candidates across three crop widths and averaging certainty (`auc_neg 0.8789 → 0.9002` on held-out pairs) raised 199-frame R@5 to **52.3% (104/199)** and nadir R@1 to **34.3%**.

---

## 3. Spatial Isolation & Evaluation Protocol

To guarantee zero geographic leakage between training pairs and evaluation windows:

```mermaid
flowchart LR
    ALL["Candidate Training Posts"] --> G1{"Distance ≥ 5.0 km<br/>from all 93 curated<br/>Set A sites?"}
    G1 -- "No" --> DROP1["Excluded (Fail-Closed)"]
    G1 -- "Yes" --> G2{"Distance ≥ 2.0 km<br/>from all 132 unseen<br/>Set B sites?"}
    G2 -- "No" --> DROP2["Excluded (Fail-Closed)"]
    G2 -- "Yes" --> SPLIT["Spatial Block Split<br/>Train vs Held-Out Val (500 sites)"]
    SPLIT --> SEL["Checkpoint & Hyperparameter<br/>Selection Strictly on Val"]
    SEL --> EVAL["One-Shot Evaluation on<br/>199 Real Test Frames"]
```

- **Metric definition:** A candidate anchor is counted as a hit if its cell centre lies within **160 m** (half a 320 m cell) of the reference point. Chance R@1 across 576 anchors is **0.5%**.
- **Metre-level accuracy:** In addition to cell-level R@1/R@5/R@20, Stage-2 homographies project the frame centre onto the satellite window to measure direct metre error (`≤ 160 m` and `≤ 50 m`).
- **Circular control test:** Pairing each frame against satellite windows of *other* sites measures how much retrieval relies on generic village/road priors vs genuine visual matching (`ctrl R@1 ≈ 1–2%` vs `20–24%` true Stage-1 R@1).

---

## 4. Why Low-Altitude FPV Requires a Separate Branch

On low-altitude, steep-pitch FPV footage, planar homography breaks down:
- Stage-1 retrieval (`real_l5`/`real_l6`) already puts 60–75% of FPV frames inside the Top-20 candidates, yet applying planar RoMa drops FPV R@1 toward 0–6%.
- The dedicated FPV branch applies sky/HUD token masking and horizon roll leveling, builds an 8-heading × 2-scale directional frustum index, and verifies Top-K candidates with a 3DoF `(x, y, yaw)` cross-attention verifier (`fpv_ret_v3 + fpv_ver_v2`).
- Hard-routing only FPV frames (16/199) recovers FPV R@1 to **31.2%** (and **66.7%** on unseen Set B) with strictly zero regression on the remaining 183 non-FPV frames.
