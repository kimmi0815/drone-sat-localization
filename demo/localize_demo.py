#!/usr/bin/env python3
"""Standalone two-stage aerial-to-satellite localization demo.

Pipeline (Lite Release):
  Stage 1: Fine-tuned DINOv3 ViT-L (`real_l5@2000`) with Dual-Scale (`320m + 640m`)
           evaluation on a 160 m stride grid (zero black padding via clamped crops).
  Stage 2: Proof-mark fine-tuned RoMa (`corr_v7@4500`, thermal-aug + hard-neg)
           re-ranking Top-K candidates across 4 quarter turns + USAC-MAGSAC homography.
  Fusion : `score = sim + fusion_weight * cert_mean` (default w = 1.0 for corr_v7).

Three ways to try it locally:
  1) Your own frame + a local north-up satellite image (known metres/pixel):
       python demo/localize_demo.py --frame query.jpg --sat window.jpg --mpp 1.0

  2) Your own frame + approximate search centre (fetches Esri World Imagery tiles):
       python demo/localize_demo.py --frame query.jpg --lat 35.3606 --lon 138.7274 --window-m 4000

  3) Zero-asset self-test (synthesizes a degraded oblique crop from any satellite window
     and localizes it back, reporting ground-truth metre error + HTML overlay viewer):
       python demo/localize_demo.py --lat 35.3606 --lon 138.7274 --window-m 2400 --synthetic-test

Add `--zeroshot` to compare against frozen DINOv3-L + stock RoMa without checkpoints.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

GITHUB_REPO = os.environ.get("DRONE_SAT_REPO", "kimmi0815/drone-sat-localization")
RELEASE_TAG = os.environ.get("DRONE_SAT_RELEASE", "v0.1.0")
CACHE_DIR = Path(os.environ.get("DRONE_SAT_CACHE", Path.home() / ".cache" / "drone-sat-localization"))

RELEASE_ASSETS = {
    "s1": {
        "filename": "real_l5_step2000.pt",
        "sha256": "42950cbfad03a2b9235e00f8b3fdde05dfefe2f5c3a23e722d56b60beff041c7",
    },
    "s2": {
        "filename": "corr_v7_step4500.pt",
        "sha256": "94a4ee41a1b407963c8813746184278b41bed3115d54ef0694a17f309228d236",
    },
}

ESRI_TILE_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
USER_AGENT = {"User-Agent": "drone-sat-localization-demo/0.1 (research demo)"}
TOKEN_AREA = 224 * 400


def pick_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---------------------------------------------------------------------------
# Checkpoint download & verification
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_checkpoint(user_path: str | None, key: str, allow_download: bool) -> Path:
    if user_path:
        p = Path(user_path).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        return p

    meta = RELEASE_ASSETS[key]
    dest = CACHE_DIR / RELEASE_TAG / meta["filename"]
    if dest.exists():
        return dest

    if not allow_download:
        raise FileNotFoundError(
            f"Checkpoint {meta['filename']} not found in cache ({dest}). "
            f"Pass --{key}-ckpt <path>, --download, or --zeroshot."
        )

    url = f"https://github.com/{GITHUB_REPO}/releases/download/{RELEASE_TAG}/{meta['filename']}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    print(f"Downloading {meta['filename']} from {url} ...")
    with requests.get(url, stream=True, timeout=120, headers=USER_AGENT) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
                    done += len(chunk)
                    if total:
                        print(f"\r  {done / 1e6:6.1f} / {total / 1e6:6.1f} MB ({done / total * 100:5.1f}%)", end="", flush=True)
        print()
    digest = sha256_file(tmp)
    if digest != meta["sha256"]:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"SHA256 mismatch for {meta['filename']}: got {digest}, expected {meta['sha256']}")
    tmp.rename(dest)
    print(f"Verified SHA256 -> {dest}")
    return dest


# ---------------------------------------------------------------------------
# Web Mercator satellite window fetcher (pure requests + PIL, no GDAL needed)
# ---------------------------------------------------------------------------

def _latlon_to_tile_f(lat: float, lon: float, z: int) -> tuple[float, float]:
    n = 2.0 ** z
    x = (lon + 180.0) / 360.0 * n
    lat_r = math.radians(lat)
    y = (1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n
    return x, y


def _tile_f_to_latlon(x: float, y: float, z: int) -> tuple[float, float]:
    n = 2.0 ** z
    lon = x / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / n))))
    return lat, lon


def fetch_esri_window(lat0: float, lon0: float, window_m: float = 4000.0, mpp: float = 1.0, zoom: int = 17) -> tuple[np.ndarray, dict[str, Any]]:
    """Fetch a north-up square Esri World Imagery window centred on (lat0, lon0)."""
    earth_circ_m = 40075016.68557849
    tile_ground_m = earth_circ_m * math.cos(math.radians(lat0)) / (2.0 ** zoom)
    cx_t, cy_t = _latlon_to_tile_f(lat0, lon0, zoom)
    half_t = (window_m / 2.0) / tile_ground_m

    tx0, tx1 = int(math.floor(cx_t - half_t)), int(math.floor(cx_t + half_t))
    ty0, ty1 = int(math.floor(cy_t - half_t)), int(math.floor(cy_t + half_t))
    nx, ny = tx1 - tx0 + 1, ty1 - ty0 + 1

    session = requests.Session()
    session.headers.update(USER_AGENT)

    def _get(args: tuple[int, int]) -> tuple[int, int, np.ndarray]:
        tx, ty = args
        for _ in range(3):
            try:
                r = session.get(ESRI_TILE_URL.format(z=zoom, y=ty, x=tx), timeout=20)
                if r.status_code == 200:
                    return tx, ty, np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"))
            except requests.RequestException:
                pass
        return tx, ty, np.zeros((256, 256, 3), dtype=np.uint8)

    mosaic = np.zeros((ny * 256, nx * 256, 3), dtype=np.uint8)
    coords = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]
    print(f"Fetching {len(coords)} Esri World Imagery tiles (z={zoom}, {window_m:.0f}m window)...")
    with ThreadPoolExecutor(max_workers=8) as ex:
        for tx, ty, tile in ex.map(_get, coords):
            ox, oy = (tx - tx0) * 256, (ty - ty0) * 256
            mosaic[oy:oy + 256, ox:ox + 256] = tile

    # Crop exact requested ground extent in tile-pixel coordinates, then resize to mpp
    px_left = (cx_t - half_t - tx0) * 256.0
    px_right = (cx_t + half_t - tx0) * 256.0
    px_top = (cy_t - half_t - ty0) * 256.0
    px_bot = (cy_t + half_t - ty0) * 256.0

    x0, x1 = max(0, int(round(px_left))), min(mosaic.shape[1], int(round(px_right)))
    y0, y1 = max(0, int(round(px_top))), min(mosaic.shape[0], int(round(px_bot)))
    cropped = mosaic[y0:y1, x0:x1]
    out_px = int(round(window_m / mpp))
    sat = cv2.resize(cropped, (out_px, out_px), interpolation=cv2.INTER_AREA)

    geo = {
        "lat0": lat0,
        "lon0": lon0,
        "window_m": window_m,
        "mpp": mpp,
        "zoom": zoom,
        "tile_ground_m": tile_ground_m,
        "cx_t": cx_t,
        "cy_t": cy_t,
        "half_t": half_t,
        "out_px": out_px,
    }
    return sat, geo


def px_to_latlon(px: float, py: float, geo: dict[str, Any]) -> tuple[float, float]:
    fx = px / geo["out_px"]
    fy = py / geo["out_px"]
    tx = (geo["cx_t"] - geo["half_t"]) + fx * (2.0 * geo["half_t"])
    ty = (geo["cy_t"] - geo["half_t"]) + fy * (2.0 * geo["half_t"])
    return _tile_f_to_latlon(tx, ty, geo["zoom"])


# ---------------------------------------------------------------------------
# Stage 1: Fine-tuned DINOv3 ViT-L Dual-Scale Retriever
# ---------------------------------------------------------------------------

class FineTunedDINOv3(nn.Module):
    def __init__(self, arch: str = "vit_large_patch16_dinov3.lvd1689m", train_blocks: int = 6):
        super().__init__()
        self.vit = timm.create_model(arch, pretrained=True, num_classes=0)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.05)))
        cfg = self.vit.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.vit.forward_features((x / 255.0 - self.mean) / self.std)
        return F.normalize(tokens[:, self.vit.num_prefix_tokens:].mean(1), dim=-1)


class Stage1Retriever:
    def __init__(self, ckpt_path: Path | None, dev: str, res: int = 224):
        self.dev = dev
        self.res = res
        if ckpt_path is not None:
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            self.model = FineTunedDINOv3(ck["arch"], ck["train_blocks"])
            self.model.load_state_dict(ck["state"], strict=False)
            self.res = int(ck.get("res", res))
            self.label = f"fine-tuned ({ckpt_path.name})"
        else:
            self.model = FineTunedDINOv3("vit_large_patch16_dinov3.lvd1689m", 0)
            self.label = "frozen DINOv3 ViT-L (zero-shot)"
        self.model = self.model.to(dev).eval()

    def frame_input_size(self, h: int, w: int) -> tuple[int, int]:
        H = max(16, round(math.sqrt(TOKEN_AREA * h / w) / 16) * 16)
        W = max(16, round(math.sqrt(TOKEN_AREA * w / h) / 16) * 16)
        return H, W

    @torch.no_grad()
    def embed(self, imgs: list[np.ndarray], size: tuple[int, int] | None = None, bs: int = 32) -> np.ndarray:
        size = size or (self.res, self.res)
        if self.dev == "cuda":
            bs = 96
        out = []
        use_bf16 = self.dev == "cuda"
        for s in range(0, len(imgs), bs):
            x = torch.from_numpy(np.stack(imgs[s:s + bs])).to(self.dev).permute(0, 3, 1, 2).float()
            if tuple(x.shape[-2:]) != tuple(size):
                x = F.interpolate(x, size=size, mode="bicubic", antialias=True, align_corners=False).clamp(0, 255)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                e = self.model(x)
            out.append(F.normalize(e.float(), dim=-1).cpu().numpy())
        return np.concatenate(out).astype("float32")


def build_grid_anchors(sat_shape: tuple[int, int], mpp: float, cell_m: float = 320.0, stride_m: float = 160.0) -> tuple[np.ndarray, int, int]:
    """Return anchor pixel centres (N, 2) as (cx_px, cy_px) matching the 199-frame grid."""
    h, w = sat_shape
    cell_px = int(round(cell_m / mpp))
    stride_px = int(round(stride_m / mpp))
    ny = max(1, (h - cell_px) // stride_px + 1)
    nx = max(1, (w - cell_px) // stride_px + 1)
    pts = [
        (j * stride_px + cell_px / 2.0, i * stride_px + cell_px / 2.0)
        for i in range(ny)
        for j in range(nx)
    ]
    return np.array(pts, dtype=np.float64), ny, nx


def extract_clamped_crops(sat: np.ndarray, centres_px: np.ndarray, mpp: float, side_m: float) -> list[np.ndarray]:
    h, w = sat.shape[:2]
    n = min(int(round(side_m / mpp)), h, w)
    crops = []
    for cx, cy in centres_px:
        c0 = min(max(int(round(cx - n / 2.0)), 0), w - n)
        r0 = min(max(int(round(cy - n / 2.0)), 0), h - n)
        crops.append(sat[r0:r0 + n, c0:c0 + n])
    return crops


# ---------------------------------------------------------------------------
# Stage 2: Proof-mark fine-tuned RoMa Matcher
# ---------------------------------------------------------------------------

def _rot90_matrix(k: int, w: int, h: int) -> np.ndarray:
    M = np.eye(3)
    cw, ch = w, h
    for _ in range(k % 4):
        M = np.array([[0, 1, 0], [-1, 0, cw - 1], [0, 0, 1]], float) @ M
        cw, ch = ch, cw
    return M


class Stage2Matcher:
    def __init__(self, ckpt_path: Path | None, dev: str, num_samples: int = 2000):
        from romatch import roma_outdoor

        self.dev = dev
        self.num = num_samples
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True) if ckpt_path is not None else None
        self.label = f"fine-tuned ({ckpt_path.name})" if ckpt_path is not None else "stock RoMa outdoor (zero-shot)"
        cuda = dev == "cuda"
        self.model = roma_outdoor(
            device=dev,
            weights=sd,
            coarse_res=560,
            upsample_res=(560, 560),
            amp_dtype=torch.bfloat16 if cuda else torch.float32,
            use_custom_corr=False,
        ).eval()
        self.model.upsample_preds = False

    @torch.no_grad()
    def match(self, img0: np.ndarray, img1: np.ndarray):
        warp, cert = self.model.match(Image.fromarray(img0), Image.fromarray(img1), device=self.dev)
        m, c = self.model.sample(warp, cert, num=self.num)
        k0, k1 = self.model.to_pixel_coordinates(m, img0.shape[0], img0.shape[1], img1.shape[0], img1.shape[1])
        w = cert.shape[-1] // 2 if cert.shape[-1] == 2 * cert.shape[-2] else cert.shape[-1]
        dense = cert[..., :w].float().flatten()
        top = dense.topk(max(1, dense.numel() // 10)).values
        return (
            k0.float().cpu().numpy(),
            k1.float().cpu().numpy(),
            c.float().cpu().numpy(),
            {"cert_mean": float(dense.mean()), "cert_top": float(top.mean())},
        )


def padded_crop(sat: np.ndarray, cx_px: float, cy_px: float, side_px: int) -> tuple[np.ndarray, tuple[int, int]]:
    x0, y0 = int(round(cx_px - side_px / 2)), int(round(cy_px - side_px / 2))
    out = np.zeros((side_px, side_px, 3), dtype=np.uint8)
    xs, ys = max(x0, 0), max(y0, 0)
    xe, ye = min(x0 + side_px, sat.shape[1]), min(y0 + side_px, sat.shape[0])
    if xe > xs and ye > ys:
        out[ys - y0:ye - y0, xs - x0:xe - x0] = sat[ys:ye, xs:xe]
    return out, (x0, y0)


def score_candidate(matcher: Stage2Matcher, frame: np.ndarray, crop_img: np.ndarray, origin: tuple[int, int]) -> dict[str, Any]:
    fs = 640.0 / max(frame.shape[:2])
    f_small = cv2.resize(frame, (round(frame.shape[1] * fs), round(frame.shape[0] * fs)), interpolation=cv2.INTER_AREA)
    cs = 560.0 / crop_img.shape[0]
    c_small = cv2.resize(crop_img, (560, 560), interpolation=cv2.INTER_AREA)
    T = np.array([[1.0 / cs, 0.0, origin[0]], [0.0, 1.0 / cs, origin[1]], [0.0, 0.0, 1.0]])

    best = None
    for k in range(4):
        p0, p1, sc, stats = matcher.match(f_small, np.ascontiguousarray(np.rot90(c_small, k)))
        rec: dict[str, Any] = {
            "rot": k,
            **stats,
            "inliers": 0,
            "H": None,
            "centre_px": None,
            "corners_px": None,
        }
        if len(p0) >= 12:
            H, mask = cv2.findHomography(p0, p1, cv2.USAC_MAGSAC, 4.0, maxIters=5000, confidence=0.999)
            if H is not None:
                inl = mask.ravel().astype(bool)
                B2W = T @ np.linalg.inv(_rot90_matrix(k, 560, 560))
                H_full = B2W @ H @ np.diag([fs, fs, 1.0])
                rec["H"] = H_full
                rec["inliers"] = int(inl.sum())
                fh, fw = frame.shape[:2]
                ctr = cv2.perspectiveTransform(np.float32([[[fw / 2.0, fh / 2.0]]]), H_full)[0, 0]
                if np.isfinite(ctr).all():
                    rec["centre_px"] = [float(ctr[0]), float(ctr[1])]
                corners = np.float32([[[0, 0], [fw, 0], [fw, fh], [0, fh]]])
                warped = cv2.perspectiveTransform(corners, H_full)[0]
                if np.isfinite(warped).all():
                    rec["corners_px"] = warped.tolist()
        if best is None or rec["cert_mean"] > best["cert_mean"]:
            best = rec
    return best


# ---------------------------------------------------------------------------
# Optional synthetic degraded oblique frame generator (for zero-asset self-test)
# ---------------------------------------------------------------------------

def make_synthetic_query(sat: np.ndarray, mpp: float, seed: int = 42) -> tuple[np.ndarray, tuple[float, float]]:
    """Create a rotated, mildly perspective-warped, JPEG-degraded crop from `sat`."""
    rng = np.random.default_rng(seed)
    h, w = sat.shape[:2]
    margin = int(round(450.0 / mpp))
    cx = float(rng.uniform(margin, max(margin + 1, w - margin)))
    cy = float(rng.uniform(margin, max(margin + 1, h - margin)))
    angle = float(rng.uniform(0, 360))
    half_w = 190.0 / mpp
    half_h = 115.0 / mpp

    # Trapezoidal ground footprint (simulates ~35 deg oblique camera)
    local_quad = np.array([
        [-half_w * 1.18, -half_h],
        [half_w * 1.18, -half_h],
        [half_w * 0.85, half_h],
        [-half_w * 0.85, half_h],
    ], dtype=np.float32)
    rad = math.radians(angle)
    R = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]], dtype=np.float32)
    src_quad = (local_quad @ R.T) + np.array([cx, cy], dtype=np.float32)
    dst_quad = np.array([[0, 0], [640, 0], [640, 360], [0, 360]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src_quad, dst_quad)
    frame = cv2.warpPerspective(sat, M, (640, 360), flags=cv2.INTER_LINEAR)

    # Mild blur + contrast shift + JPEG compression (mimicking degraded broadcast footage)
    frame = cv2.GaussianBlur(frame, (3, 3), 0.7)
    frame = np.clip(frame.astype(np.float32) * 0.92 + 8.0, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 45])
    if ok:
        frame = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return frame, (cx, cy)


# ---------------------------------------------------------------------------
# Self-contained HTML viewer export
# ---------------------------------------------------------------------------

def _img_data_uri(rgb: np.ndarray, max_side: int = 1000, quality: int = 84) -> str:
    h, w = rgb.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        rgb = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_viewer_html(
    sat: np.ndarray,
    frame: np.ndarray,
    grid_sims: np.ndarray,
    ny: int,
    nx: int,
    centres_px: np.ndarray,
    ranked: list[dict[str, Any]],
    mpp: float,
    meta_summary: dict[str, Any],
    gt_px: tuple[float, float] | None,
) -> str:
    # Build annotated satellite overview (heatmap tint + top-5 boxes + top-1 footprint polygon)
    vis = sat.copy()
    h, w = vis.shape[:2]
    heat = grid_sims.reshape(ny, nx)
    hmin, hmax = float(heat.min()), float(heat.max())
    norm = ((heat - hmin) / max(1e-6, hmax - hmin) * 255.0).astype(np.uint8)
    heat_up = cv2.resize(norm, (w, h), interpolation=cv2.INTER_CUBIC)
    cmap = cv2.cvtColor(cv2.applyColorMap(heat_up, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(vis, 0.72, cmap, 0.28, 0)

    cell_half = int(round(160.0 / mpp))
    for i, c in enumerate(ranked[:5]):
        cx, cy = int(round(c["anchor_px"][0])), int(round(c["anchor_px"][1]))
        color = (48, 164, 108) if i == 0 else (245, 166, 35)
        thick = max(2, int(round(w / 500)))
        cv2.rectangle(blended, (cx - cell_half, cy - cell_half), (cx + cell_half, cy + cell_half), color, thick)
        cv2.putText(blended, f"#{i+1}", (cx - cell_half + 8, max(28, cy - cell_half + 28)),
                    cv2.FONT_HERSHEY_SIMPLEX, max(0.7, w / 1600), color, thick, cv2.LINE_AA)

    top1 = ranked[0]
    if top1.get("corners_px"):
        pts = np.array(top1["corners_px"], dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(blended, [pts], True, (62, 166, 255), max(3, int(round(w / 450))), cv2.LINE_AA)
    if top1.get("centre_px"):
        px, py = int(round(top1["centre_px"][0])), int(round(top1["centre_px"][1]))
        cv2.drawMarker(blended, (px, py), (62, 166, 255), cv2.MARKER_CROSS, max(24, w // 45), max(3, w // 500))
    if gt_px is not None:
        gx, gy = int(round(gt_px[0])), int(round(gt_px[1]))
        cv2.circle(blended, (gx, gy), max(14, w // 90), (229, 72, 77), max(3, w // 500))

    # Zoomed crop around top-1 anchor with footprint
    top_crop, (ox, oy) = padded_crop(sat, top1["anchor_px"][0], top1["anchor_px"][1], int(round(720.0 / mpp)))
    zoom_vis = top_crop.copy()
    if top1.get("corners_px"):
        pts_z = (np.array(top1["corners_px"]) - np.array([ox, oy])).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(zoom_vis, [pts_z], True, (62, 166, 255), 3, cv2.LINE_AA)
    if top1.get("centre_px"):
        px, py = int(round(top1["centre_px"][0] - ox)), int(round(top1["centre_px"][1] - oy))
        cv2.drawMarker(zoom_vis, (px, py), (62, 166, 255), cv2.MARKER_CROSS, 24, 3)
    if gt_px is not None:
        gx, gy = int(round(gt_px[0] - ox)), int(round(gt_px[1] - oy))
        cv2.circle(zoom_vis, (gx, gy), 12, (229, 72, 77), 3)

    frame_uri = _img_data_uri(frame, max_side=720)
    sat_uri = _img_data_uri(blended, max_side=1100)
    zoom_uri = _img_data_uri(zoom_vis, max_side=720)

    rows_html = []
    for i, c in enumerate(ranked[:10], 1):
        latlon = f"{c['lat']:.5f}, {c['lon']:.5f}" if "lat" in c else f"({c['anchor_px'][0]:.0f}, {c['anchor_px'][1]:.0f}) px"
        rows_html.append(
            f"<tr><td>#{i}</td><td>{c['score']:.4f}</td><td>{c['sim']:.4f}</td>"
            f"<td>{c['cert_mean']:.4f}</td><td>{c['inliers']}</td><td>{c['rot']*90}&deg;</td><td>{latlon}</td></tr>"
        )

    gt_badge = ""
    if meta_summary.get("synthetic_err_m") is not None:
        gt_badge = f"<span class='pill'>Self-test centre error: <b>{meta_summary['synthetic_err_m']:.1f} m</b></span>"

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>drone-sat-localization — Localization Result</title>
<style>
  :root {{
    --bg: #111113; --surface: #18191b; --surface2: #212225;
    --border: #363a3f; --text: #edeef0; --muted: #b0b4ba;
    --accent: #3e63dd; --green: #30a46c; --red: #e5484d;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
          background: var(--bg); color: var(--text); font-size: 14px; line-height: 1.5; }}
  .wrap {{ max-width: 1180px; margin: 0 auto; padding: 24px 20px 48px; }}
  header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 12px;
            border-bottom: 0.5px solid var(--border); padding-bottom: 14px; margin-bottom: 20px; }}
  h1 {{ font-size: 20px; margin: 0; font-weight: 600; letter-spacing: -0.01em; }}
  .meta {{ color: var(--muted); font-size: 12px; display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }}
  .pill {{ background: var(--surface2); border: 0.5px solid var(--border); border-radius: 6px; padding: 3px 8px; color: var(--text); }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 16px; }}
  @media (max-width: 820px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  .card {{ background: var(--surface); border: 0.5px solid var(--border); border-radius: 10px; padding: 14px; }}
  .card h2 {{ font-size: 14px; margin: 0 0 10px; font-weight: 600; color: var(--text); }}
  img {{ width: 100%; height: auto; border-radius: 6px; display: block; border: 0.5px solid var(--border); }}
  .legend {{ display: flex; gap: 14px; flex-wrap: wrap; margin-top: 8px; font-size: 12px; color: var(--muted); }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 5px; vertical-align: middle; }}
  table {{ width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; font-size: 13px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 0.5px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 500; font-size: 12px; }}
  tr:first-child td {{ color: var(--text); font-weight: 600; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Aerial-to-Satellite Localization Result</h1>
    <div class="meta">
      <span class="pill">Stage 1: {meta_summary['stage1']}</span>
      <span class="pill">Stage 2: {meta_summary['stage2']}</span>
      <span class="pill">Fusion: sim + {meta_summary['fusion_weight']} &times; cert</span>
      <span class="pill">Runtime: {meta_summary['elapsed_s']:.1f}s ({meta_summary['device']})</span>
      {gt_badge}
    </div>
  </header>

  <div class="grid">
    <div class="card">
      <h2>Query Frame</h2>
      <img src="{frame_uri}" alt="Query frame">
    </div>
    <div class="card">
      <h2>Top-1 Zoomed Match (720 m crop)</h2>
      <img src="{zoom_uri}" alt="Zoomed top-1 satellite match">
      <div class="legend">
        <span><span class="dot" style="background:#3ea6ff"></span>Estimated footprint &amp; centre</span>
        {"<span><span class='dot' style='background:#e5484d'></span>Synthetic ground truth</span>" if gt_px else ""}
      </div>
    </div>
  </div>

  <div class="card" style="margin-bottom:16px">
    <h2>Search Window Overview (Dual-Scale Heatmap + Top-5 Cells)</h2>
    <img src="{sat_uri}" alt="Search window overview">
    <div class="legend">
      <span><span class="dot" style="background:#30a46c"></span>Rank #1 cell (320 m)</span>
      <span><span class="dot" style="background:#f5a623"></span>Ranks #2&ndash;#5</span>
      <span><span class="dot" style="background:#3ea6ff"></span>RoMa homography footprint</span>
    </div>
  </div>

  <div class="card">
    <h2>Top-10 Reranked Candidates</h2>
    <table>
      <thead><tr><th>Rank</th><th>Fused Score</th><th>Stage-1 Sim</th><th>RoMa Cert</th><th>Inliers</th><th>Rot</th><th>Location</th></tr></thead>
      <tbody>{"".join(rows_html)}</tbody>
    </table>
  </div>
</div>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Two-stage aerial-to-satellite localization demo (Dual-Scale DINOv3 + RoMa).")
    ap.add_argument("--frame", help="Path to query drone/aerial image.")
    ap.add_argument("--sat", help="Path to north-up satellite reference image.")
    ap.add_argument("--mpp", type=float, default=1.0, help="Metres per pixel of --sat (default: 1.0).")
    ap.add_argument("--lat", type=float, help="Centre latitude for fetching Esri World Imagery window.")
    ap.add_argument("--lon", type=float, help="Centre longitude for fetching Esri World Imagery window.")
    ap.add_argument("--window-m", type=float, default=2400.0, help="Search window width in metres (default: 2400; 4000 for benchmark scale).")
    ap.add_argument("--zoom", type=int, default=17, help="Esri tile zoom level (default: 17).")
    ap.add_argument("--synthetic-test", action="store_true", help="Synthesize an oblique degraded query from the satellite window and localize it.")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed for --synthetic-test.")
    ap.add_argument("--s1-ckpt", help="Path to Stage-1 checkpoint (real_l5_step2000.pt).")
    ap.add_argument("--s2-ckpt", help="Path to Stage-2 checkpoint (corr_v7_step4500.pt).")
    ap.add_argument("--download", action="store_true", help="Auto-download Lite Release weights from GitHub Releases if not cached.")
    ap.add_argument("--zeroshot", action="store_true", help="Run frozen DINOv3-L + stock RoMa without fine-tuned checkpoints.")
    ap.add_argument("--scale-mode", choices=["dual_mean", "320", "640"], default="dual_mean", help="Stage-1 cell scale mode (default: dual_mean).")
    ap.add_argument("--top-k", type=int, default=10, help="Number of Stage-1 candidates to rerank with Stage-2 RoMa (default: 10).")
    ap.add_argument("--fusion-weight", type=float, default=1.0, help="Score fusion weight: sim + w * cert_mean (default: 1.0).")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--out", default="demo_out", help="Output directory for result.json and viewer.html.")
    args = ap.parse_args()

    t0 = time.time()
    dev = pick_device(args.device)
    print(f"Using device: {dev}")

    # 1. Load or fetch satellite window
    geo: dict[str, Any] | None = None
    if args.sat:
        sat = np.asarray(Image.open(args.sat).convert("RGB"))
        mpp = args.mpp
    elif args.lat is not None and args.lon is not None:
        sat, geo = fetch_esri_window(args.lat, args.lon, window_m=args.window_m, mpp=args.mpp, zoom=args.zoom)
        mpp = args.mpp
    else:
        ap.error("Provide either --sat <image> or --lat <LAT> --lon <LON>.")

    # 2. Load or synthesize query frame
    gt_px: tuple[float, float] | None = None
    if args.synthetic_test:
        frame, gt_px = make_synthetic_query(sat, mpp=mpp, seed=args.seed)
        print(f"Synthesized degraded oblique query ({frame.shape[1]}x{frame.shape[0]}) at gt_px=({gt_px[0]:.1f}, {gt_px[1]:.1f})")
    elif args.frame:
        frame = np.asarray(Image.open(args.frame).convert("RGB"))
    else:
        ap.error("Provide --frame <image> or use --synthetic-test.")

    # 3. Resolve checkpoints
    if args.zeroshot:
        s1_ckpt = s2_ckpt = None
    else:
        s1_ckpt = resolve_checkpoint(args.s1_ckpt, "s1", allow_download=args.download)
        s2_ckpt = resolve_checkpoint(args.s2_ckpt, "s2", allow_download=args.download)

    # 4. Stage 1: Dual-Scale DINOv3 retrieval
    print("Loading Stage-1 retriever...")
    s1 = Stage1Retriever(s1_ckpt, dev=dev)
    centres_px, ny, nx = build_grid_anchors(sat.shape[:2], mpp=mpp, cell_m=320.0, stride_m=160.0)
    print(f"Stage-1 [{s1.label}] scoring {len(centres_px)} anchors ({ny}x{nx} grid, mode={args.scale_mode})...")
    q_emb = s1.embed([frame], size=s1.frame_input_size(*frame.shape[:2]))[0]

    s320 = s640 = None
    if args.scale_mode in ("320", "dual_mean"):
        c320 = s1.embed(extract_clamped_crops(sat, centres_px, mpp=mpp, side_m=320.0))
        s320 = (q_emb @ c320.T).astype(np.float32)
    if args.scale_mode in ("640", "dual_mean"):
        c640 = s1.embed(extract_clamped_crops(sat, centres_px, mpp=mpp, side_m=640.0))
        s640 = (q_emb @ c640.T).astype(np.float32)

    if args.scale_mode == "dual_mean":
        sims = 0.5 * s320 + 0.5 * s640
    elif args.scale_mode == "320":
        sims = s320
    else:
        sims = s640

    top_k = min(args.top_k, len(centres_px))
    cand_idxs = np.argsort(-sims)[:top_k]

    # Free Stage-1 weights before loading Stage-2 RoMa
    del s1
    if dev == "cuda":
        torch.cuda.empty_cache()

    # 5. Stage 2: RoMa reranking + homography
    print(f"Loading Stage-2 matcher and reranking Top-{top_k} candidates (640 m crops x 4 rotations)...")
    s2 = Stage2Matcher(s2_ckpt, dev=dev)
    crop_px = int(round(640.0 / mpp))
    ranked: list[dict[str, Any]] = []
    for idx in cand_idxs:
        cx, cy = float(centres_px[idx, 0]), float(centres_px[idx, 1])
        c_img, origin = padded_crop(sat, cx, cy, crop_px)
        res = score_candidate(s2, frame, c_img, origin)
        sim_val = float(sims[idx])
        fused = sim_val + args.fusion_weight * res["cert_mean"]
        item: dict[str, Any] = {
            "cell_idx": int(idx),
            "anchor_px": [cx, cy],
            "sim": sim_val,
            "cert_mean": res["cert_mean"],
            "cert_top": res["cert_top"],
            "score": fused,
            "inliers": res["inliers"],
            "rot": res["rot"],
            "centre_px": res["centre_px"],
            "corners_px": res["corners_px"],
        }
        if geo is not None:
            px_use = res["centre_px"] or [cx, cy]
            lat_p, lon_p = px_to_latlon(px_use[0], px_use[1], geo)
            item["lat"] = lat_p
            item["lon"] = lon_p
        ranked.append(item)

    ranked.sort(key=lambda r: -r["score"])
    elapsed = time.time() - t0

    # 6. Report & export
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    synth_err = None
    if gt_px is not None:
        pred_px = ranked[0]["centre_px"] or ranked[0]["anchor_px"]
        synth_err = float(math.hypot(pred_px[0] - gt_px[0], pred_px[1] - gt_px[1]) * mpp)

    meta_summary = {
        "stage1": "frozen DINOv3-L" if args.zeroshot else s1_ckpt.name,
        "stage2": "stock RoMa" if args.zeroshot else s2_ckpt.name,
        "scale_mode": args.scale_mode,
        "top_k": top_k,
        "fusion_weight": args.fusion_weight,
        "device": dev,
        "elapsed_s": round(elapsed, 2),
        "synthetic_err_m": round(synth_err, 2) if synth_err is not None else None,
    }

    print("\n=== Top-5 Localization Candidates ===")
    for i, c in enumerate(ranked[:5], 1):
        loc = f"({c['lat']:.5f}, {c['lon']:.5f})" if "lat" in c else f"px=({c['anchor_px'][0]:.0f}, {c['anchor_px'][1]:.0f})"
        print(f"  #{i}  score={c['score']:.4f}  sim={c['sim']:.4f}  cert={c['cert_mean']:.4f}  inliers={c['inliers']:4d}  rot={c['rot']*90:3d}deg  {loc}")
    if synth_err is not None:
        print(f"\n[Self-test] Ground-truth centre error: {synth_err:.1f} m")

    (out_dir / "result.json").write_text(json.dumps({"summary": meta_summary, "candidates": ranked}, indent=2))
    html = render_viewer_html(sat, frame, sims, ny, nx, centres_px, ranked, mpp, meta_summary, gt_px)
    (out_dir / "viewer.html").write_text(html)
    print(f"\nSaved -> {out_dir / 'result.json'} and {out_dir / 'viewer.html'} ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
