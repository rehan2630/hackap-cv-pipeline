"""
1_ingestion/simulate.py
-----------------------
Replicates HackAP Problem 5 (Footfall Density & Congestion Heatmapping) test
conditions on any clean input .mp4 by applying:

  (a) A slight projective perspective skew   – cv2.warpPerspective
  (b) 2-3 synthetic uneven dark ground-plane shadow polygons
      blended with Gaussian blur
  (c) Frame decimation down to 5 FPS with H.264 (mp4v) compression

Usage
-----
python 1_ingestion/simulate.py --input <clean>.mp4 --output <degraded>.mp4 \\
       [--cam_id cam01] [--skew_strength 0.03] [--shadow_alpha 0.45] [--seed 42]
"""

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# (a) Perspective skew
# ---------------------------------------------------------------------------

def build_perspective_matrix(
    width: int,
    height: int,
    skew_strength: float,
    rng: random.Random,
) -> np.ndarray:
    """
    Build a 3×3 homography that applies a slight trapezoidal (CCTV-like) skew.

    Source corners are the full frame; destination corners are shifted inward
    at the top (simulating a high-angle camera looking slightly downward).
    skew_strength is a fraction of the frame dimension (0 = identity, 1 = extreme).
    """
    s = skew_strength
    w, h = float(width), float(height)

    # Small random jitter so each cam_id produces a unique but reproducible warp
    jx = rng.uniform(0.3, 0.7) * s * w
    jy = rng.uniform(0.1, 0.4) * s * h

    src = np.float32([
        [0,     0],
        [w - 1, 0],
        [w - 1, h - 1],
        [0,     h - 1],
    ])
    dst = np.float32([
        [jx,          jy],
        [w - 1 - jx,  jy],
        [w - 1,        h - 1],
        [0,            h - 1],
    ])
    H = cv2.getPerspectiveTransform(src, dst)
    return H


def apply_skew(frame: np.ndarray, H: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    return cv2.warpPerspective(frame, H, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


# ---------------------------------------------------------------------------
# (b) Shadow polygons
# ---------------------------------------------------------------------------

def _generate_shadow_params(
    width: int,
    height: int,
    n_shadows: int,
    rng: random.Random,
) -> list[dict]:
    """
    Pre-generate n_shadows irregular polygon descriptors.
    Each polygon drifts slowly across frames via sinusoidal offsets.
    """
    shadows = []
    for _ in range(n_shadows):
        # Random polygon with 4-6 vertices, roughly ground-plane shaped
        cx = rng.randint(width  // 4, 3 * width  // 4)
        cy = rng.randint(height // 4, 3 * height // 4)
        n_verts = rng.randint(4, 6)
        radii = [rng.randint(min(width, height) // 8,
                              min(width, height) // 3)
                 for _ in range(n_verts)]
        angles = sorted(rng.uniform(0, 2 * np.pi) for _ in range(n_verts))
        # Drift speed & direction
        drift_x = rng.uniform(0.3, 1.2) * rng.choice([-1, 1])
        drift_y = rng.uniform(0.1, 0.6) * rng.choice([-1, 1])
        drift_freq = rng.uniform(0.01, 0.04)
        blur_k = rng.choice([51, 71, 91])          # Gaussian blur kernel size
        shadows.append(dict(cx=cx, cy=cy, radii=radii, angles=angles,
                            drift_x=drift_x, drift_y=drift_y,
                            drift_freq=drift_freq, blur_k=blur_k))
    return shadows


def apply_shadows(
    frame: np.ndarray,
    shadow_params: list[dict],
    frame_idx: int,
    alpha: float,
) -> np.ndarray:
    """
    Overlay 2-3 dark ground-plane shadow polygons blended with Gaussian blur.

    Strategy:
      1. Build a full-frame shadow mask (float32, 0=no shadow, 1=full shadow).
      2. Gaussian-blur the mask edges for soft penumbra.
      3. Blend into the frame on the LAB L-channel for realism.
    """
    h, w = frame.shape[:2]
    shadow_mask = np.zeros((h, w), dtype=np.float32)

    for sp in shadow_params:
        t = frame_idx * sp['drift_freq']
        ox = int(sp['drift_x'] * np.sin(t) * w * 0.05)
        oy = int(sp['drift_y'] * np.cos(t) * h * 0.05)
        cx = np.clip(sp['cx'] + ox, 0, w - 1)
        cy = np.clip(sp['cy'] + oy, 0, h - 1)

        pts = []
        for r, a in zip(sp['radii'], sp['angles']):
            px = int(cx + r * np.cos(a))
            py = int(cy + r * np.sin(a))
            pts.append([px, py])
        poly = np.array(pts, dtype=np.int32)

        local_mask = np.zeros((h, w), dtype=np.float32)
        cv2.fillPoly(local_mask, [poly], 1.0)

        # Soft edges via Gaussian blur
        bk = sp['blur_k']
        local_mask = cv2.GaussianBlur(local_mask, (bk, bk), 0)
        shadow_mask = np.clip(shadow_mask + local_mask, 0.0, 1.0)

    # Apply darkening on LAB L-channel
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    darken = 1.0 - alpha * shadow_mask
    lab[:, :, 0] = np.clip(L * darken, 0, 255)
    result = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    return result


# ---------------------------------------------------------------------------
# (c) Frame decimation to 5 FPS
# ---------------------------------------------------------------------------

def pick_decimated_indices(total_frames: int, src_fps: float,
                           target_fps: float) -> list[int]:
    """
    Select frame indices from the source video that correspond to a
    target_fps output stream (uniform temporal sampling).
    """
    if src_fps <= target_fps:
        return list(range(total_frames))
    step = src_fps / target_fps
    indices = []
    t = 0.0
    while t < total_frames:
        indices.append(int(t))
        t += step
    return indices


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Simulate HackAP Problem 5 test conditions on a clean MP4.")
    p.add_argument("--input",          required=True,  help="Path to clean input .mp4")
    p.add_argument("--output",         required=True,  help="Path for degraded output .mp4")
    p.add_argument("--cam_id",         default="cam01",help="Camera ID (affects warp seed)")
    p.add_argument("--skew_strength",  type=float, default=0.03,
                   help="Projective skew magnitude (0=none, 0.1=strong). Default: 0.03")
    p.add_argument("--shadow_alpha",   type=float, default=0.45,
                   help="Shadow darkness (0=none, 1=black). Default: 0.45")
    p.add_argument("--target_fps",     type=float, default=5.0,
                   help="Output FPS after decimation. Default: 5")
    p.add_argument("--n_shadows",      type=int,   default=None,
                   help="Number of shadow polygons (2 or 3). Default: random 2-3")
    p.add_argument("--seed",           type=int,   default=42,
                   help="Random seed for reproducibility. Default: 42")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    input_path  = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        sys.exit(f"[ERROR] Input file not found: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open video: {input_path}")

    src_fps     = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width       = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"[simulate] Input : {input_path.name}  |  {width}×{height}  |  {src_fps:.1f} FPS  |  {total_frames} frames")

    # Seed per cam_id so the same cam always gets the same warp
    rng = random.Random(args.seed + hash(args.cam_id) % (2**31))

    # (a) Build perspective matrix once
    H = build_perspective_matrix(width, height, args.skew_strength, rng)

    # (b) Pre-generate shadow polygons
    n_shadows = args.n_shadows if args.n_shadows else rng.randint(2, 3)
    shadow_params = _generate_shadow_params(width, height, n_shadows, rng)

    # (c) Decimation indices
    target_fps   = args.target_fps
    out_indices  = set(pick_decimated_indices(total_frames, src_fps, target_fps))

    # VideoWriter – mp4v codec (H.264-compatible container)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out    = cv2.VideoWriter(str(output_path), fourcc, target_fps, (width, height))
    if not out.isOpened():
        sys.exit(f"[ERROR] Cannot open VideoWriter for: {output_path}")

    frames_written = 0
    for frame_idx in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx not in out_indices:
            continue

        # Apply pipeline
        frame = apply_skew(frame, H)
        frame = apply_shadows(frame, shadow_params, frame_idx, args.shadow_alpha)

        out.write(frame)
        frames_written += 1

        if frames_written % 50 == 0:
            print(f"\r  frames written: {frames_written}", end="", flush=True)

    cap.release()
    out.release()
    print()

    eff_fps = frames_written / (total_frames / src_fps) if src_fps > 0 else 0
    print(f"[simulate] Done.")
    print(f"  Input FPS       : {src_fps:.2f}")
    print(f"  Target FPS      : {target_fps:.2f}")
    print(f"  Effective FPS   : {eff_fps:.2f}")
    print(f"  Frames written  : {frames_written}")
    print(f"  Shadow polygons : {n_shadows}")
    print(f"  Output          : {output_path}")


if __name__ == "__main__":
    main()
