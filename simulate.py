"""
simulate.py – Replicate HackAP Problem 5 test conditions on any clean test video.

Applies:
  1. Projective perspective skew (warpPerspective) to simulate a high-angle CCTV camera.
  2. Synthetic uneven ground shadows via LAB L-channel elliptical overlays.
  3. FPS decimation (3–8 FPS) to simulate a low-frame-rate CCTV stream.
"""

import argparse
import math
import pathlib
import random

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Homography / perspective warp helpers
# ---------------------------------------------------------------------------

def build_homography(width: int, height: int, skew_strength: float, rng: random.Random) -> np.ndarray:
    """
    Build a projective homography that simulates a high-angle CCTV camera.

    Source corners are slightly inward from the frame edges.  Destination
    corners simulate trapezoidal distortion: top corners are pulled closer
    together (narrower), bottom corners are pushed further apart (wider),
    recreating the typical "looking down at a floor" perspective.

    Args:
        width: frame width in pixels.
        height: frame height in pixels.
        skew_strength: 0.0 → no distortion, 1.0 → strong distortion.
        rng: seeded Random instance so the warp is reproducible.

    Returns:
        3×3 homography matrix (float32).
    """
    margin = 0.02  # slight inward margin for source corners (fraction of dimension)

    # Source corners (slightly inward rectangle)
    src = np.float32([
        [width * margin,         height * margin],          # top-left
        [width * (1 - margin),   height * margin],          # top-right
        [width * (1 - margin),   height * (1 - margin)],   # bottom-right
        [width * margin,         height * (1 - margin)],   # bottom-left
    ])

    # Trapezoidal shift magnitudes (pixels), scaled by skew_strength
    top_squeeze   = skew_strength * width  * rng.uniform(0.08, 0.14)   # pull top corners inward
    bottom_spread = skew_strength * width  * rng.uniform(0.03, 0.07)   # push bottom corners outward
    vert_shift    = skew_strength * height * rng.uniform(0.03, 0.08)   # slight vertical tilt

    dst = np.float32([
        [width * margin         + top_squeeze,        height * margin         + vert_shift],   # top-left
        [width * (1 - margin)   - top_squeeze,        height * margin         + vert_shift],   # top-right
        [width * (1 - margin)   + bottom_spread,      height * (1 - margin)              ],   # bottom-right
        [width * margin         - bottom_spread,      height * (1 - margin)              ],   # bottom-left
    ])

    H, _ = cv2.findHomography(src, dst)
    return H


# ---------------------------------------------------------------------------
# Shadow helpers
# ---------------------------------------------------------------------------

def _make_shadow_params(
    width: int,
    height: int,
    n_ellipses: int,
    rng: random.Random,
) -> list[dict]:
    """
    Generate static parameters for each synthetic shadow ellipse.

    Returns a list of dicts with keys: cx, cy, rx, ry, angle, drift_x, drift_y.
    The drift values control per-frame sinusoidal movement.
    """
    params = []
    for _ in range(n_ellipses):
        params.append({
            "cx":      rng.uniform(0.1, 0.9) * width,
            "cy":      rng.uniform(0.1, 0.9) * height,
            "rx":      rng.uniform(0.05, 0.25) * width,
            "ry":      rng.uniform(0.05, 0.20) * height,
            "angle":   rng.uniform(0, 180),
            "drift_x": rng.uniform(0.003, 0.012),   # fraction of width per radian
            "drift_y": rng.uniform(0.003, 0.012),
        })
    return params


def apply_shadows(
    frame: np.ndarray,
    shadow_params: list[dict],
    shadow_intensity: float,
    frame_idx: int,
) -> np.ndarray:
    """
    Apply synthetic uneven ground shadows to *frame* in-place (returns new frame).

    Converts to LAB, darkens the L channel inside each elliptical region,
    then converts back.  Ellipse centres drift sinusoidally with *frame_idx*.

    Args:
        frame: BGR uint8 frame.
        shadow_params: list of ellipse parameter dicts from _make_shadow_params.
        shadow_intensity: 0.0 → no darkening, 1.0 → maximum darkening.
        frame_idx: current frame index (drives sinusoidal drift).

    Returns:
        Shadow-augmented BGR frame (uint8).
    """
    if shadow_intensity == 0.0 or not shadow_params:
        return frame

    h, w = frame.shape[:2]
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]  # 0–255 range in OpenCV's 8-bit LAB

    for sp in shadow_params:
        # Compute drifted centre for this frame
        cx = int(sp["cx"] + math.sin(frame_idx * sp["drift_x"]) * w * 0.04)
        cy = int(sp["cy"] + math.cos(frame_idx * sp["drift_y"]) * h * 0.03)
        cx = max(0, min(w - 1, cx))
        cy = max(0, min(h - 1, cy))

        rx = max(1, int(sp["rx"]))
        ry = max(1, int(sp["ry"]))
        angle = int(sp["angle"])

        # Build ellipse mask
        mask = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(mask, (cx, cy), (rx, ry), angle, 0, 360, 1.0, -1)

        # Soft-feather the mask with a Gaussian blur
        ksize = max(3, int(min(rx, ry) * 0.6) | 1)  # must be odd
        mask = cv2.GaussianBlur(mask, (ksize, ksize), 0)

        # Darken L channel proportionally to mask and intensity
        # shadow_intensity=1.0 → maximum darkening factor of 0.4 (very dark)
        darken = 1.0 - shadow_intensity * 0.6 * mask
        L = L * darken

    L = np.clip(L, 0, 255)
    lab[:, :, 0] = L
    result = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    return result


# ---------------------------------------------------------------------------
# FPS decimation helper
# ---------------------------------------------------------------------------

def pick_output_frames(
    n_input_frames: int,
    input_fps: float,
    fps_min: int,
    fps_max: int,
    rng: random.Random,
) -> list[int]:
    """
    Select which input frame indices to include in the output.

    For each one-second window of input, randomly choose between fps_min and
    fps_max frames to retain, simulating a variable low-FPS CCTV stream.

    Args:
        n_input_frames: total number of frames in the input video.
        input_fps: frames-per-second of the input video.
        fps_min: minimum output frames per second.
        fps_max: maximum output frames per second.
        rng: seeded Random instance.

    Returns:
        Sorted list of frame indices to include in the output.
    """
    frames_per_second = int(round(input_fps))
    selected: list[int] = []

    second = 0
    while True:
        start = second * frames_per_second
        if start >= n_input_frames:
            break
        end = min(start + frames_per_second, n_input_frames)
        window = list(range(start, end))

        n_pick = min(rng.randint(fps_min, fps_max), len(window))
        chosen = sorted(rng.sample(window, n_pick))
        selected.extend(chosen)
        second += 1

    return selected


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def simulate(args: argparse.Namespace) -> None:
    """Run the full simulation pipeline."""
    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    input_path  = pathlib.Path(args.input)
    output_path = pathlib.Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(f"Input video not found: {input_path}")

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")

    input_fps   = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_input = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width       = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"[simulate] Input : {input_path}  ({width}×{height} @ {input_fps:.2f} fps, {total_input} frames)")
    print(f"[simulate] Cam ID: {args.cam_id}")

    # --- Build homography once (seeded) ---
    H = build_homography(width, height, args.skew_strength, rng)

    # --- Shadow ellipse parameters (seeded, constant across frames) ---
    n_ellipses   = rng.randint(2, 4)
    shadow_params = _make_shadow_params(width, height, n_ellipses, rng)

    # --- Decide which frames to include ---
    selected_indices = set(
        pick_output_frames(total_input, input_fps, args.fps_min, args.fps_max, rng)
    )

    # --- Set up VideoWriter ---
    fourcc      = cv2.VideoWriter_fourcc(*"mp4v")
    output_fps  = (args.fps_min + args.fps_max) / 2.0   # nominal output FPS label
    writer      = cv2.VideoWriter(str(output_path), fourcc, output_fps, (width, height))

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open VideoWriter for: {output_path}")

    frames_written = 0
    frame_idx      = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx in selected_indices:
            # 1. Perspective warp
            warped = cv2.warpPerspective(frame, H, (width, height),
                                         flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_REFLECT_101)
            # 2. Shadow overlay
            shadowed = apply_shadows(warped, shadow_params, args.shadow_intensity, frame_idx)
            writer.write(shadowed)
            frames_written += 1

        frame_idx += 1

    cap.release()
    writer.release()

    effective_fps = frames_written / (total_input / input_fps) if input_fps > 0 else 0
    print(f"[simulate] Output: {output_path}")
    print(f"[simulate] Summary:")
    print(f"           Input FPS        : {input_fps:.2f}")
    print(f"           Effective out FPS: {effective_fps:.2f}")
    print(f"           Total frames out : {frames_written}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate HackAP Problem 5 CCTV test conditions on a clean video."
    )
    parser.add_argument("--input",            required=True,  help="Path to clean input video.")
    parser.add_argument("--output",           required=True,  help="Path to output video.")
    parser.add_argument("--cam_id",           default="cam01", help="Camera identifier string.")
    parser.add_argument("--fps_min",          type=int,   default=3,   help="Minimum output FPS.")
    parser.add_argument("--fps_max",          type=int,   default=8,   help="Maximum output FPS.")
    parser.add_argument("--shadow_intensity", type=float, default=0.4,
                        help="Shadow darkening strength [0.0–1.0].")
    parser.add_argument("--skew_strength",    type=float, default=0.3,
                        help="Perspective warp strength [0.0–1.0].")
    parser.add_argument("--seed",             type=int,   default=42,  help="Random seed.")
    return parser.parse_args()


if __name__ == "__main__":
    simulate(parse_args())
