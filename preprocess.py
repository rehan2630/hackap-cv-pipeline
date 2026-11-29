"""
preprocess.py – Shadow-robust video/image/stream preprocessing via LAB-space CLAHE.

Why LAB CLAHE?
--------------
Conventional histogram equalisation operates on all three colour channels
simultaneously, often producing colour artefacts and over-amplifying noise.
Working in the CIE L*a*b* (LAB) colour space instead lets us apply contrast
enhancement *only* to the luminance channel (L), leaving hue and saturation
(a* and b*) untouched.  This is critical for CCTV footage recorded in
environments with uneven ground illumination (harsh sunlight patches, deep
shadows from pillars or vehicles) where the colour content is a reliable cue
but the brightness varies wildly across the frame.

CLAHE (Contrast Limited Adaptive Histogram Equalisation) goes one step
further: it divides the image into small tiles and equalises each tile
independently, then clips the histogram to a user-defined limit before
redistribution to prevent noise amplification in near-uniform regions.

Together, LAB + CLAHE:
  • Brightens dark shadow regions so foreground objects remain visible.
  • Suppresses over-exposure in bright patches without washing out colour.
  • Preserves fine texture needed for person/object detection downstream.
  • Introduces no colour shift artefacts.
"""

import argparse
import pathlib
import sys
from typing import Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Core processing function
# ---------------------------------------------------------------------------

def apply_lab_clahe(
    frame: np.ndarray,
    clip_limit: float,
    tile_grid_size: int,
) -> np.ndarray:
    """
    Apply CLAHE to the L channel of a BGR frame converted to LAB colour space.

    Args:
        frame:          Input BGR image (uint8, H×W×3).
        clip_limit:     CLAHE contrast clip limit.  Higher values → stronger
                        contrast enhancement but more noise amplification.
                        Typical range: 1.0–4.0.  Default 2.0.
        tile_grid_size: Side length (N) of the NxN tile grid used by CLAHE.
                        Smaller tiles → more localised equalisation.
                        Default 8 (i.e. 8×8 tiles).

    Returns:
        Contrast-enhanced BGR image (uint8, same shape as *frame*).
    """
    lab   = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe   = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=(tile_grid_size, tile_grid_size),
    )
    l_eq  = clahe.apply(l)

    lab_eq  = cv2.merge([l_eq, a, b])
    result  = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)
    return result


# ---------------------------------------------------------------------------
# Mode implementations
# ---------------------------------------------------------------------------

def _open_writer(
    output_path: pathlib.Path,
    width: int,
    height: int,
    fps: float,
) -> cv2.VideoWriter:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        sys.exit(f"[preprocess] ERROR: Cannot open VideoWriter: {output_path}")
    return writer


def process_image(args: argparse.Namespace) -> None:
    """Load a single image, apply LAB CLAHE, and save / display."""
    src = pathlib.Path(args.input)
    if not src.exists():
        sys.exit(f"[preprocess] ERROR: Image not found: {src}")

    frame    = cv2.imread(str(src))
    if frame is None:
        sys.exit(f"[preprocess] ERROR: cv2.imread failed for: {src}")

    enhanced = apply_lab_clahe(frame, args.clip_limit, args.tile_grid_size)

    if args.output:
        dst = pathlib.Path(args.output)
        cv2.imwrite(str(dst), enhanced)
        print(f"[preprocess] Saved: {dst}")

    if args.show:
        combined = np.hstack([frame, enhanced])
        win = f"[{args.cam_id}] Original (left) | LAB-CLAHE (right)"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.imshow(win, combined)
        print("[preprocess] Press any key to close.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def process_video(args: argparse.Namespace) -> None:
    """Read every frame of a video, apply LAB CLAHE, write output."""
    src = pathlib.Path(args.input)
    if not src.exists():
        sys.exit(f"[preprocess] ERROR: Video not found: {src}")

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        sys.exit(f"[preprocess] ERROR: Cannot open video: {src}")

    fps         = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total       = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width       = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"[preprocess] Input : {src}  ({width}×{height} @ {fps:.2f} fps, ~{total} frames)")

    writer: cv2.VideoWriter | None = None
    if args.output:
        writer = _open_writer(pathlib.Path(args.output), width, height, fps)

    win_name = f"[{args.cam_id}] LAB-CLAHE preview  (q to quit)"
    if args.show:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        enhanced = apply_lab_clahe(frame, args.clip_limit, args.tile_grid_size)

        if writer:
            writer.write(enhanced)

        frame_idx += 1
        if frame_idx % 50 == 0 or frame_idx == 1:
            pct = (frame_idx / total * 100) if total > 0 else 0
            print(f"[preprocess]   frame {frame_idx}/{total}  ({pct:.1f}%)", end="\r")

        if args.show:
            cv2.imshow(win_name, enhanced)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("\n[preprocess] Interrupted by user.")
                break

    cap.release()
    if writer:
        writer.release()
        print(f"\n[preprocess] Saved: {args.output}")

    if args.show:
        cv2.destroyAllWindows()

    print(f"\n[preprocess] Done. {frame_idx} frames processed.")


def process_stream(args: argparse.Namespace) -> None:
    """Open a live camera stream, apply LAB CLAHE, display in real time."""
    cam_index = 0
    if args.input is not None:
        try:
            cam_index = int(args.input)
        except (ValueError, TypeError):
            cam_index = args.input  # allow device paths like /dev/video0

    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        sys.exit(f"[preprocess] ERROR: Cannot open camera index/path: {cam_index}")

    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"[preprocess] Stream: camera {cam_index}  ({width}×{height} @ {fps:.2f} fps)")

    writer: cv2.VideoWriter | None = None
    if args.output:
        writer = _open_writer(pathlib.Path(args.output), width, height, fps)

    win_name = f"[{args.cam_id}] Live LAB-CLAHE  (q to quit)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[preprocess] Stream ended or frame read failed.")
            break

        enhanced = apply_lab_clahe(frame, args.clip_limit, args.tile_grid_size)

        if writer:
            writer.write(enhanced)

        cv2.imshow(win_name, enhanced)
        frame_count += 1

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("[preprocess] Stream stopped by user.")
            break

    cap.release()
    if writer:
        writer.release()
        print(f"[preprocess] Stream output saved: {args.output}")

    cv2.destroyAllWindows()
    print(f"[preprocess] Total frames captured: {frame_count}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Shadow-robust LAB-space CLAHE preprocessing for video/image/stream.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--input", default=None,
        help="Path to image or video file, or camera index (stream mode).",
    )
    parser.add_argument(
        "--output", default=None,
        help="Output path.  For stream mode, omit to display only.",
    )
    parser.add_argument(
        "--clip_limit", type=float, default=2.0,
        help="CLAHE clip limit (default 2.0).",
    )
    parser.add_argument(
        "--tile_grid_size", type=int, default=8,
        help="CLAHE tile grid size N (uses NxN tiles, default 8).",
    )
    parser.add_argument(
        "--mode", choices=["image", "video", "stream"], default="video",
        help="Processing mode (default: video).",
    )
    parser.add_argument(
        "--show", action="store_true",
        help="Display output in real time (always on for stream mode).",
    )
    parser.add_argument(
        "--cam_id", default="cam01",
        help="Camera identifier string used for window titles.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.mode == "image":
        if args.input is None:
            sys.exit("[preprocess] ERROR: --input is required for image mode.")
        process_image(args)

    elif args.mode == "video":
        if args.input is None:
            sys.exit("[preprocess] ERROR: --input is required for video mode.")
        process_video(args)

    elif args.mode == "stream":
        process_stream(args)
