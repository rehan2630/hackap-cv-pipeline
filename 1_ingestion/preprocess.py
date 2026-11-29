"""
1_ingestion/preprocess.py
--------------------------
Shadow-robust frame preprocessing using LAB-space CLAHE.

Why LAB + CLAHE?
----------------
CCTV footage from large indoor/outdoor spaces suffers from spatially uneven
illumination: bright skylights, dark corners, moving cloud shadows, and
fixture fall-off all create a strongly non-uniform L (luminance) field.

Conventional histogram equalisation on BGR channels pushes colour balance
off and confuses colour-based detectors.  By converting to CIE-LAB and
applying CLAHE *only on the L channel* we:
  • locally normalise luminance without touching colour (a, b channels).
  • clip amplification at `clip_limit` to suppress noise amplification in
    already-uniform regions (the key CLAHE advantage over global HE).
  • preserve chrominance so HSV/colour-based detection still works downstream.

The result is a frame where shadow-darkened and over-lit regions are both
pulled toward a consistent mid-range luminance, dramatically improving
person-detection recall across the whole ground plane.

Usage
-----
# Single image
python 1_ingestion/preprocess.py --mode image \\
    --input data/frames/frame_000.jpg --output data/frames/frame_000_clahe.jpg

# Full video
python 1_ingestion/preprocess.py --mode video \\
    --input  data/videos/simulated.mp4 \\
    --output data/videos/preprocessed.mp4 --show

# Live camera stream
python 1_ingestion/preprocess.py --mode stream --input 0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Core transform
# ---------------------------------------------------------------------------

def apply_lab_clahe(
    frame: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: int = 8,
) -> np.ndarray:
    """
    Apply CLAHE on the L-channel of a LAB-converted frame.

    Parameters
    ----------
    frame : np.ndarray
        BGR image (uint8, H × W × 3).
    clip_limit : float
        CLAHE contrast clip limit.  Higher = more aggressive equalisation;
        values above ~4 start introducing halos.  Default: 2.0.
    tile_grid_size : int
        Size N of the N×N tile grid for local histogram computation.
        Larger tiles → more global; smaller → more local.  Default: 8.

    Returns
    -------
    np.ndarray
        Shadow-normalised BGR frame (uint8, same shape as input).
    """
    lab   = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(int(tile_grid_size), int(tile_grid_size)),
    )
    l_eq = clahe.apply(l)

    lab_eq = cv2.merge([l_eq, a, b])
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)


# ---------------------------------------------------------------------------
# Mode implementations
# ---------------------------------------------------------------------------

def process_image(args: argparse.Namespace) -> None:
    img = cv2.imread(args.input)
    if img is None:
        sys.exit(f"[ERROR] Cannot load image: {args.input}")

    result = apply_lab_clahe(img, args.clip_limit, args.tile_grid_size)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), result)
        print(f"[preprocess] Saved: {out_path}")

    if args.show:
        h, w = img.shape[:2]
        # Side-by-side comparison
        sep    = np.full((h, 4, 3), 128, dtype=np.uint8)
        panel  = np.hstack([img, sep, result])
        label_y = h - 12
        cv2.putText(panel, "Original",    (10,       label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2)
        cv2.putText(panel, "LAB CLAHE",  (w + 14,   label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2)
        win = f"preprocess – {args.cam_id}  |  press any key to close"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.imshow(win, panel)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def process_video(args: argparse.Namespace) -> None:
    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open video: {args.input}")

    fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total        = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            sys.exit(f"[ERROR] Cannot open VideoWriter: {out_path}")

    win_name = f"preprocess – {args.cam_id}  |  Q to stop"
    if args.show:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    frame_no = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        result = apply_lab_clahe(frame, args.clip_limit, args.tile_grid_size)
        frame_no += 1

        if writer:
            writer.write(result)

        pct = int(frame_no / max(total, 1) * 100)
        print(f"\r  [{pct:3d}%] frame {frame_no}/{total}", end="", flush=True)

        if args.show:
            cv2.imshow(win_name, result)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    print()
    cap.release()
    if writer:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()
    if args.output:
        print(f"[preprocess] Saved: {args.output}")
    print(f"[preprocess] Processed {frame_no} frames.")


def process_stream(args: argparse.Namespace) -> None:
    cam_index = int(args.input) if str(args.input).isdigit() else args.input
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open camera: {cam_index}")

    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    win_name = f"preprocess LIVE – {args.cam_id}  |  Q to stop"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    print(f"[preprocess] Streaming from camera {cam_index}. Press Q to stop.")
    frame_no = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[preprocess] Lost camera feed.")
            break

        result = apply_lab_clahe(frame, args.clip_limit, args.tile_grid_size)
        frame_no += 1

        cv2.imshow(win_name, result)
        if writer:
            writer.write(result)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"[preprocess] Stream ended. Processed {frame_no} frames.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="LAB-space CLAHE preprocessing for shadow-robust person detection.")
    p.add_argument("--input",          required=True,
                   help="Image path, video path, or camera index (stream mode).")
    p.add_argument("--output",         default=None,
                   help="Output path (omit to skip saving).")
    p.add_argument("--mode",           choices=["image", "video", "stream"],
                   default="video",
                   help="Processing mode. Default: video.")
    p.add_argument("--clip_limit",     type=float, default=2.0,
                   help="CLAHE clip limit (higher = more contrast). Default: 2.0.")
    p.add_argument("--tile_grid_size", type=int,   default=8,
                   help="CLAHE tile grid N (NxN). Default: 8.")
    p.add_argument("--show",           action="store_true",
                   help="Display output in real time.")
    p.add_argument("--cam_id",         default="cam01",
                   help="Camera ID (used for window titles).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    dispatch = {"image": process_image, "video": process_video,
                "stream": process_stream}
    dispatch[args.mode](args)


if __name__ == "__main__":
    main()
