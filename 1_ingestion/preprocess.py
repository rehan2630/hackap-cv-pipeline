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
  • clip amplification at clipLimit=2.5 to suppress noise amplification in
    already-uniform regions (the key CLAHE advantage over global HE).
  • preserve chrominance so HSV/colour-based detection still works downstream.

The result is a frame where shadow-darkened and over-lit regions are both
pulled toward a consistent mid-range luminance, dramatically improving
person-detection recall across the whole ground plane.

Public API
----------
  enhance_frame(frame)   → shadow-normalised BGR frame
  FrameLoader(source)    → iterator of (frame_idx, timestamp_sec, enhanced_frame)

Usage
-----
  # Iterate a local archive
  for idx, ts, frame in FrameLoader("data/videos/simulated.mp4"):
      cv2.imshow("preview", frame)

  # Iterate a live webcam (index) or RTSP stream
  for idx, ts, frame in FrameLoader(0):               # webcam index
      ...
  for idx, ts, frame in FrameLoader("rtsp://..."):    # RTSP URL
      ...

  # CLI convenience
  python 1_ingestion/preprocess.py --input data/videos/sim.mp4 --show
  python 1_ingestion/preprocess.py --input 0 --mode stream
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Generator, Union

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Core enhancement function
# ---------------------------------------------------------------------------

def enhance_frame(frame: np.ndarray) -> np.ndarray:
    """
    Convert BGR → LAB, apply CLAHE on L-channel, convert back to BGR.

    Uses clipLimit=2.5 and tileGridSize=(8, 8) to normalise harsh ground-plane
    shadows without introducing colour artefacts.

    Parameters
    ----------
    frame : np.ndarray
        Input BGR image (uint8, H × W × 3).

    Returns
    -------
    np.ndarray
        Shadow-normalised BGR frame (uint8, same shape as input).
    """
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)

    lab_eq = cv2.merge([l_eq, a, b])
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)


# ---------------------------------------------------------------------------
# FrameLoader
# ---------------------------------------------------------------------------

# Type alias: source can be a file path (str/Path) or a camera index (int)
Source = Union[str, Path, int]


class FrameLoader:
    """
    Unified frame iterator that yields (frame_idx, timestamp_sec, enhanced_frame)
    from either a local .mp4 archive or a live webcam / RTSP URL.

    Parameters
    ----------
    source : str | Path | int
        • str/Path ending in a video extension → **archive mode** (local .mp4,
          .avi, etc.); timestamp_sec is derived from the stream's PTS.
        • str starting with "rtsp://" or "http://" → **live mode** (RTSP/HTTP
          stream); timestamp_sec is wall-clock time.
        • int → **live mode** (webcam device index); timestamp_sec is
          wall-clock time.

    Examples
    --------
    >>> for idx, ts, frame in FrameLoader("data/videos/sim.mp4"):
    ...     process(frame)

    >>> for idx, ts, frame in FrameLoader(0):          # webcam
    ...     display(frame)

    >>> for idx, ts, frame in FrameLoader("rtsp://192.168.1.10/stream"):
    ...     detect(frame)
    """

    _VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".ts", ".flv"}

    def __init__(self, source: Source) -> None:
        self.source = source
        self._is_archive = self._detect_archive(source)
        self._cap: cv2.VideoCapture | None = None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_archive(source: Source) -> bool:
        """Return True if source looks like a local video file."""
        if isinstance(source, int):
            return False
        s = str(source)
        if s.startswith("rtsp://") or s.startswith("http://") or s.startswith("https://"):
            return False
        return Path(s).suffix.lower() in FrameLoader._VIDEO_EXTS

    def _open(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(
            str(self.source) if not isinstance(self.source, int) else self.source
        )
        if not cap.isOpened():
            raise IOError(f"[FrameLoader] Cannot open source: {self.source!r}")
        return cap

    # ------------------------------------------------------------------
    # Iteration
    # ------------------------------------------------------------------

    def __iter__(self) -> Generator[tuple[int, float, np.ndarray], None, None]:
        cap = self._open()
        self._cap = cap

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_idx = 0
        t0_wall = time.time()

        try:
            while True:
                ret, raw = cap.read()
                if not ret:
                    break

                # Timestamp
                if self._is_archive:
                    # Use stream position in milliseconds → seconds
                    ts_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                    timestamp_sec = ts_ms / 1000.0 if ts_ms > 0 else frame_idx / fps
                else:
                    # Wall-clock elapsed time for live sources
                    timestamp_sec = time.time() - t0_wall

                enhanced = enhance_frame(raw)
                yield frame_idx, timestamp_sec, enhanced
                frame_idx += 1
        finally:
            cap.release()
            self._cap = None

    def __repr__(self) -> str:
        mode = "archive" if self._is_archive else "live"
        return f"FrameLoader(source={self.source!r}, mode={mode})"

    # Convenience properties (only valid while iterating)
    @property
    def fps(self) -> float:
        return self._cap.get(cv2.CAP_PROP_FPS) if self._cap else 0.0

    @property
    def total_frames(self) -> int:
        """Total frames (archive mode only; -1 for live)."""
        if self._cap and self._is_archive:
            return int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return -1


# ---------------------------------------------------------------------------
# CLI convenience wrapper
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="LAB-CLAHE shadow-robust preprocessing (archive or live stream).")
    p.add_argument("--input",   required=True,
                   help="Video path, RTSP URL, or camera index.")
    p.add_argument("--output",  default=None,
                   help="Output .mp4 path (omit to skip saving).")
    p.add_argument("--mode",    choices=["video", "stream"], default="video",
                   help="'video' for archive, 'stream' for live. Default: video.")
    p.add_argument("--show",    action="store_true",
                   help="Display enhanced frames in real time.")
    p.add_argument("--cam_id",  default="cam01",
                   help="Camera ID label for window titles.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Resolve source: integer camera index or path/URL string
    source: Source = int(args.input) if args.input.isdigit() else args.input

    loader = FrameLoader(source)
    print(f"[preprocess] {loader}")

    writer: cv2.VideoWriter | None = None
    win_name = f"preprocess – {args.cam_id}  |  Q to stop"

    if args.show:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    for idx, ts, frame in loader:
        # Lazy VideoWriter init (needs frame dimensions)
        if args.output and writer is None:
            h, w = frame.shape[:2]
            fps_out = 25.0  # fallback; FrameLoader.fps only valid mid-iteration
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(out_path), fourcc, fps_out, (w, h))

        if writer:
            writer.write(frame)

        if idx % 50 == 0:
            print(f"\r  frame {idx:>6}  ts={ts:7.2f}s", end="", flush=True)

        if args.show:
            cv2.imshow(win_name, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    print()
    if writer:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()
    if args.output:
        print(f"[preprocess] Saved: {args.output}")


if __name__ == "__main__":
    main()
