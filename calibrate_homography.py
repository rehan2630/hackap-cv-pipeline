"""
calibrate_homography.py – Interactive GUI to calibrate a homography between a
CCTV frame and a top-down floor plan (or metric coordinate pairs).

Workflow
--------
1. User clicks 4 floor-corner points on the CCTV frame window.
2. User clicks 4 matching points on the floorplan window  *or*  provides
   ``--metric_coords`` and the destination points are computed automatically.
3. ``cv2.findHomography`` (RANSAC) is used to compute the mapping.
4. Matrix is saved as ``<output_dir>/homography_<cam_id>.npy``; a JSON
   sidecar with metadata and reprojection error is also written.
5. A preview (warped CCTV frame beside floorplan / blank canvas) is shown.
"""

import argparse
import json
import pathlib
import sys
from datetime import datetime, timezone

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CANVAS_W   = 1000   # pixels – metric-coordinate canvas width
CANVAS_H   = 800    # pixels – metric-coordinate canvas height
PX_PER_M   = 100    # pixels per metre on the metric canvas

POINT_COLORS = [
    (0,   0,   255),   # red
    (0,   255,   0),   # green
    (255,  0,   0),    # blue
    (0,   200, 200),   # yellow-ish
]

WIN_CCTV      = "CCTV Frame – click 4 floor corners  (r=reset  q=quit)"
WIN_FLOORPLAN = "Floorplan – click 4 matching corners  (r=reset  q=quit)"


# ---------------------------------------------------------------------------
# State shared with mouse callbacks
# ---------------------------------------------------------------------------

class PointCollector:
    """Accumulates up to 4 mouse-clicked points and redraws the display image."""

    def __init__(self, base_image: np.ndarray, window_name: str) -> None:
        self.base    = base_image.copy()
        self.display = base_image.copy()
        self.name    = window_name
        self.points: list[tuple[int, int]] = []

    # -- mouse callback --
    def callback(self, event: int, x: int, y: int, _flags: int, _param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(self.points) < 4:
            self.points.append((x, y))
            self._redraw()

    def reset(self) -> None:
        self.points = []
        self.display = self.base.copy()
        cv2.imshow(self.name, self.display)

    def _redraw(self) -> None:
        self.display = self.base.copy()
        for i, (px, py) in enumerate(self.points):
            color = POINT_COLORS[i]
            cv2.circle(self.display, (px, py), 7, color, -1)
            cv2.circle(self.display, (px, py), 9, (255, 255, 255), 2)
            cv2.putText(
                self.display,
                str(i + 1),
                (px + 11, py - 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                color,
                2,
                cv2.LINE_AA,
            )
        cv2.imshow(self.name, self.display)

    @property
    def done(self) -> bool:
        return len(self.points) == 4

    def as_numpy(self) -> np.ndarray:
        return np.array(self.points, dtype=np.float32)


# ---------------------------------------------------------------------------
# Metric-coordinate → pixel helpers
# ---------------------------------------------------------------------------

def parse_metric_coords(raw: str) -> np.ndarray:
    """
    Parse a string like ``"0,0 5,0 5,8 0,8"`` into a (4,2) float32 array
    of pixel coordinates on the metric canvas.

    Raises ValueError for bad input.
    """
    pairs = raw.strip().split()
    if len(pairs) != 4:
        raise ValueError(
            f"--metric_coords expects exactly 4 x,y pairs; got {len(pairs)}"
        )

    pixel_pts = []
    for p in pairs:
        parts = p.split(",")
        if len(parts) != 2:
            raise ValueError(f"Bad coordinate pair: '{p}'  (expected x,y)")
        mx, my = float(parts[0]), float(parts[1])
        pixel_pts.append([mx * PX_PER_M, my * PX_PER_M])

    return np.array(pixel_pts, dtype=np.float32)


# ---------------------------------------------------------------------------
# Reprojection error
# ---------------------------------------------------------------------------

def reprojection_error(H: np.ndarray, src: np.ndarray, dst: np.ndarray) -> float:
    """
    Mean Euclidean distance between H-transformed *src* points and *dst* points.
    """
    src_h    = np.hstack([src, np.ones((4, 1), dtype=np.float64)])
    mapped_h = (H @ src_h.T).T
    mapped   = mapped_h[:, :2] / mapped_h[:, 2:3]
    error    = float(np.mean(np.linalg.norm(mapped - dst.astype(np.float64), axis=1)))
    return error


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    # --- Load CCTV frame ---
    cctv_frame = cv2.imread(str(args.frame))
    if cctv_frame is None:
        sys.exit(f"[calibrate] ERROR: Cannot load frame: {args.frame}")

    # --- Load or build floorplan image ---
    if args.floorplan:
        fp_path   = pathlib.Path(args.floorplan)
        floorplan = cv2.imread(str(fp_path))
        if floorplan is None:
            sys.exit(f"[calibrate] ERROR: Cannot load floorplan: {fp_path}")
        use_metric_canvas = False
    else:
        floorplan         = np.ones((CANVAS_H, CANVAS_W, 3), dtype=np.uint8) * 220
        use_metric_canvas = True

    # --- Destination points from metric coords (if provided) ---
    dst_auto: np.ndarray | None = None
    if args.metric_coords:
        try:
            dst_auto = parse_metric_coords(args.metric_coords)
        except ValueError as exc:
            sys.exit(f"[calibrate] ERROR: {exc}")

    # -----------------------------------------------------------------------
    # Window: CCTV frame
    # -----------------------------------------------------------------------
    cv2.namedWindow(WIN_CCTV, cv2.WINDOW_NORMAL)
    cctv_collector = PointCollector(cctv_frame, WIN_CCTV)
    cv2.setMouseCallback(WIN_CCTV, cctv_collector.callback)
    cv2.imshow(WIN_CCTV, cctv_frame)

    # -----------------------------------------------------------------------
    # Window: floorplan (only if no auto dst)
    # -----------------------------------------------------------------------
    fp_collector: PointCollector | None = None
    if dst_auto is None:
        cv2.namedWindow(WIN_FLOORPLAN, cv2.WINDOW_NORMAL)
        fp_collector = PointCollector(floorplan, WIN_FLOORPLAN)
        cv2.setMouseCallback(WIN_FLOORPLAN, fp_collector.callback)
        cv2.imshow(WIN_FLOORPLAN, floorplan)

    print(f"[calibrate] Click 4 floor corners in '{WIN_CCTV}'.")
    if fp_collector:
        print(f"[calibrate] Click 4 matching corners in '{WIN_FLOORPLAN}'.")
    elif dst_auto is not None:
        print(f"[calibrate] Destination points taken from --metric_coords.")

    # -----------------------------------------------------------------------
    # Event loop
    # -----------------------------------------------------------------------
    while True:
        key = cv2.waitKey(30) & 0xFF

        if key == ord("q"):
            print("[calibrate] Quit — nothing saved.")
            cv2.destroyAllWindows()
            return

        if key == ord("r"):
            cctv_collector.reset()
            if fp_collector:
                fp_collector.reset()

        # Check whether we have all points
        src_done = cctv_collector.done
        dst_done = (fp_collector is not None and fp_collector.done) or (dst_auto is not None)

        if src_done and dst_done:
            break

    # -----------------------------------------------------------------------
    # Compute homography
    # -----------------------------------------------------------------------
    src_pts = cctv_collector.as_numpy()
    dst_pts = fp_collector.as_numpy() if fp_collector is not None else dst_auto

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    if H is None:
        sys.exit("[calibrate] ERROR: findHomography failed – points may be colinear.")

    err = reprojection_error(H, src_pts, dst_pts)

    # -----------------------------------------------------------------------
    # Save .npy and .json
    # -----------------------------------------------------------------------
    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    npy_path  = out_dir / f"homography_{args.cam_id}.npy"
    json_path = out_dir / f"homography_{args.cam_id}.json"

    np.save(str(npy_path), H)

    meta = {
        "cam_id":             args.cam_id,
        "src_points":         src_pts.tolist(),
        "dst_points":         dst_pts.tolist(),
        "reprojection_error": err,
        "timestamp":          datetime.now(timezone.utc).isoformat(),
    }
    json_path.write_text(json.dumps(meta, indent=2))

    print(f"[calibrate] Homography saved to {npy_path}")
    print(f"[calibrate] JSON sidecar saved to {json_path}")
    print(f"[calibrate] Reprojection error: {err:.4f} px")

    # -----------------------------------------------------------------------
    # Preview: warped CCTV frame beside floorplan
    # -----------------------------------------------------------------------
    fp_h, fp_w = floorplan.shape[:2]
    warped      = cv2.warpPerspective(cctv_frame, H, (fp_w, fp_h))

    # Resize cctv side to match floorplan height for side-by-side display
    cctv_h, cctv_w = cctv_frame.shape[:2]
    scale          = fp_h / cctv_h
    cctv_thumb     = cv2.resize(cctv_frame, (int(cctv_w * scale), fp_h))

    preview = np.hstack([cctv_thumb, warped, floorplan])
    win_prev = "Preview: Original | Warped | Floorplan  (press any key to close & save)"
    cv2.namedWindow(win_prev, cv2.WINDOW_NORMAL)
    cv2.imshow(win_prev, preview)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactively calibrate a CCTV-to-floorplan homography."
    )
    parser.add_argument("--frame",         required=True,
                        help="Path to a CCTV image or video frame.")
    parser.add_argument("--floorplan",     default=None,
                        help="Path to floorplan PNG (optional).")
    parser.add_argument("--cam_id",        default="cam01",
                        help="Camera identifier string.")
    parser.add_argument("--output_dir",    default="data/",
                        help="Directory to save .npy and .json files.")
    parser.add_argument("--metric_coords", default=None,
                        help='4 space-separated x,y pairs in metres, e.g. "0,0 5,0 5,8 0,8".')
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
