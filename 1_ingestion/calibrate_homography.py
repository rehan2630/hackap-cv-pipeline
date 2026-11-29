"""
1_ingestion/calibrate_homography.py
------------------------------------
Interactive OpenCV GUI for CCTV-to-floorplan homography calibration.

Workflow
--------
1. Opens the first frame of a video and data/floorplan.png side-by-side
   (or sequentially if the display is too narrow).
2. User clicks exactly 4 corresponding ground points on:
     • the camera view  (image pixels)
     • the floorplan    (X_meters, Y_meters at 100 px / m)
3. Computes H = cv2.getPerspectiveTransform(src, dst).
4. Draws a verification grid overlay on the warped frame.
5. Saves:
     • data/homography_<cam_id>.npy   – 3×3 float64 matrix
     • data/zones_<cam_id>.json       – zone polygon definitions

Usage
-----
python 1_ingestion/calibrate_homography.py \\
    --video   data/videos/cam01.mp4 \\
    --floorplan data/floorplan.png  \\
    --cam_id  cam01                  \\
    [--output_dir data/]             \\
    [--metric_coords "0,0 10,0 10,8 0,8"]
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

COLORS = [
    (0,   255,   0),   # green  – point 1
    (255,   0,   0),   # blue   – point 2
    (0,    0,  255),   # red    – point 3
    (0,  255, 255),    # yellow – point 4
]
FLOORPLAN_SCALE = 100   # pixels per metre on the synthetic canvas
CANVAS_W, CANVAS_H = 1200, 900


# ---------------------------------------------------------------------------
# Point collector (mouse callback)
# ---------------------------------------------------------------------------

class PointCollector:
    """Collects up to max_pts left-click points via an OpenCV mouse callback."""

    def __init__(self, window_name: str, max_pts: int = 4) -> None:
        self.window_name = window_name
        self.max_pts     = max_pts
        self.points: list[tuple[int, int]] = []

    def callback(self, event, x, y, flags, param) -> None:   # noqa: N803
        if event == cv2.EVENT_LBUTTONDOWN and len(self.points) < self.max_pts:
            self.points.append((x, y))

    def reset(self) -> None:
        self.points.clear()

    @property
    def done(self) -> bool:
        return len(self.points) >= self.max_pts


def draw_points(image: np.ndarray, points: list[tuple[int, int]],
                label_prefix: str = "") -> np.ndarray:
    """Return a copy of image with numbered circles for each point."""
    out = image.copy()
    for i, (x, y) in enumerate(points):
        color = COLORS[i % len(COLORS)]
        cv2.circle(out, (x, y), 10, color, -1)
        cv2.circle(out, (x, y), 12, (255, 255, 255), 2)
        cv2.putText(out, f"{label_prefix}{i + 1}", (x + 14, y + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
                    cv2.LINE_AA)
    n_remaining = 4 - len(points)
    hint = (f"Click point {len(points) + 1} / 4" if n_remaining > 0
            else "4 points collected – press SPACE to continue, R to reset")
    cv2.putText(out, hint, (10, out.shape[0] - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# Metric-coordinate → pixel helpers
# ---------------------------------------------------------------------------

def metric_string_to_pixels(metric_str: str) -> np.ndarray:
    """
    Parse "x0,y0 x1,y1 x2,y2 x3,y3" (metres) → pixel coords at FLOORPLAN_SCALE.
    """
    pairs = [p.split(",") for p in metric_str.strip().split()]
    if len(pairs) != 4:
        raise ValueError("--metric_coords must contain exactly 4 'x,y' pairs.")
    pts = []
    for x_m, y_m in pairs:
        pts.append([float(x_m) * FLOORPLAN_SCALE,
                    float(y_m) * FLOORPLAN_SCALE])
    return np.float32(pts)


def metric_string_to_meters(metric_str: str) -> list[list[float]]:
    pairs = [p.split(",") for p in metric_str.strip().split()]
    return [[float(x), float(y)] for x, y in pairs]


# ---------------------------------------------------------------------------
# Verification grid
# ---------------------------------------------------------------------------

def draw_verification_grid(
    warped: np.ndarray,
    floorplan: np.ndarray,
    grid_step_px: int = 100,
) -> np.ndarray:
    """Draw a regular grid on both the warped frame and the floorplan."""
    h_w, w_w = warped.shape[:2]
    h_f, w_f = floorplan.shape[:2]

    out_w = warped.copy()
    out_f = floorplan.copy()

    # Vertical lines
    for x in range(0, max(w_w, w_f), grid_step_px):
        if x < w_w:
            cv2.line(out_w, (x, 0), (x, h_w), (0, 200, 0), 1)
        if x < w_f:
            cv2.line(out_f, (x, 0), (x, h_f), (0, 200, 0), 1)
    # Horizontal lines
    for y in range(0, max(h_w, h_f), grid_step_px):
        if y < h_w:
            cv2.line(out_w, (0, y), (w_w, y), (0, 200, 0), 1)
        if y < h_f:
            cv2.line(out_f, (0, y), (w_f, y), (0, 200, 0), 1)

    cv2.putText(out_w, "Warped (verify grid)",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 255), 2)
    cv2.putText(out_f, "Floorplan (verify grid)",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 255), 2)
    return np.hstack([out_w, out_f])


# ---------------------------------------------------------------------------
# Default zone polygons
# ---------------------------------------------------------------------------

def build_default_zones(cam_id: str) -> list[dict]:
    """
    Return a minimal zone-polygon template.  Coordinates are in metres and
    should be edited to match the actual floor layout.
    """
    return [
        {
            "zone_id": "zone_A",
            "cam_id":  cam_id,
            "label":   "Entrance",
            "polygon_meters": [[0, 0], [5, 0], [5, 4], [0, 4]],
        },
        {
            "zone_id": "zone_B",
            "cam_id":  cam_id,
            "label":   "Main Floor",
            "polygon_meters": [[5, 0], [10, 0], [10, 8], [5, 8]],
        },
    ]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Calibrate CCTV → floorplan homography interactively.")
    p.add_argument("--video",          required=True,
                   help="Path to CCTV video (first frame is used)")
    p.add_argument("--floorplan",      default=None,
                   help="Path to top-down floorplan PNG (optional)")
    p.add_argument("--cam_id",         default="cam01")
    p.add_argument("--output_dir",     default="data",
                   help="Directory to save .npy and .json files")
    p.add_argument("--metric_coords",  default=None,
                   help='4 floorplan points in metres: "x0,y0 x1,y1 x2,y2 x3,y3"')
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # ── Load first frame ────────────────────────────────────────────────────
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open video: {args.video}")
    ret, cctv_frame = cap.read()
    cap.release()
    if not ret:
        sys.exit("[ERROR] Could not read first frame from video.")

    h_cc, w_cc = cctv_frame.shape[:2]

    # ── Floorplan canvas ────────────────────────────────────────────────────
    if args.floorplan and Path(args.floorplan).exists():
        floorplan_img = cv2.imread(args.floorplan)
        if floorplan_img is None:
            sys.exit(f"[ERROR] Cannot load floorplan: {args.floorplan}")
    else:
        # Blank white canvas
        floorplan_img = np.ones((CANVAS_H, CANVAS_W, 3), dtype=np.uint8) * 245
        cv2.putText(floorplan_img, "Floorplan canvas (100 px = 1 m)",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (100, 100, 100), 2)

    # ── Step 1: Collect CCTV points ─────────────────────────────────────────
    WIN_CAM = "CCTV Frame  –  click 4 floor corners  (R=reset, Q=quit)"
    cv2.namedWindow(WIN_CAM, cv2.WINDOW_NORMAL)
    collector_cam = PointCollector(WIN_CAM)
    cv2.setMouseCallback(WIN_CAM, collector_cam.callback)

    print("[calibrate] Step 1: click 4 floor corners on the CCTV frame.")
    while True:
        display = draw_points(cctv_frame, collector_cam.points, "C")
        cv2.imshow(WIN_CAM, display)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("r"):
            collector_cam.reset()
        elif key == ord("q"):
            cv2.destroyAllWindows()
            sys.exit("[calibrate] Aborted by user.")
        elif key == ord(" ") and collector_cam.done:
            break
        elif collector_cam.done:
            # Auto-advance after a short pause
            cv2.waitKey(500)
            break

    cv2.destroyWindow(WIN_CAM)
    src_pts = np.float32(collector_cam.points)

    # ── Step 2: Collect floorplan points (or parse --metric_coords) ─────────
    if args.metric_coords:
        dst_pts = metric_string_to_pixels(args.metric_coords)
        dst_meters = metric_string_to_meters(args.metric_coords)
        print(f"[calibrate] Using metric_coords: {dst_meters}")
    else:
        WIN_FP = "Floorplan  –  click 4 matching corners  (R=reset, Q=quit)"
        cv2.namedWindow(WIN_FP, cv2.WINDOW_NORMAL)
        collector_fp = PointCollector(WIN_FP)
        cv2.setMouseCallback(WIN_FP, collector_fp.callback)

        print("[calibrate] Step 2: click 4 matching corners on the floorplan.")
        while True:
            display = draw_points(floorplan_img, collector_fp.points, "F")
            cv2.imshow(WIN_FP, display)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("r"):
                collector_fp.reset()
            elif key == ord("q"):
                cv2.destroyAllWindows()
                sys.exit("[calibrate] Aborted by user.")
            elif key == ord(" ") and collector_fp.done:
                break
            elif collector_fp.done:
                cv2.waitKey(500)
                break

        cv2.destroyWindow(WIN_FP)
        dst_pts = np.float32(collector_fp.points)
        dst_meters = [[float(x) / FLOORPLAN_SCALE, float(y) / FLOORPLAN_SCALE]
                      for x, y in collector_fp.points]

    # ── Compute homography ───────────────────────────────────────────────────
    H = cv2.getPerspectiveTransform(src_pts, dst_pts)

    # Reprojection error
    src_h = np.hstack([src_pts, np.ones((4, 1), dtype=np.float32)])
    proj  = (H @ src_h.T).T
    proj  = proj[:, :2] / proj[:, 2:3]
    reproj_err = float(np.mean(np.linalg.norm(proj - dst_pts, axis=1)))

    print(f"[calibrate] Homography computed. Reprojection error: {reproj_err:.3f} px")

    # ── Verification grid preview ────────────────────────────────────────────
    h_fp, w_fp = floorplan_img.shape[:2]
    warped = cv2.warpPerspective(cctv_frame, H, (w_fp, h_fp))
    preview = draw_verification_grid(warped, floorplan_img)

    WIN_PREV = "Verification  –  press any key to save and close"
    cv2.namedWindow(WIN_PREV, cv2.WINDOW_NORMAL)
    cv2.imshow(WIN_PREV, preview)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # ── Save outputs ─────────────────────────────────────────────────────────
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    npy_path  = out_dir / f"homography_{args.cam_id}.npy"
    json_path = out_dir / f"zones_{args.cam_id}.json"

    np.save(str(npy_path), H)

    zones = build_default_zones(args.cam_id)
    sidecar = {
        "cam_id":           args.cam_id,
        "timestamp":        datetime.now(timezone.utc).isoformat(),
        "src_points_px":    [[int(x), int(y)] for x, y in src_pts.tolist()],
        "dst_points_px":    [[int(x), int(y)] for x, y in dst_pts.tolist()],
        "dst_points_meters": dst_meters,
        "reprojection_error_px": reproj_err,
        "floorplan_scale_px_per_m": FLOORPLAN_SCALE,
        "zones":            zones,
    }
    with open(json_path, "w") as f:
        json.dump(sidecar, f, indent=2)

    print(f"[calibrate] Saved: {npy_path}")
    print(f"[calibrate] Saved: {json_path}")
    print(f"[calibrate] H =\n{H}")


if __name__ == "__main__":
    main()
