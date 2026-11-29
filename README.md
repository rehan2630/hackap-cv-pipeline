# HackAP CV Pipeline 🎥

A computer vision pipeline for crowd density estimation from CCTV footage, built for **HackAP Problem 5**.

---

## 📁 Repository Structure

```
hackap-cv-pipeline/
├── simulate.py               # Replicate HackAP test conditions (skew + shadows + FPS decimation)
├── calibrate_homography.py   # Interactive GUI to calibrate CCTV → floor-plan homography
├── preprocess.py             # LAB-space CLAHE shadow-robust preprocessing
├── requirements.txt
│
├── src/
│   ├── detection/            # Person detection modules
│   ├── tracking/             # Multi-object tracking
│   └── density/              # Crowd density estimation
│
├── data/
│   ├── videos/               # Raw & simulated CCTV videos
│   ├── frames/               # Extracted frames
│   └── homographies/         # Saved homography .npy files
│
├── models/                   # Pre-trained model weights
├── configs/                  # YAML/JSON configuration files
├── notebooks/                # Jupyter notebooks for exploration
└── tests/                    # Unit tests
```

---

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# 1. Simulate HackAP test conditions on a clean video
python simulate.py --input data/videos/clean.mp4 --output data/videos/simulated.mp4 --cam_id cam01

# 2. Calibrate homography (click 4 floor corners in each window)
python calibrate_homography.py --frame data/frames/frame_000.jpg --floorplan configs/floorplan.png --cam_id cam01
# → saves data/homography_cam01.npy

# 3. Preprocess video with shadow-robust CLAHE
python preprocess.py --input data/videos/simulated.mp4 --output data/videos/preprocessed.mp4 --mode video --show
```

---

## 🛠️ Scripts

### `simulate.py`
Replicates **HackAP Problem 5** test conditions:
- **Projective perspective skew** via `cv2.warpPerspective` (seeded, configurable `--skew_strength`)
- **Synthetic uneven ground shadows** — 2–4 sinusoidally drifting ellipses applied on the LAB L-channel
- **3–8 FPS frame decimation** — variable-rate sampling to simulate low-FPS CCTV streams

### `calibrate_homography.py`
Interactive OpenCV GUI for camera calibration:
- Click 4 floor corners on the CCTV frame
- Click 4 matching corners on a top-down floorplan (or enter metric coordinates with `--metric_coords`)
- Exports `data/homography_<cam_id>.npy` + JSON sidecar with reprojection error

### `preprocess.py`
Shadow-robust frame preprocessing:
- Converts BGR → LAB, applies CLAHE **only on the L-channel**, converts back
- Equalizes uneven illumination without distorting colour-based detection features
- Supports `image`, `video`, and `stream` (live camera) modes

---

## 📦 Requirements

- Python 3.8+
- OpenCV 4.8+
- NumPy 1.24+

```bash
pip install -r requirements.txt
```

---

## 👤 Author

**rehan2630** — HackAP 2026
