#!/usr/bin/env python3
"""
shared_db.py – Initializes data/campus_vision.db with the detections and
zone_metrics tables.  Pass --seed to populate 60 realistic sample rows and
generate placeholder crop JPEGs in data/crops/.
"""

import argparse
import json
import os
import random
import sqlite3
import struct

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "campus_vision.db")
CROP_DIR = os.path.join(DATA_DIR, "crops")

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
CREATE_DETECTIONS = """
CREATE TABLE IF NOT EXISTS detections (
    id            INTEGER PRIMARY KEY,
    camera_id     TEXT,
    timestamp_sec REAL,
    track_id      INTEGER,
    floor_x       REAL,
    floor_y       REAL,
    speed_mps     REAL,
    zone_id       TEXT,
    is_occluded   INTEGER,
    bbox_json     TEXT,
    crop_path     TEXT
);
"""

CREATE_ZONE_METRICS = """
CREATE TABLE IF NOT EXISTS zone_metrics (
    id               INTEGER PRIMARY KEY,
    camera_id        TEXT,
    window_start_sec REAL,
    window_end_sec   REAL,
    zone_id          TEXT,
    zone_area_m2     REAL,
    headcount        INTEGER,
    density_ppm2     REAL,
    avg_speed_mps    REAL,
    avg_delay_sec    REAL,
    sample_crop_path TEXT
);
"""


def init_db(db_path: str = DB_PATH) -> sqlite3.Connection:
    """Create the database (and parent dirs) and return an open connection."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(CREATE_DETECTIONS)
    conn.execute(CREATE_ZONE_METRICS)
    conn.commit()
    return conn


# ---------------------------------------------------------------------------
# Minimal valid JPEG placeholder (single white pixel, ~283 bytes)
# ---------------------------------------------------------------------------
def _make_placeholder_jpeg(path: str) -> None:
    """Write a tiny valid JPEG file so downstream code can open it."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Minimal JFIF: SOI, APP0, DQT, SOF0, DHT(DC), DHT(AC), SOS, data, EOI
    # Encodes a 1×1 white pixel.
    jpeg_bytes = bytes([
        0xFF, 0xD8,                                      # SOI
        0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46,  # APP0 JFIF
        0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00, 0x01,
        0x00, 0x00,
        # DQT
        0xFF, 0xDB, 0x00, 0x43, 0x00,
        *([0x01] * 64),
        # SOF0  (baseline, 1×1, 1 component)
        0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x01, 0x00,
        0x01, 0x01, 0x01, 0x11, 0x00,
        # DHT – DC table 0
        0xFF, 0xC4, 0x00, 0x1F, 0x00,
        0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01,
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
        0x08, 0x09, 0x0A, 0x0B,
        # DHT – AC table 0
        0xFF, 0xC4, 0x00, 0xB5, 0x10,
        0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03,
        0x05, 0x05, 0x04, 0x04, 0x00, 0x00, 0x01, 0x7D,
        *([0x00] * 162),
        # SOS
        0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00,
        0x3F, 0x00, 0x7B, 0x40,
        # EOI
        0xFF, 0xD9,
    ])
    with open(path, "wb") as f:
        f.write(jpeg_bytes)


# ---------------------------------------------------------------------------
# Seed data
# ---------------------------------------------------------------------------
ZONE_CONFIG = {
    # zone_id:            (area_m2, zone_length_m, cameras)
    "Intersection_A":     (120.0, 15.0,  ["cam_intA_01", "cam_intA_02"]),
    "Corridor_North":     ( 60.0, 25.0,  ["cam_corN_01"]),
    "Dining_Hall":        (200.0, 20.0,  ["cam_dining_01", "cam_dining_02"]),
}

# Base timestamp: 12:00 PM in seconds since midnight
T_NOON = 12 * 3600  # 43200


def _rand_bbox():
    x1, y1 = random.randint(50, 400), random.randint(50, 400)
    return json.dumps({"x1": x1, "y1": y1,
                       "x2": x1 + random.randint(30, 100),
                       "y2": y1 + random.randint(60, 180)})


def seed_db(conn: sqlite3.Connection) -> None:
    """Insert 60 detection rows with a bottleneck near t = 3600 s (1:00 PM)."""
    random.seed(42)

    rows = []
    track_counter = 1

    for zone_id, (area, length, cameras) in ZONE_CONFIG.items():
        for i in range(20):  # 20 detections per zone → 60 total
            cam = random.choice(cameras)

            # Cluster ~40 % of rows around t = 3600 s (1:00 PM) to simulate
            # a bottleneck; the rest spread from 0–7200 s (12:00–2:00 PM).
            if i < 8:
                ts = 3600.0 + random.gauss(0, 30)   # tight cluster ±30 s
            else:
                ts = random.uniform(0, 7200)

            ts = round(max(0.0, ts), 2)

            # Speed: during the bottleneck cluster, slow down noticeably
            if 3550 <= ts <= 3650:
                speed = round(random.uniform(0.1, 0.4), 2)   # crawl
            else:
                speed = round(random.uniform(0.6, 1.5), 2)    # normal walk

            fx = round(random.uniform(0, length), 2)
            fy = round(random.uniform(0, area / length), 2)

            crop_name = f"{zone_id}_{cam}_t{int(ts)}_{track_counter}.jpg"
            crop_path = os.path.join(CROP_DIR, crop_name)
            _make_placeholder_jpeg(crop_path)

            rows.append((
                cam, ts, track_counter, fx, fy, speed, zone_id,
                random.choice([0, 0, 0, 1]),  # ~25 % occluded
                _rand_bbox(), crop_path,
            ))
            track_counter += 1

    conn.executemany(
        """INSERT INTO detections
           (camera_id, timestamp_sec, track_id, floor_x, floor_y,
            speed_mps, zone_id, is_occluded, bbox_json, crop_path)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        rows,
    )

    # ---- Pre-compute zone_metrics in 10-second windows ------------------
    cur = conn.execute(
        "SELECT DISTINCT zone_id FROM detections ORDER BY zone_id"
    )
    zones = [r[0] for r in cur.fetchall()]

    for zone_id in zones:
        area = ZONE_CONFIG[zone_id][0]
        length = ZONE_CONFIG[zone_id][1]

        cur = conn.execute(
            """SELECT camera_id, timestamp_sec, speed_mps, crop_path
               FROM detections WHERE zone_id = ? ORDER BY timestamp_sec""",
            (zone_id,),
        )
        det_rows = cur.fetchall()
        if not det_rows:
            continue

        # Bucket into 10-second windows
        buckets: dict[int, list] = {}
        for cam, ts, spd, cp in det_rows:
            bucket = int(ts // 10) * 10
            buckets.setdefault(bucket, []).append((cam, ts, spd, cp))

        for w_start in sorted(buckets):
            items = buckets[w_start]
            headcount = len(items)
            density = round(headcount / area, 6)
            avg_spd = round(sum(s for _, _, s, _ in items) / headcount, 3)
            avg_delay = round(
                max(0.0, (length / max(avg_spd, 0.2)) - (length / 1.3)), 2
            )
            sample_cam = items[0][0]
            sample_crop = items[0][3]

            conn.execute(
                """INSERT INTO zone_metrics
                   (camera_id, window_start_sec, window_end_sec, zone_id,
                    zone_area_m2, headcount, density_ppm2, avg_speed_mps,
                    avg_delay_sec, sample_crop_path)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (sample_cam, float(w_start), float(w_start + 10),
                 zone_id, area, headcount, density, avg_spd,
                 avg_delay, sample_crop),
            )

    conn.commit()
    det_count = conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
    met_count = conn.execute("SELECT COUNT(*) FROM zone_metrics").fetchone()[0]
    print(f"[shared_db] Seeded {det_count} detections, "
          f"{met_count} zone_metrics windows.")
    print(f"[shared_db] Placeholder crops written to {CROP_DIR}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Initialize campus_vision.db (and optionally seed data)."
    )
    parser.add_argument(
        "--seed", action="store_true",
        help="Populate 60 sample detections + zone_metrics + placeholder crops."
    )
    args = parser.parse_args()

    conn = init_db()
    print(f"[shared_db] Database ready at {DB_PATH}")

    if args.seed:
        seed_db(conn)

    conn.close()


if __name__ == "__main__":
    main()
