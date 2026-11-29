#!/usr/bin/env python3
"""
query_engine.py – RAG query engine for Campus Vision.

• aggregate_metrics(db_path)  – groups detections into 10-s windows and
  writes / updates zone_metrics.
• ask_campus_ai(user_question, db_path) – two-step LLM pipeline:
      1. Schema-aware SQL generation  (Ollama qwen2.5:7b)
      2. Row summarisation with evidence citations
"""

import json
import os
import sqlite3
from typing import Any

import requests

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB = os.path.join(_HERE, "..", "data", "campus_vision.db")
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:7b"

# Zone physical parameters (duplicated from shared_db so this module is
# self-contained; in production these would live in a config table).
ZONE_CONFIG = {
    "Intersection_A":  {"area_m2": 120.0, "length_m": 15.0},
    "Corridor_North":  {"area_m2":  60.0, "length_m": 25.0},
    "Dining_Hall":     {"area_m2": 200.0, "length_m": 20.0},
}
DEFAULT_AREA = 100.0
DEFAULT_LENGTH = 15.0

# ---------------------------------------------------------------------------
# SQLite schema text (fed verbatim to the LLM)
# ---------------------------------------------------------------------------
SCHEMA_TEXT = """\
TABLE detections (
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

TABLE zone_metrics (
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


# ===================================================================
# 1.  aggregate_metrics
# ===================================================================
def aggregate_metrics(db_path: str = DEFAULT_DB) -> int:
    """
    Read every row in `detections`, bucket by (zone_id, 10-s window),
    compute density and delay, then INSERT into zone_metrics.

    Returns the number of metric rows written.
    """
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    rows = conn.execute(
        """SELECT camera_id, timestamp_sec, speed_mps, zone_id, crop_path
           FROM detections ORDER BY zone_id, timestamp_sec"""
    ).fetchall()

    # Bucket: (zone_id, window_start) → list[row]
    buckets: dict[tuple[str, int], list] = {}
    for r in rows:
        ws = int(r["timestamp_sec"] // 10) * 10
        buckets.setdefault((r["zone_id"], ws), []).append(r)

    # Clear old computed metrics so we don't duplicate
    conn.execute("DELETE FROM zone_metrics")

    inserted = 0
    for (zone_id, w_start), items in sorted(buckets.items()):
        cfg = ZONE_CONFIG.get(zone_id, {})
        area = cfg.get("area_m2", DEFAULT_AREA)
        length = cfg.get("length_m", DEFAULT_LENGTH)

        headcount = len(items)
        density = round(headcount / area, 6)
        avg_speed = round(
            sum(r["speed_mps"] for r in items) / headcount, 3
        )
        avg_delay = round(
            max(0.0, (length / max(avg_speed, 0.2)) - (length / 1.3)), 2
        )

        conn.execute(
            """INSERT INTO zone_metrics
               (camera_id, window_start_sec, window_end_sec, zone_id,
                zone_area_m2, headcount, density_ppm2, avg_speed_mps,
                avg_delay_sec, sample_crop_path)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                items[0]["camera_id"],
                float(w_start),
                float(w_start + 10),
                zone_id,
                area,
                headcount,
                density,
                avg_speed,
                avg_delay,
                items[0]["crop_path"],
            ),
        )
        inserted += 1

    conn.commit()
    conn.close()
    return inserted


# ===================================================================
# 2.  Ollama helper
# ===================================================================
def _ollama_generate(prompt: str, temperature: float = 0.1) -> str:
    """Call the local Ollama generate endpoint and return the full response."""
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature},
    }
    resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json().get("response", "").strip()


# ===================================================================
# 3.  ask_campus_ai
# ===================================================================
def ask_campus_ai(
    user_question: str,
    db_path: str = DEFAULT_DB,
) -> dict[str, Any]:
    """
    Two-step RAG pipeline:
      Step 1 – LLM writes a read-only SQL SELECT from the schema.
      Step 2 – Execute the SQL; if rows exist, ask LLM to summarise.

    Returns:
        {
            "answer": str,
            "sql":    str,
            "evidence": [
                {
                    "camera_id":  str,
                    "timestamp":  float,
                    "zone_id":    str,
                    "crop_path":  str,
                    "bbox_json":  str
                }, ...
            ]
        }
    """

    # ---- Step 1: SQL generation ----------------------------------------
    sql_prompt = f"""\
You are an expert SQLite analyst. The database has the following schema:

{SCHEMA_TEXT}

The user asks: "{user_question}"

Output ONLY a single valid read-only SQL SELECT query that answers the
question. Do NOT include any explanation, markdown fences, or comments.
Only SELECT statements are allowed — no INSERT, UPDATE, DELETE, DROP, or
ALTER. If you need to limit results, use LIMIT 50.
"""
    raw_sql = _ollama_generate(sql_prompt, temperature=0.0)

    # Minimal sanitisation: strip markdown fences if the model added them
    sql = raw_sql.strip().strip("`").strip()
    if sql.lower().startswith("sql"):
        sql = sql[3:].strip()

    # Safety gate: reject anything that isn't a SELECT
    first_keyword = sql.split()[0].upper() if sql.split() else ""
    if first_keyword != "SELECT":
        return {
            "answer": "The model produced an unsafe or invalid query. "
                      "Only SELECT statements are permitted.",
            "sql": sql,
            "evidence": [],
        }

    # ---- Execute -------------------------------------------------------
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        cursor = conn.execute(sql)
        result_rows = [dict(r) for r in cursor.fetchall()]
    except sqlite3.Error as exc:
        conn.close()
        return {
            "answer": f"SQL execution error: {exc}",
            "sql": sql,
            "evidence": [],
        }
    finally:
        conn.close()

    # ---- No rows → deterministic reply, skip second LLM call -----------
    if not result_rows:
        return {
            "answer": "No verified visual evidence found in the indexed feeds.",
            "sql": sql,
            "evidence": [],
        }

    # ---- Step 2: Summarise rows ----------------------------------------
    # Truncate to avoid huge prompts
    rows_for_prompt = result_rows[:50]
    rows_text = json.dumps(rows_for_prompt, indent=2, default=str)

    summary_prompt = f"""\
You are a concise campus-safety analyst.  The user asked: "{user_question}"

The following rows were returned from the campus vision database:
{rows_text}

Summarise ONLY the information present in these rows in 2–3 concise
sentences.  Do NOT invent data that is not in the rows.  Mention specific
camera IDs, zones, timestamps, and counts where relevant.
"""
    summary = _ollama_generate(summary_prompt, temperature=0.3)

    # ---- Build evidence citations --------------------------------------
    evidence = []
    for row in result_rows:
        citation: dict[str, Any] = {}
        citation["camera_id"]  = row.get("camera_id", None)
        citation["timestamp"]  = row.get("timestamp_sec",
                                         row.get("window_start_sec", None))
        citation["zone_id"]    = row.get("zone_id", None)
        citation["crop_path"]  = row.get("crop_path",
                                         row.get("sample_crop_path", None))
        citation["bbox_json"]  = row.get("bbox_json", None)
        evidence.append(citation)

    return {
        "answer": summary,
        "sql": sql,
        "evidence": evidence,
    }


# ===================================================================
# CLI smoke-test
# ===================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Campus Vision query engine")
    parser.add_argument(
        "--aggregate", action="store_true",
        help="Run aggregate_metrics and exit.",
    )
    parser.add_argument(
        "--ask", type=str, default=None,
        help='Natural-language question, e.g. "Where is the worst bottleneck?"',
    )
    parser.add_argument(
        "--db", type=str, default=DEFAULT_DB,
        help="Path to campus_vision.db",
    )
    args = parser.parse_args()

    if args.aggregate:
        n = aggregate_metrics(args.db)
        print(f"[query_engine] Wrote {n} zone_metrics windows.")

    if args.ask:
        result = ask_campus_ai(args.ask, args.db)
        print(json.dumps(result, indent=2, default=str))

    if not args.aggregate and not args.ask:
        parser.print_help()
