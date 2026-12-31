import os
import sqlite3
from datetime import datetime
import numpy as np

DB_PATH = os.environ.get("GRAINGRADE_DB") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "grains.db"
)
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)


def init_db():
    """Creates SQLite tables for grain profiles and batch inspection logs."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS grain_profiles (
            name TEXT PRIMARY KEY,
            count INTEGER,
            mean_length REAL,
            m2_length REAL,
            mean_width REAL,
            m2_width REAL,
            mean_area REAL,
            m2_area REAL,
            mean_lw_ratio REAL,
            mean_L REAL,
            mean_a REAL,
            mean_b REAL,
            updated_at TEXT
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS batch_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            grain_name TEXT,
            mode TEXT,
            total_grains INTEGER,
            whole_pct REAL,
            broken_pct REAL,
            chalky_pct REAL,
            discolored_pct REAL,
            foreign_pct REAL,
            adulterated INTEGER,
            photo_hash TEXT,
            created_at TEXT
        )
    """)
    # Columns added in the redesign; existing databases are upgraded in place.
    for table, column in (("grain_profiles", "base_type"), ("batch_logs", "verdict")):
        if column not in [r[1] for r in c.execute(f"PRAGMA table_info({table})")]:
            c.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT")
    conn.commit()
    conn.close()


def _welford_update_batch(old_count, old_mean, old_m2, values):
    """Incremental update of mean and M2 using Welford's algorithm."""
    count = old_count
    mean = old_mean
    m2 = old_m2
    for x in values:
        count += 1
        delta = x - mean
        mean += delta / count
        delta2 = x - mean
        m2 += delta * delta2
    return count, mean, m2


def register_or_update_profile(name, lengths, widths, areas, lw_ratios, ls, as_, bs, base_type="other"):
    """Registers a new pure grain profile or updates an existing one incrementally."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT * FROM grain_profiles WHERE name = ?", (name,))
    row = c.fetchone()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    n_new = len(lengths)
    if row is None:
        _, mean_l, m2_l = _welford_update_batch(0, 0.0, 0.0, lengths)
        _, mean_w, m2_w = _welford_update_batch(0, 0.0, 0.0, widths)
        count, mean_a_val, m2_a_val = _welford_update_batch(0, 0.0, 0.0, areas)
        mean_lw = float(np.mean(lw_ratios))
        mean_L = float(np.mean(ls))
        mean_a = float(np.mean(as_))
        mean_b = float(np.mean(bs))
    else:
        old_count = row[1]
        _, mean_l, m2_l = _welford_update_batch(old_count, row[2], row[3], lengths)
        _, mean_w, m2_w = _welford_update_batch(old_count, row[4], row[5], widths)
        count, mean_a_val, m2_a_val = _welford_update_batch(old_count, row[6], row[7], areas)
        mean_lw = (row[8] * old_count + float(np.sum(lw_ratios))) / count
        mean_L = (row[9] * old_count + float(np.sum(ls))) / count
        mean_a = (row[10] * old_count + float(np.sum(as_))) / count
        mean_b = (row[11] * old_count + float(np.sum(bs))) / count

    c.execute("""
        INSERT OR REPLACE INTO grain_profiles (
            name, count, mean_length, m2_length, mean_width, m2_width,
            mean_area, m2_area, mean_lw_ratio, mean_L, mean_a, mean_b, updated_at, base_type
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        name, count, mean_l, m2_l, mean_w, m2_w,
        mean_a_val, m2_a_val, mean_lw, mean_L, mean_a, mean_b, now, base_type
    ))
    conn.commit()
    conn.close()


def get_all_profiles():
    """All saved varieties as dicts."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("""
        SELECT name, base_type AS base, count AS samples, mean_length AS length,
               mean_width AS width, mean_area AS area, mean_lw_ratio AS lw
        FROM grain_profiles ORDER BY name
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def delete_profile(name):
    conn = sqlite3.connect(DB_PATH)
    deleted = conn.execute("DELETE FROM grain_profiles WHERE name = ?", (name,)).rowcount
    conn.commit()
    conn.close()
    return deleted > 0


def log_batch(grain_name, stats, photo_hash, verdict, mixed):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        INSERT INTO batch_logs (
            grain_name, total_grains, whole_pct, broken_pct, chalky_pct,
            discolored_pct, foreign_pct, adulterated, photo_hash, created_at, verdict
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        grain_name, stats["total"], stats["whole_pct"], stats["broken_pct"], stats["chalky_pct"],
        stats["discolored_pct"], stats["foreign_pct"], int(mixed), photo_hash,
        datetime.now().strftime("%Y-%m-%d %H:%M"), verdict,
    ))
    conn.commit()
    conn.close()


def get_history(limit=200):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("""
        SELECT created_at, grain_name, verdict, total_grains, whole_pct, broken_pct,
               chalky_pct, discolored_pct, foreign_pct, adulterated, photo_hash
        FROM batch_logs ORDER BY id DESC LIMIT ?
    """, (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]
