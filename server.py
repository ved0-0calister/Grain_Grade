import base64
import hashlib
import io
import json
import sqlite3
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image

from core.adulteration import detect_variety_mixing
from core.calibration import detect_coin_scale, resize_for_cpu
from core.database import (
    DB_PATH,
    get_all_profiles,
    init_db,
    log_batch,
    register_or_update_profile,
)
from core.features import classify_grains, extract_grain_features
from core.segment import segment_grains

app = FastAPI(title="GrainGrade Pocket-Sieve API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

init_db()

CATEGORY_COLORS_BGR = {
    "whole": (74, 163, 22),       # #16a34a
    "chalky": (4, 138, 202),      # #ca8a04
    "broken": (12, 88, 234),      # #ea580c
    "discolored": (38, 38, 220),  # #dc2626
    "foreign": (237, 58, 124),    # #7c3aed
}

BASE_DIR = Path(__file__).resolve().parent


def load_json_profiles() -> dict:
    for candidate in (BASE_DIR / "profiles.json", BASE_DIR / "core" / "profiles.json"):
        if candidate.exists():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
    return {}


def annotate_image_base64(image_bgr, coin_info, grains) -> str:
    vis = image_bgr.copy()
    if coin_info:
        cx, cy = coin_info["center"]
        r = coin_info["radius"]
        cv2.circle(vis, (cx, cy), r, (46, 168, 224), 3)
        cv2.putText(
            vis,
            f"REF {coin_info['diameter_mm']:.1f}mm",
            (max(8, cx - r), max(24, cy - r - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (46, 168, 224),
            2,
            cv2.LINE_AA,
        )
    for g in grains:
        y1, x1, y2, x2 = g["bbox"]
        color = CATEGORY_COLORS_BGR.get(g["category"], (200, 200, 200))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

    ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise RuntimeError("Failed to encode annotated image.")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def run_cv_pipeline(raw_bytes: bytes, coin_diameter_mm: float, watershed_thresh: float, min_area_mm2: float, profile: Optional[dict] = None):
    pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    img_bgr = resize_for_cpu(img_bgr, max_side=1600)

    px_per_mm, coin_info, mask_no_coin = detect_coin_scale(
        img_bgr, coin_diameter_mm=coin_diameter_mm
    )
    labels = segment_grains(
        img_bgr,
        mask_no_coin,
        px_per_mm,
        watershed_thresh=watershed_thresh,
    )
    grains = extract_grain_features(
        img_bgr,
        labels,
        px_per_mm,
        min_area_mm2=min_area_mm2,
    )
    classified, stats = classify_grains(grains, profile=profile)
    mixing = detect_variety_mixing(classified)
    stats["adulterated"] = bool(mixing.get("adulterated", False))

    annotated_b64 = annotate_image_base64(img_bgr, coin_info, classified)
    photo_hash = hashlib.sha256(raw_bytes).hexdigest()[:12]

    return {
        "annotated_image": annotated_b64,
        "px_per_mm": round(float(px_per_mm), 2),
        "photo_hash": photo_hash,
        "stats": stats,
        "mixing": {
            "adulterated": bool(mixing.get("adulterated", False)),
            "confidence": mixing.get("confidence", "Low"),
            "message": mixing.get("message", ""),
        },
        "grains": [
            {
                "id": g["id"],
                "category": g["category"],
                "length_mm": round(float(g["length_mm"]), 2),
                "width_mm": round(float(g["width_mm"]), 2),
                "lw_ratio": round(float(g["lw_ratio"]), 2),
                "area_mm2": round(float(g["area_mm2"]), 2),
            }
            for g in classified
        ],
    }


@app.get("/")
def serve_frontend():
    index_path = BASE_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found next to server.py")
    return FileResponse(index_path)


@app.get("/api/profiles")
def api_profiles():
    json_profiles = list(load_json_profiles().keys())
    db_rows = get_all_profiles()
    return {
        "json_profiles": json_profiles,
        "db_profiles": [
            {
                "name": r[0],
                "samples": r[1],
                "avg_length_mm": r[2],
                "avg_width_mm": r[3],
                "avg_area_mm2": r[4],
                "avg_lw_ratio": r[5],
            }
            for r in db_rows
        ],
    }


@app.post("/api/analyze")
async def api_analyze(
    file: UploadFile = File(...),
    profile_name: str = Form("Auto (Batch Baseline)"),
    coin_diameter_mm: float = Form(27.0),
    watershed_thresh: float = Form(0.50),
    min_area_mm2: float = Form(1.5),
):
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    json_profiles = load_json_profiles()
    active_profile = json_profiles.get(profile_name)

    try:
        result = run_cv_pipeline(
            raw_bytes=raw_bytes,
            coin_diameter_mm=coin_diameter_mm,
            watershed_thresh=watershed_thresh,
            min_area_mm2=min_area_mm2,
            profile=active_profile,
        )
        log_batch(
            grain_name=profile_name,
            mode="profile" if active_profile else "auto",
            stats=result["stats"],
            photo_hash=result["photo_hash"],
        )
        return JSONResponse(result)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/api/register")
async def api_register(
    file: UploadFile = File(...),
    variety_name: str = Form(...),
    coin_diameter_mm: float = Form(27.0),
    watershed_thresh: float = Form(0.50),
    min_area_mm2: float = Form(1.5),
):
    name = variety_name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Variety name is required.")

    raw_bytes = await file.read()
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        img_bgr = resize_for_cpu(img_bgr, max_side=1600)
        px_per_mm, coin_info, mask_no_coin = detect_coin_scale(img_bgr, coin_diameter_mm=coin_diameter_mm)
        labels = segment_grains(img_bgr, mask_no_coin, px_per_mm, watershed_thresh=watershed_thresh)
        grains = extract_grain_features(img_bgr, labels, px_per_mm, min_area_mm2=min_area_mm2)
        if not grains:
            raise ValueError("No valid grains detected. Try adjusting Min Grain Area or lighting.")

        register_or_update_profile(
            name=name,
            lengths=[g["length_mm"] for g in grains],
            widths=[g["width_mm"] for g in grains],
            areas=[g["area_mm2"] for g in grains],
            lw_ratios=[g["lw_ratio"] for g in grains],
            ls=[g["L"] for g in grains],
            as_=[g["a"] for g in grains],
            bs=[g["b"] for g in grains],
        )
        return {
            "saved_count": len(grains),
            "name": name,
            "annotated_image": annotate_image_base64(img_bgr, coin_info, grains),
        }
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/api/history")
def api_history():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        SELECT id, created_at, grain_name, mode, total_grains,
               whole_pct, broken_pct, chalky_pct, discolored_pct,
               foreign_pct, adulterated, photo_hash
        FROM batch_logs
        ORDER BY id DESC
        LIMIT 200
    """)
    rows = c.fetchall()
    conn.close()
    return [
        {
            "id": r[0],
            "created_at": r[1],
            "grain_name": r[2],
            "mode": r[3],
            "total_grains": r[4],
            "whole_pct": r[5],
            "broken_pct": r[6],
            "chalky_pct": r[7],
            "discolored_pct": r[8],
            "foreign_pct": r[9],
            "adulterated": bool(r[10]),
            "photo_hash": r[11],
        }
        for r in rows
    ]