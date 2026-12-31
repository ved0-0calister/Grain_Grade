"""GrainGrade server. Run:  uvicorn server:app --port 8000"""
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from core import database as db
from core.adulteration import detect_variety_mixing
from core.calibration import detect_coin_scale, resize_for_cpu
from core.features import classify_grains, extract_grain_features
from core.segment import segment_grains
from core.verdict import decide

BASE = Path(__file__).resolve().parent
PROFILES = json.loads((BASE / "profiles.json").read_text(encoding="utf-8"))
LIMITS = json.loads((BASE / "limits.json").read_text(encoding="utf-8"))
MAX_UPLOAD = 15 * 1024 * 1024
BOX_BGR = {"whole": (74, 163, 22), "chalky": (4, 160, 235), "broken": (12, 110, 245),
           "discolored": (38, 38, 220), "foreign": (237, 58, 124)}

app = FastAPI(title="GrainGrade")
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")
db.init_db()


@app.middleware("http")
async def guard(request: Request, call_next):
    # Other websites must not be able to write to this server through a visitor's browser.
    origin = request.headers.get("origin")
    if request.method not in ("GET", "HEAD") and origin and urlsplit(origin).netloc != request.headers.get("host"):
        return JSONResponse({"detail": "cross_site"}, status_code=403)
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; "
        "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


def fail(code, status=422):
    raise HTTPException(status_code=status, detail=code)


def measure(upload: UploadFile, coin_mm: float, separation: float, min_area: float):
    """Photo -> (image, coin, grains, photo_hash)."""
    raw = upload.file.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        fail("too_large", 413)
    if not (10 <= coin_mm <= 50 and 0.25 <= separation <= 0.75 and 0.1 <= min_area <= 50):
        fail("bad_settings")
    try:
        pil = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    except Exception:
        fail("bad_image")
    img = resize_for_cpu(cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR), max_side=1600)
    try:
        px_per_mm, coin, mask = detect_coin_scale(img, coin_diameter_mm=coin_mm)
    except ValueError:
        fail("no_coin")
    labels = segment_grains(img, mask, px_per_mm, watershed_thresh=separation)
    grains = extract_grain_features(img, labels, px_per_mm, min_area_mm2=min_area)
    if not grains:
        fail("no_grains")
    return img, coin, grains, hashlib.sha256(raw).hexdigest()[:12]


def annotate(img, coin, grains):
    vis = img.copy()
    thick = max(2, round(max(vis.shape[:2]) / 500))
    cv2.circle(vis, coin["center"], coin["radius"], (235, 160, 30), thick + 1)
    for g in grains:
        y1, x1, y2, x2 = g["bbox"]
        cv2.rectangle(vis, (x1, y1), (x2, y2), BOX_BGR[g["category"]], thick)
    ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        fail("bad_image", 500)
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def saved_variety(name):
    return next((v for v in db.get_all_profiles() if v["name"] == name), None)


@app.get("/")
def index():
    return FileResponse(BASE / "static" / "index.html")


@app.get("/api/config")
def config():
    return {
        "grains": [{"id": k, "en": v["display_name"], "hi": v["name_hi"]} for k, v in PROFILES.items()],
        "varieties": db.get_all_profiles(),
        "limits": LIMITS,
    }


# Plain "def": image processing runs in a worker thread and doesn't block other requests.
@app.post("/api/analyze")
def analyze(file: UploadFile = File(...), grain: str = Form("other"), coin_mm: float = Form(27.0),
            separation: float = Form(0.5), min_area: float | None = Form(None)):
    reference, profile, name = None, None, grain
    if grain.startswith("saved:"):
        reference = saved_variety(grain[6:])
        if not reference:
            fail("unknown_grain")
        profile, name = PROFILES.get(reference["base"]), reference["name"]
    elif grain != "other":
        profile = PROFILES.get(grain)
        if not profile:
            fail("unknown_grain")
    if min_area is None:
        min_area = float((profile or {}).get("min_area_mm2", 1.5))

    img, coin, grains, photo_hash = measure(file, coin_mm, separation, min_area)
    grains, stats = classify_grains(grains, profile=profile, reference=reference)
    mixing = detect_variety_mixing(grains)
    verdict, reasons = decide(stats, mixing["status"], reference is not None, LIMITS)
    if verdict != "retake":
        db.log_batch(name, stats, photo_hash, verdict, mixing["status"] == "mixed")
    return {
        "verdict": verdict, "reasons": reasons, "stats": stats, "mixing": mixing,
        "photo": annotate(img, coin, grains), "photo_hash": photo_hash,
        "grains": [{"id": g["id"], "category": g["category"],
                    **{k: round(g[k], 2) for k in ("length_mm", "width_mm", "lw_ratio", "area_mm2")}}
                   for g in grains],
    }


@app.post("/api/varieties")
def save_variety(file: UploadFile = File(...), name: str = Form(...), base: str = Form("other"),
                 coin_mm: float = Form(27.0), separation: float = Form(0.5)):
    name = " ".join(name.split())
    if not name or len(name) > 40 or any(c in '<>"\'&/\\?#%' or not c.isprintable() and c not in "\u200c\u200d" for c in name):
        fail("bad_name")
    if base != "other" and base not in PROFILES:
        fail("unknown_grain")
    existing = saved_variety(name)
    if existing and existing["base"] not in (None, base):
        fail("base_mismatch")
    min_area = float(PROFILES.get(base, {}).get("min_area_mm2", 1.5))
    _, _, grains, _ = measure(file, coin_mm, separation, min_area)
    # A reference must describe whole grains, so leave out obvious pieces.
    typical = float(np.median([g["length_mm"] for g in grains]))
    whole = [g for g in grains if g["length_mm"] >= 0.75 * typical and g["solidity"] >= 0.8]
    if len(whole) < LIMITS["min_grains"]:
        fail("few_whole")
    pick = lambda k: [g[k] for g in whole]
    db.register_or_update_profile(name, pick("length_mm"), pick("width_mm"), pick("area_mm2"),
                                  pick("lw_ratio"), pick("L"), pick("a"), pick("b"), base_type=base)
    return {"saved": len(whole), "skipped": len(grains) - len(whole), "name": name}


@app.delete("/api/varieties/{name}")
def remove_variety(name: str):
    if not db.delete_profile(name):
        fail("unknown_grain", 404)
    return {"ok": True}


@app.get("/api/history")
def history():
    return db.get_history()


@app.get("/api/history.csv")
def history_csv():
    rows = db.get_history(limit=10000)
    out = io.StringIO()
    if rows:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            # Stop spreadsheet programs from running a name as a formula.
            writer.writerow({k: "'" + v if isinstance(v, str) and v[:1] in "=+-@" else v for k, v in row.items()})
    # The BOM lets Excel show Hindi correctly.
    return Response("\ufeff" + out.getvalue(), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="graingrade_history.csv"'})
