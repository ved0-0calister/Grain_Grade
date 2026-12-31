"""Run:  pip install pytest httpx && python -m pytest
Uses computer-drawn grains, so it checks the logic, not real-photo accuracy."""
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

os.environ["GRAINGRADE_DB"] = str(Path(tempfile.mkdtemp()) / "test.db")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from server import app  # noqa: E402

client = TestClient(app)


def scene(kind="whole", n=30, coin=True):
    rng = np.random.default_rng(1)
    img = np.full((1400, 1600, 3), 35, np.uint8)
    if coin:
        cv2.circle(img, (220, 220), 135, (150, 160, 165), -1)  # 27 mm at 10 px/mm
    for i in range(n):
        x, y = 500 + (i % 6) * 180, 200 + (i // 6) * 220
        length = 32 if kind == "broken" or (kind == "half" and i % 2) else 70
        cv2.ellipse(img, (x, y), (length // 2, 10), float(rng.integers(0, 180)), 0, 360, (215, 225, 230), -1)
    return cv2.imencode(".jpg", img)[1].tobytes()


def analyze(img, grain="other"):
    return client.post("/api/analyze", files={"file": ("a.jpg", img)}, data={"grain": grain, "coin_mm": 27})


def save(name, img, base="basmati_rice"):
    return client.post("/api/varieties", files={"file": ("a.jpg", img)}, data={"name": name, "base": base, "coin_mm": 27})


def test_no_reference_is_never_accepted():
    for grain in ("other", "basmati_rice"):
        r = analyze(scene("broken"), grain).json()
        assert r["verdict"] != "accept"
        assert "no_reference" in [x["code"] for x in r["reasons"]]


def test_saved_variety_finds_an_all_broken_lot():
    assert save("Test Basmati", scene()).status_code == 200
    good = analyze(scene(), "saved:Test Basmati").json()
    assert (good["verdict"], good["stats"]["broken_pct"]) == ("accept", 0.0)
    bad = analyze(scene("broken"), "saved:Test Basmati").json()
    assert (bad["verdict"], bad["stats"]["broken_pct"]) == ("reject", 100.0)


def test_half_grains_are_broken_not_foreign():
    stats = analyze(scene("half"), "basmati_rice").json()["stats"]
    assert (stats["broken_pct"], stats["foreign_pct"]) == (50.0, 0.0)


def test_skipped_checks_are_reported_as_skipped():
    r = analyze(scene(n=12)).json()
    assert r["mixing"]["status"] == "not_run"
    assert r["stats"]["chalky_pct"] is None
    assert analyze(scene(n=6)).json()["verdict"] == "retake"


def test_errors_have_codes():
    assert analyze(b"not a photo").json()["detail"] == "bad_image"
    assert analyze(scene(n=0, coin=False)).json()["detail"] == "no_coin"
    assert analyze(b"0" * (15 * 1024 * 1024 + 1)).status_code == 413


def test_unsafe_names_and_cross_site_writes_are_refused():
    assert save("<img src=x onerror=1>", scene()).json()["detail"] == "bad_name"
    assert save("बासमती 1121", scene()).status_code == 200
    r = client.delete("/api/varieties/x", headers={"origin": "https://evil.example"})
    assert r.status_code == 403


def test_history_csv():
    analyze(scene())
    assert "verdict" in client.get("/api/history.csv").text
