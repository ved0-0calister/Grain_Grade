import cv2
import numpy as np


def extract_grain_features(image_bgr, labels, px_per_mm, min_area_mm2=1.5):
    """
    Extracts 2D morphology + CIELAB/HSV color features for each segmented grain.
    Includes border rejection, glare filtering, solidity, and circularity.
    """
    h_img, w_img = image_bgr.shape[:2]
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    grains = []
    unique_ids = np.unique(labels)

    for uid in unique_ids:
        if uid == 0:
            continue

        mask = (labels == uid).astype(np.uint8)
        area_px = int(cv2.countNonZero(mask))
        area_mm2 = area_px / float(px_per_mm ** 2)

        if area_mm2 < min_area_mm2:
            continue

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)

        x, y, w, h = cv2.boundingRect(cnt)

        if x <= 4 or y <= 4 or (x + w) >= (w_img - 4) or (y + h) >= (h_img - 4):
            continue

        (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
        length_px = max(rw, rh)
        width_px = min(rw, rh)
        if width_px < 1.0:
            continue

        length_mm = length_px / float(px_per_mm)
        width_mm = width_px / float(px_per_mm)
        lw_ratio = length_mm / width_mm if width_mm > 0 else 0.0

        cnt_area = cv2.contourArea(cnt)
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity = float(cnt_area / hull_area) if hull_area > 0 else 0.0

        perimeter = cv2.arcLength(cnt, True)
        circularity = float(4 * np.pi * cnt_area / (perimeter ** 2)) if perimeter > 0 else 0.0

        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        inner_mask = cv2.erode(mask, k, iterations=1)
        if cv2.countNonZero(inner_mask) < 5:
            inner_mask = mask

        l_vals = lab[:, :, 0][inner_mask == 1]
        a_vals = lab[:, :, 1][inner_mask == 1]
        b_vals = lab[:, :, 2][inner_mask == 1]
        s_vals = hsv[:, :, 1][inner_mask == 1]

        p90_l = np.percentile(l_vals, 90)
        valid = l_vals <= p90_l
        if np.sum(valid) >= 5:
            l_vals = l_vals[valid]
            a_vals = a_vals[valid]
            b_vals = b_vals[valid]
            s_vals = s_vals[valid]

        med_l = float(np.median(l_vals))
        med_a = float(np.median(a_vals))
        med_b = float(np.median(b_vals))

        grains.append({
            "id": int(uid),
            "bbox": (y, x, y + h, x + w),
            "length_mm": float(length_mm),
            "width_mm": float(width_mm),
            "area_mm2": float(area_mm2),
            "lw_ratio": float(lw_ratio),
            "solidity": solidity,
            "circularity": circularity,
            "L": med_l,
            "a": med_a,
            "b": med_b,
            "mean_L": med_l,
            "mean_a": med_a,
            "mean_b": med_b,
            "S": float(np.median(s_vals)),
            "label": "whole",
            "category": "whole",
        })

    return grains


def classify_grains(grains, profile=None):
    """
    Balanced profile-first grain classifier.
    Uses profile L/W ratio & pulse color cues to flag genuine foreign grains
    WITHOUT turning an entire valid sample purple if lighting/angle shifts slightly.
    """
    if not grains:
        return [], {
            "total": 0,
            "whole_pct": 0.0,
            "broken_pct": 0.0,
            "chalky_pct": 0.0,
            "discolored_pct": 0.0,
            "foreign_pct": 0.0,
            "avg_lw_ratio": 0.0,
            "avg_length_mm": 0.0,
            "avg_width_mm": 0.0,
            "avg_area_mm2": 0.0,
        }

    lw_ratios = np.array([g["lw_ratio"] for g in grains])
    lengths = np.array([g["length_mm"] for g in grains])
    widths = np.array([g["width_mm"] for g in grains])
    areas = np.array([g["area_mm2"] for g in grains])

    if profile is not None:
        broken_len_f = float(profile.get("broken_length_factor", 0.70))
        broken_area_f = float(profile.get("broken_area_factor", 0.65))
        color_tol = float(profile.get("color_tolerance_de", 24.0))
        check_chalk = bool(profile.get("check_chalkiness", False))
        lw_min, lw_max = profile.get("expected_lw_ratio", [1.0, 5.0])
        min_area = float(profile.get("min_area_mm2", 1.5))
        is_pulse = (
            str(profile.get("category", "")).lower() == "pulse"
            or "dal" in str(profile.get("display_name", "")).lower()
        )
    else:
        broken_len_f = 0.70
        broken_area_f = 0.65
        color_tol = 24.0
        check_chalk = False
        lw_min = float(np.percentile(lw_ratios, 10)) * 0.75
        lw_max = float(np.percentile(lw_ratios, 90)) * 1.25
        min_area = 1.5
        is_pulse = False

    # Step 1: Shape-matched baseline pool
    shape_matched = [
        g for g in grains
        if (lw_min * 0.75) <= g["lw_ratio"] <= (lw_max * 1.25)
        and g["area_mm2"] >= min_area
    ]

    # Safety valve: if the profile's L/W range matches almost nothing in the photo,
    # fall back to the batch distribution instead of marking 100% of grains purple.
    use_strict_shape = len(shape_matched) >= max(2, int(0.10 * len(grains)))
    ref_pool = shape_matched if use_strict_shape else grains

    if is_pulse:
        colored = [g for g in ref_pool if g["b"] >= 134 or g["S"] >= 35]
        if len(colored) >= 1:
            ref_pool = colored

    ref_length = float(np.percentile([g["length_mm"] for g in ref_pool], 60))
    ref_area = float(np.percentile([g["area_mm2"] for g in ref_pool], 60))
    ref_L = float(np.median([g["L"] for g in ref_pool]))
    ref_a = float(np.median([g["a"] for g in ref_pool]))
    ref_b = float(np.median([g["b"] for g in ref_pool]))
    ref_S = float(np.median([g["S"] for g in ref_pool]))

    counts = {"whole": 0, "broken": 0, "chalky": 0, "discolored": 0, "foreign": 0}

    for g in grains:
        delta_e = float(np.sqrt(
            (g["L"] - ref_L) ** 2 +
            (g["a"] - ref_a) ** 2 +
            (g["b"] - ref_b) ** 2
        ))

        if use_strict_shape and (g["lw_ratio"] < (lw_min * 0.75) or g["lw_ratio"] > (lw_max * 1.25)):
            cat = "foreign"
        elif is_pulse and (g["S"] < 20 and g["b"] < 130):
            # Only clearly white/colorless grains (like rice) in a yellow dal sample
            cat = "foreign"
        elif (
            g["area_mm2"] < broken_area_f * ref_area
            or g["length_mm"] < broken_len_f * ref_length
            or g["solidity"] < 0.80
        ):
            cat = "broken"
        elif (
            g["L"] < ref_L - color_tol
            or (delta_e > color_tol * 1.25 and not (check_chalk and g["L"] > ref_L + 15))
        ):
            cat = "discolored"
        elif check_chalk and (g["L"] > ref_L + 18) and (g["S"] < max(20.0, ref_S * 0.85)):
            cat = "chalky"
        else:
            cat = "whole"

        g["label"] = cat
        g["category"] = cat
        counts[cat] += 1

    total = len(grains)
    stats = {
        "total": total,
        "whole_pct": round(100.0 * counts["whole"] / total, 1),
        "broken_pct": round(100.0 * counts["broken"] / total, 1),
        "chalky_pct": round(100.0 * counts["chalky"] / total, 1),
        "discolored_pct": round(100.0 * counts["discolored"] / total, 1),
        "foreign_pct": round(100.0 * counts["foreign"] / total, 1),
        "avg_lw_ratio": round(float(np.mean(lw_ratios)), 2),
        "avg_length_mm": round(float(np.mean(lengths)), 2),
        "avg_width_mm": round(float(np.mean(widths)), 2),
        "avg_area_mm2": round(float(np.mean(areas)), 2),
    }

    return grains, stats