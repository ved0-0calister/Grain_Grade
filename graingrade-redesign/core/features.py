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
            "category": "whole",
        })

    return grains


def classify_grains(grains, profile=None, reference=None):
    """
    Labels each grain whole / broken / chalky / discolored / foreign.

    profile   : built-in grain settings from profiles.json, or None
    reference : {"length", "width", "area", "lw"} from a saved pure sample, or None.
                With it, "broken" is judged against a known size; without it,
                only against the other grains in the same photo.
    chalky_pct is None when chalkiness is not checked for this grain.
    """
    profile_known = profile is not None
    profile = profile or {}
    check_chalk = bool(profile.get("check_chalkiness", False))
    if not grains:
        return [], {"total": 0, "counts": {}, "whole_pct": 0.0, "broken_pct": 0.0,
                    "chalky_pct": 0.0 if check_chalk else None,
                    "discolored_pct": 0.0, "foreign_pct": 0.0}

    broken_len_f = float(profile.get("broken_length_factor", 0.70))
    broken_area_f = float(profile.get("broken_area_factor", 0.65))
    color_tol = float(profile.get("color_tolerance_de", 24.0))
    is_pulse = str(profile.get("category", "")).lower() == "pulse"

    if profile_known:
        lw_min, lw_max = profile.get("expected_lw_ratio", [1.0, 5.0])
    elif reference:
        lw_min, lw_max = reference["lw"] * 0.8, reference["lw"] * 1.2
    else:
        ratios = [g["lw_ratio"] for g in grains]
        lw_min = float(np.percentile(ratios, 10)) * 0.75
        lw_max = float(np.percentile(ratios, 90)) * 1.25

    low, high = lw_min * 0.75, lw_max * 1.25
    matched = [g for g in grains if low <= g["lw_ratio"] <= high]
    # If almost nothing matches the expected shape, don't call the whole lot foreign.
    strict_shape = reference is not None or len(matched) >= max(2, int(0.10 * len(grains)))
    pool = matched if strict_shape and matched else grains
    if is_pulse:
        pool = [g for g in pool if g["b"] >= 134 or g["S"] >= 35] or pool

    if reference:
        ref_length, ref_width, ref_area = reference["length"], reference["width"], reference["area"]
    else:
        ref_length = float(np.percentile([g["length_mm"] for g in pool], 60))
        ref_width = float(np.median([g["width_mm"] for g in pool]))
        ref_area = float(np.percentile([g["area_mm2"] for g in pool], 60))
    ref_L, ref_a, ref_b, ref_S = (float(np.median([g[k] for g in pool])) for k in ("L", "a", "b", "S"))

    counts = {"whole": 0, "broken": 0, "chalky": 0, "discolored": 0, "foreign": 0}
    for g in grains:
        delta_e = float(np.sqrt((g["L"] - ref_L) ** 2 + (g["a"] - ref_a) ** 2 + (g["b"] - ref_b) ** 2))
        short = g["length_mm"] < broken_len_f * ref_length or g["area_mm2"] < broken_area_f * ref_area
        # A half grain has a low length/width ratio; it is broken, not foreign.
        looks_like_piece = short and g["width_mm"] <= ref_width * 1.3

        if strict_shape and (g["lw_ratio"] > high or (g["lw_ratio"] < low and not looks_like_piece)):
            cat = "foreign"
        elif is_pulse and g["S"] < 20 and g["b"] < 130:
            cat = "foreign"
        elif short or g["solidity"] < 0.80:
            cat = "broken"
        elif g["L"] < ref_L - color_tol or (
            delta_e > color_tol * 1.25 and not (check_chalk and g["L"] > ref_L + 15)
        ):
            cat = "discolored"
        elif check_chalk and g["L"] > ref_L + 18 and g["S"] < max(20.0, ref_S * 0.85):
            cat = "chalky"
        else:
            cat = "whole"
        g["category"] = cat
        counts[cat] += 1

    total = len(grains)
    stats = {"total": total, "counts": counts}
    for key, n in counts.items():
        stats[f"{key}_pct"] = round(100.0 * n / total, 1)
    if not check_chalk:
        stats["chalky_pct"] = None
    return grains, stats
