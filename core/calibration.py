import cv2
import numpy as np


def resize_for_cpu(image_bgr, max_side=1600, max_dim=None):
    """
    Downscales large phone photos so OpenCV runs fast on CPU
    while keeping aspect ratio intact.
    Accepts either `max_side` or `max_dim`.
    """
    limit = max_dim if max_dim is not None else max_side
    h, w = image_bgr.shape[:2]
    largest = max(h, w)
    if largest <= limit:
        return image_bgr

    scale = float(limit) / float(largest)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    return cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def detect_coin_scale(image_bgr, coin_diameter_mm=27.0):
    """
    Detects the reference coin (Rs 10 = 27.0 mm, Rs 2 = 25.0 mm) using HoughCircles.
    Returns:
        px_per_mm (float): Pixels per millimeter
        coin_info (dict): {'x', 'y', 'r', 'center', 'radius', 'diameter_mm'}
        mask_no_coin (np.ndarray): Binary mask (255 = keep, 0 = coin region masked out)
    """
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)

    min_dim = min(h, w)
    min_radius = max(15, int(min_dim * 0.03))
    max_radius = int(min_dim * 0.22)

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min_dim * 0.25,
        param1=100,
        param2=35,
        minRadius=min_radius,
        maxRadius=max_radius,
    )

    if circles is None:
        raise ValueError(
            "Reference coin not detected. Place a ₹2 or ₹10 coin flat on the surface, "
            "away from the photo edges, under even lighting."
        )

    circles = np.round(circles[0, :]).astype("int")
    cx, cy, r = max(circles, key=lambda c: c[2])

    px_per_mm = (2.0 * float(r)) / float(coin_diameter_mm)

    coin_info = {
        "x": int(cx),
        "y": int(cy),
        "r": int(r),
        "center": (int(cx), int(cy)),
        "radius": int(r),
        "diameter_mm": float(coin_diameter_mm),
    }

    mask_no_coin = np.full((h, w), 255, dtype=np.uint8)
    cv2.circle(mask_no_coin, (int(cx), int(cy)), int(r * 1.12), 0, -1)

    return px_per_mm, coin_info, mask_no_coin