import cv2
import numpy as np


def auto_threshold_foreground(gray, mask_no_coin=None):
    """
    Automatically chooses THRESH_BINARY (light grains on dark mat)
    or THRESH_BINARY_INV (dark grains on white paper) using border brightness.
    """
    border = np.concatenate([
        gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]
    ])
    bg_median = float(np.median(border))

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    if bg_median > 127:
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        polarity = "dark_on_light"
    else:
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        polarity = "light_on_dark"

    if mask_no_coin is not None:
        thresh[mask_no_coin == 0] = 0

    return thresh, polarity


def segment_grains(image_bgr, mask_no_coin, px_per_mm, watershed_thresh=0.50):
    """
    Segments individual grains (including touching grains) using
    auto-polarity Otsu thresholding + morphological cleanup + Watershed.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    thresh, _ = auto_threshold_foreground(gray, mask_no_coin=mask_no_coin)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)

    sure_bg = cv2.dilate(opening, kernel, iterations=3)

    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    if dist_transform.max() == 0:
        return np.zeros(gray.shape, dtype=np.int32)

    _, sure_fg = cv2.threshold(
        dist_transform, float(watershed_thresh) * dist_transform.max(), 255, 0
    )
    sure_fg = np.uint8(sure_fg)

    unknown = cv2.subtract(sure_bg, sure_fg)

    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    markers = cv2.watershed(image_bgr.copy(), markers)

    labels = np.zeros(gray.shape, dtype=np.int32)
    valid_ids = [uid for uid in np.unique(markers) if uid > 1]
    for new_id, uid in enumerate(valid_ids, start=1):
        labels[markers == uid] = new_id

    if mask_no_coin is not None:
        labels[mask_no_coin == 0] = 0

    return labels