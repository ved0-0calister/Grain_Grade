import numpy as np
from sklearn.mixture import GaussianMixture


def detect_variety_mixing(grains, min_whole=20, bic_margin=10.0):
    """
    Looks for two size groups among whole grains (2D Gaussian mixture, BIC).
    status is "not_run" (too few grains - NOT a pass), "single" or "mixed".
    """
    whole = [g for g in grains if g["category"] in ("whole", "chalky")]
    result = {"status": "not_run", "found": len(whole), "needed": min_whole, "shares": None}
    if len(whole) < min_whole:
        return result

    X = np.array([[g["width_mm"], g["length_mm"]] for g in whole])
    one = GaussianMixture(n_components=1, random_state=42).fit(X)
    two = GaussianMixture(n_components=2, random_state=42).fit(X)
    gap = float(np.linalg.norm(two.means_[0] - two.means_[1]))
    shares = sorted((float(w) * 100 for w in two.weights_), reverse=True)

    result["status"] = "single"
    # A tiny second cluster is usually a few odd grains, not a second variety.
    if one.bic(X) - two.bic(X) > bic_margin and gap > 0.7 and shares[1] >= 10:
        result["status"] = "mixed"
        result["shares"] = [round(s, 1) for s in shares]
    return result
