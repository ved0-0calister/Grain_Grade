import numpy as np
from sklearn.mixture import GaussianMixture


def detect_variety_mixing(grains, min_whole=20, bic_margin=10.0):
    """
    Tests whether whole grains belong to 1 pure variety or 2 mixed varieties
    using 2D (width_mm, length_mm) Gaussian Mixture Models and BIC scoring.
    Returns: dict with 'adulterated' (bool), 'message', 'mix_ratio', and 'labels'.
    """
    whole = [g for g in grains if g["category"] in ("whole", "chalky")]

    if len(whole) < min_whole:
        return {
            "adulterated": False,
            "confidence": "Low (few whole grains)",
            "message": f"Need at least {min_whole} whole grains for variety-mixing check (found {len(whole)}).",
            "mix_ratio": None,
            "cluster_means": None,
            "points": [],
        }

    X = np.array([[g["width_mm"], g["length_mm"]] for g in whole])

    gmm1 = GaussianMixture(n_components=1, covariance_type="full", random_state=42).fit(X)
    gmm2 = GaussianMixture(n_components=2, covariance_type="full", random_state=42).fit(X)

    bic1 = gmm1.bic(X)
    bic2 = gmm2.bic(X)
    preds = gmm2.predict(X)
    weights = gmm2.weights_
    means = gmm2.means_

    # Also ensure the two clusters are meaningfully separated in length or width
    dist_mm = float(np.linalg.norm(means[0] - means[1]))

    if (bic1 - bic2) > bic_margin and dist_mm > 0.7:
        # Order clusters by size (majority first)
        order = np.argsort(weights)[::-1]
        pct1 = round(float(weights[order[0]]) * 100, 1)
        pct2 = round(float(weights[order[1]]) * 100, 1)
        m1 = means[order[0]]
        m2 = means[order[1]]

        return {
            "adulterated": True,
            "confidence": "High" if (bic1 - bic2) > 25 else "Moderate",
            "message": (
                f"Possible variety mixing detected! ~{pct1}% primary variety "
                f"(L={m1[1]:.1f} mm, W={m1[0]:.1f} mm) + ~{pct2}% secondary variety "
                f"(L={m2[1]:.1f} mm, W={m2[0]:.1f} mm)."
            ),
            "mix_ratio": (pct1, pct2),
            "cluster_means": (m1.tolist(), m2.tolist()),
            "points": X.tolist(),
            "cluster_ids": preds.tolist(),
        }

    return {
        "adulterated": False,
        "confidence": "High",
        "message": "Consistent single-variety cluster detected (no bimodal mixing found).",
        "mix_ratio": (100.0, 0.0),
        "cluster_means": [gmm1.means_[0].tolist()],
        "points": X.tolist(),
        "cluster_ids": [0] * len(whole),
    }