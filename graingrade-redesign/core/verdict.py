"""Turns grain percentages into one answer: accept, check, reject or retake."""

RANK = {"accept": 0, "check": 1, "reject": 2}


def decide(stats, mixing_status, has_reference, limits):
    if stats["total"] < limits["min_grains"]:
        return "retake", [{"code": "few_grains", "value": stats["total"], "limit": limits["min_grains"]}]

    level, reasons = "accept", []

    def raise_to(new):
        nonlocal level
        if RANK[new] > RANK[level]:
            level = new

    for key in ("broken", "discolored", "chalky", "foreign"):
        value = stats.get(f"{key}_pct")
        if value is None:  # not checked for this grain
            continue
        for severity in ("reject", "check"):
            if value > limits[key][severity]:
                reasons.append({"code": key, "value": value, "limit": limits[key][severity], "severity": severity})
                raise_to(severity)
                break

    if mixing_status == "mixed":
        reasons.append({"code": "mixed", "severity": "check"})
        raise_to("check")
    if not has_reference:
        # Without a known whole-grain length, a fully broken sample looks "whole".
        reasons.append({"code": "no_reference", "severity": "check"})
        raise_to("check")
    return level, reasons
