"""Thermal-aware evidence-gated configuration advisor (prototype).

The advisor never invents missing evidence: candidates that lack steady-state
performance, repeatability or accuracy data are reported as pending/excluded
with reasons instead of being ranked.
"""

from typing import Dict, List, Optional, Tuple


def _metric(candidate: Dict, key: str):
    steady = candidate.get("steady") or {}
    if key == "latency":
        return steady.get("p50_ms")
    if key == "thermal":
        return steady.get("peak_temp_c")
    if key == "accuracy":
        acc = candidate.get("accuracy")
        if isinstance(acc, dict) and acc.get("delta_pct") is not None:
            return float(acc["delta_pct"])
    return None


def _dominates(a: Dict, b: Dict) -> bool:
    """Return True if a is at least as good as b on all shared objectives and better on one."""
    dims = []
    for key in ("latency", "thermal", "accuracy"):
        av, bv = _metric(a, key), _metric(b, key)
        if av is None or bv is None:
            continue
        dims.append((float(av), float(bv)))
    if not dims:
        return False
    if any(av > bv for av, bv in dims):
        return False
    return any(av < bv for av, bv in dims)


WEIGHTS = {
    "latency": {"latency": 0.8, "thermal": 0.1, "accuracy": 0.1},
    "balanced": {"latency": 0.5, "thermal": 0.3, "accuracy": 0.2},
    "accurate": {"latency": 0.25, "thermal": 0.2, "accuracy": 0.55},
    "cool": {"latency": 0.25, "thermal": 0.55, "accuracy": 0.2},
}


def advise(
    evidence: Dict,
    model: Optional[str] = None,
    latency_max_ms: Optional[float] = None,
    ppl_max_pct: Optional[float] = None,
    temp_max_c: Optional[float] = None,
    min_runs: int = 5,
    preference: str = "balanced",
    latency_metric: str = "p50",
) -> Dict:
    if preference not in WEIGHTS:
        raise ValueError("preference must be one of " + ", ".join(WEIGHTS))
    if latency_metric not in ("p50", "mean"):
        raise ValueError("latency_metric must be p50 or mean")
    candidates = evidence.get("candidates", [])
    if model:
        candidates = [c for c in candidates if c.get("model") == model]
    considered = []
    for c in candidates:
        cid = c.get("id", "?")
        steady = c.get("steady") or {}
        reasons = []
        status = c.get("status", "pending")
        n = int(steady.get("n_runs", 0) or 0)
        if status != "valid":
            reasons.append("candidate_status=%s" % status)
        if not steady:
            reasons.append("no_steady_state_evidence")
        elif n < min_runs:
            reasons.append("insufficient_repeats(n=%d<min_runs=%d)" % (n, min_runs))
        if steady:
            lat = steady.get("p50_ms") if latency_metric == "p50" else steady.get("mean_ms")
            if lat is None:
                reasons.append("missing_latency")
            elif latency_max_ms is not None and lat > latency_max_ms:
                reasons.append("latency_budget_exceeded(%.4f>%.4f)" % (lat, latency_max_ms))
            peak = steady.get("peak_temp_c")
            if temp_max_c is not None and peak is not None and peak > temp_max_c:
                reasons.append("thermal_limit_exceeded(peak %.2f>%.2f)" % (peak, temp_max_c))
        accuracy = c.get("accuracy")
        if ppl_max_pct is not None:
            delta = _metric(c, "accuracy")
            if delta is None:
                reasons.append("missing_accuracy_evidence")
            elif delta > ppl_max_pct:
                reasons.append("accuracy_budget_exceeded(delta_ppl %.4f%%>%.4f%%)" % (delta, ppl_max_pct))
        rec = {
            "id": cid,
            "model": c.get("model"),
            "backend": c.get("backend"),
            "precision": c.get("precision"),
            "threads": c.get("threads"),
            "status": status,
            "latency_metric": latency_metric,
            "latency_ms": _metric(c, "latency"),
            "peak_temp_c": _metric(c, "thermal"),
            "accuracy_delta_pct": _metric(c, "accuracy"),
            "reasons": reasons,
        }
        considered.append(rec)

    feasible = [r for r in considered if not r["reasons"]]
    frontier_ids = [a["id"] for a in feasible if not any(_dominates(b, a) for b in feasible if b["id"] != a["id"])]
    frontier = [r for r in feasible if r["id"] in frontier_ids]
    # Normalize each objective across frontier (lower is better) and rank with preset weights.
    weights = WEIGHTS[preference]
    if len(frontier) >= 2:
        maxima = {}
        for key in ("latency", "thermal", "accuracy"):
            vals = [r[{ "latency":"latency_ms","thermal":"peak_temp_c","accuracy":"accuracy_delta_pct"}[key]] for r in frontier]
            vals = [float(v) for v in vals if v is not None]
            maxima[key] = max(vals) if vals and max(vals) > 0 else 1.0
        for r in frontier:
            score = 0.0
            for key, field in (("latency", "latency_ms"), ("thermal", "peak_temp_c"), ("accuracy", "accuracy_delta_pct")):
                v = r.get(field)
                if v is not None:
                    score += weights[key] * (float(v) / maxima[key])
            r["utility_score"] = round(score, 5)
        frontier.sort(key=lambda r: r.get("utility_score", 1e9))
        recommended = frontier[0]["id"]
        confidence_note = "Comparative recommendation based on %d feasible candidates; check CV/outliers and evidence sources." % len(frontier)
    elif len(frontier) == 1:
        recommended = None
        confidence_note = "Only one valid feasible candidate; no comparative recommendation is issued. Candidate is listed as the single measured option."
        frontier[0]["single_measured_option"] = True
    else:
        recommended = None
        confidence_note = "No valid feasible candidate; no recommendation."

    evidence_warnings = []
    if len(frontier) >= 2:
        precisions = {r.get("precision") for r in frontier}
        if len(precisions) > 1 and any(r.get("accuracy_delta_pct") is None for r in frontier):
            evidence_warnings.append("accuracy_not_measured_for_compared_precisions: recommendation uses latency and thermal evidence only; do not claim overall accuracy-optimal.")

    def has_budget_violation(r):
        text = " ".join(r["reasons"])
        return ("budget_exceeded" in text) or ("limit_exceeded" in text)

    pending = [r for r in considered if r["reasons"] and not has_budget_violation(r)]
    excluded = [r for r in considered if r["reasons"] and has_budget_violation(r)]
    return {
        "schema": "advisor_result_v1",
        "request": {
            "model": model,
            "latency_max_ms": latency_max_ms,
            "ppl_max_pct": ppl_max_pct,
            "temp_max_c": temp_max_c,
            "min_runs": min_runs,
            "preference": preference,
            "latency_metric": latency_metric,
        },
        "status": "recommendation_available" if recommended else ("single_valid_option_only" if len(frontier) == 1 else "insufficient_evidence"),
        "recommended": recommended,
        "recommendation_note": confidence_note,
        "evidence_warnings": evidence_warnings,
        "frontier": frontier,
        "feasible": feasible,
        "pending_or_insufficient": pending,
        "excluded": excluded,
        "all_considered": considered,
        "caveats": [
            "Prototype evidence-gated selection; missing evidence is never imputed.",
            "Scenario weights are heuristics and must not be read as universal recommendations.",
            "When evidence_warnings reports accuracy_not_measured_for_compared_precisions, the recommendation is performance/thermal-only and must not be presented as accuracy-optimal.",
            "qwen3 precision evidence is small self-authored PPL/task/generation pilots, not a standard benchmark.",
        ],
    }
