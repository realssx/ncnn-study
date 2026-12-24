"""Generic evidence ingestion: scan nninsight runs -> candidate evidence records."""

import csv
import json
import math
import statistics
from pathlib import Path


def _telemetry_summary(telemetry_path: Path):
    if not telemetry_path.exists():
        return {}
    with telemetry_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {}
    def fnum(row, key):
        try:
            return float(row.get(key, ""))
        except (TypeError, ValueError):
            return None
    times = [fnum(r, "t_s") for r in rows if fnum(r, "t_s") is not None]
    end = max(times) if times else 0.0
    last = [r for r in rows if (fnum(r, "t_s") is not None and fnum(r, "t_s") >= max(0.0, end - 60.0))]
    out = {"samples": len(rows)}
    first_temp = None
    for r in rows:
        v = fnum(r, "gpu_temp_c")
        if v is not None:
            first_temp = v
            break
    out["first_temp_c"] = first_temp
    for field in ("gpu_temp_c", "gpu_power_w", "gpu_clock_graphics_mhz", "gpu_util_pct"):
        vals = [fnum(r, field) for r in last if fnum(r, field) is not None]
        out[field + "_last60_mean"] = sum(vals) / len(vals) if vals else None
    first20 = None
    for r in rows:
        if (r.get("clock_event_reasons_hex") or "").lower().endswith("20"):
            first20 = fnum(r, "t_s")
            break
    out["first_0x20_t_s"] = first20
    return out


def _velocity(values):
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def collect_steady_candidates(runs_root, max_start_temp_c=66.0, min_valid_n=5):
    """Return candidates discovered from manifest.notes.phase=steady runs."""
    runs_root = Path(runs_root)
    groups = {}
    audit = []
    for manifest_path in sorted(runs_root.glob("*/manifest.json")):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            audit.append({"run": manifest_path.parent.name, "included": False, "reason": "bad_manifest:" + str(exc)})
            continue
        notes = manifest.get("notes") or {}
        summary = (manifest.get("parsed") or {}).get("runner_summary") or {}
        if notes.get("kind") == "profile" or notes.get("phase") != "steady" or not summary:
            continue
        raw_model = str(notes.get("model") or summary.get("model") or "")
        is_int8_model = "int8" in raw_model.lower()
        model = raw_model[:-len("_int8")] if raw_model.lower().endswith("_int8") else raw_model
        backend = notes.get("backend") or summary.get("backend")
        threads = int(summary.get("threads") or notes.get("threads") or 0)
        precision = notes.get("precision") or ("int8" if is_int8_model else "fp32")
        pre_temp = None
        pre_temp_source = None
        if notes.get("pre_temp_c") not in (None, ""):
            try:
                pre_temp = float(notes["pre_temp_c"])
                pre_temp_source = "notes.pre_temp_c"
            except ValueError:
                pass
        t = _telemetry_summary(manifest_path.parent / "telemetry.csv")
        if pre_temp is None and t.get("first_temp_c") is not None:
            pre_temp = float(t["first_temp_c"])
            pre_temp_source = "telemetry_first_sample"
        safety = manifest.get("safety") or {}
        reasons = []
        if manifest.get("exit_code") not in (0, None):
            reasons.append("nonzero_exit(%s)" % manifest.get("exit_code"))
        if safety.get("aborted") or safety.get("timed_out") or safety.get("temp_exceeded"):
            reasons.append("safety_or_timeout_abort")
        if pre_temp is None:
            reasons.append("missing_pre_temp")
        elif max_start_temp_c is not None and pre_temp > max_start_temp_c:
            reasons.append("start_temp_confounded(%.1fC>%.1fC)" % (pre_temp, max_start_temp_c))
        rec = {
            "run_id": manifest_path.parent.name,
            "model": model,
            "backend": backend,
            "precision": precision,
            "threads": threads,
            "mean_ms": float(summary["mean_ms"]),
            "p50_ms": float(summary["p50_ms"]),
            "sd_ms": float(summary["sd_ms"]),
            "pre_temp_c": pre_temp,
            "pre_temp_source": pre_temp_source,
            "last60_temp_c": t.get("gpu_temp_c_last60_mean"),
            "last60_power_w": t.get("gpu_power_w_last60_mean"),
            "first_0x20_t_s": t.get("first_0x20_t_s"),
            "included": not reasons,
            "reasons": reasons,
        }
        audit.append(rec)
        if reasons:
            continue
        key = (str(model), str(backend), precision, threads)
        groups.setdefault(key, []).append(rec)
    candidates = []
    for (model, backend, precision, threads), runs in sorted(groups.items()):
        means = [r["mean_ms"] for r in runs]
        p50s = [r["p50_ms"] for r in runs]
        mean_ms, sd_ms = _velocity(means)
        p50_mean, p50_sd = _velocity(p50s)
        temps = [r["last60_temp_c"] for r in runs if r["last60_temp_c"] is not None]
        n = len(runs)
        candidates.append({
            "id": "%s/%s/%s/t%d" % (model, backend, precision, threads),
            "model": model, "backend": backend, "precision": precision, "threads": threads,
            "status": "valid" if n >= min_valid_n else "exploratory",
            "steady": {
                "n_runs": n, "mean_ms": mean_ms, "p50_ms": p50_mean,
                "sd_ms": sd_ms, "cv_pct": (sd_ms / mean_ms * 100.0) if mean_ms else None,
                "p50_sd_ms": p50_sd,
                "peak_temp_c": max(temps) if temps else None,
                "throttled_runs": sum(1 for r in runs if r["first_0x20_t_s"] is not None),
                "total_runs": n,
                "run_ids": [r["run_id"] for r in runs],
                "source": "auto-ingested from results/v2 manifests (phase=steady, exit=0, pre_temp<=%.1fC)" % max_start_temp_c,
            },
            "accuracy": None,
            "notes": "Auto-ingested %d valid steady runs; excluded/confounded runs are in the ingest audit." % n,
        })
    return candidates, audit


def collect_accuracy_candidates(runs_root):
    """Scan run dirs containing ppl_result.json; return (candidates, audit)."""
    runs_root = Path(runs_root)
    probes = {}
    audit = []
    for p in sorted(runs_root.glob("*/ppl_result.json")):
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
            manifest = json.loads((p.parent / "manifest.json").read_text(encoding="utf-8"))
        except Exception as exc:
            audit.append({"run": p.parent.name, "included": False, "reason": str(exc)})
            continue
        mn = Path(j.get("model_dir", "unknown")).name.lower()
        precision = "int8_block64" if mn.endswith("_int8") else "fp32"
        base_model = mn[:-len("_int8")] if mn.endswith("_int8") else mn
        corpus = Path(j.get("corpus", "unknown")).stem
        key = (base_model, precision)
        probes.setdefault(key, []).append({
            "run_id": p.parent.name, "seq_len": int(j["seq_len"]), "ppl": float(j["ppl"]),
            "nll_sum": float(j["nll_sum"]), "predicted_tokens": int(j["predicted_tokens"]),
            "total_tokens": int(j["total_tokens"]), "eval_seconds": j.get("eval_seconds"),
            "threads": j.get("threads", 8), "corpus": corpus,
        })
        audit.append({"run": p.parent.name, "model": base_model, "precision": precision, "seq_len": j["seq_len"], "corpus": corpus})
    candidates = []
    task_acc = {}
    for tp in sorted(runs_root.glob("*/task_result.json")):
        try:
            tj = json.loads(tp.read_text(encoding="utf-8"))
        except Exception:
            continue
        tmn = Path(tj.get("model_dir", "unknown")).name.lower()
        tprec = "int8_block64" if tmn.endswith("_int8") else "fp32"
        tbase = tmn[:-len("_int8")] if tmn.endswith("_int8") else tmn
        k = (tbase, tprec)
        acc = task_acc.setdefault(k, {"total": 0, "correct": 0, "eval_seconds": 0.0, "sets": []})
        acc["total"] += int(tj.get("total", 0))
        acc["correct"] += int(tj.get("correct", 0))
        acc["eval_seconds"] += float(tj.get("eval_seconds", 0.0) or 0.0)
        acc["sets"].append({"run_id": tp.parent.name, "total": tj.get("total"), "correct": tj.get("correct"), "accuracy": tj.get("accuracy")})
    task_probes = {}
    for k, acc in task_acc.items():
        task_probes[k] = {
            "metric": "multiple_choice_continuation_avg_nll",
            "total": acc["total"], "correct": acc["correct"],
            "accuracy": (acc["correct"] / acc["total"]) if acc["total"] else None,
            "eval_seconds": acc["eval_seconds"], "sets": acc["sets"],
            "run_ids": [s["run_id"] for s in acc["sets"]],
        }
    # pair references by base model + corpus + seq_len; never compare different texts/windows
    for (base_model, precision), items in sorted(probes.items()):
        refs = {(q["corpus"], q["seq_len"]): q["ppl"] for q in probes.get((base_model, "fp32"), [])}
        threads = items[0].get("threads") or 8
        # primary = largest token corpus, then largest seq_len; v1 small-corpus probes stay available
        primary = max(items, key=lambda q: (q["total_tokens"], q["seq_len"]))
        ref_ppl = refs.get((primary["corpus"], primary["seq_len"]))
        probes_clean = []
        all_clean = []
        for q in sorted(items, key=lambda q: (q["corpus"], q["seq_len"])):
            rr = refs.get((q["corpus"], q["seq_len"]))
            clean = {
                "corpus": q["corpus"], "seq_len": q["seq_len"], "ppl": q["ppl"], "reference_ppl": rr,
                "delta_pct": ((q["ppl"] / rr - 1.0) * 100.0) if rr else None,
                "predicted_tokens": q["predicted_tokens"], "total_tokens": q["total_tokens"], "run_id": q["run_id"],
            }
            all_clean.append(clean)
            if q["corpus"] == primary["corpus"]:
                probes_clean.append(clean)
        accuracy = {
            "metric": "PPL", "ppl": primary["ppl"], "reference_ppl": ref_ppl,
            "delta_pct": ((primary["ppl"] / ref_ppl - 1.0) * 100.0) if ref_ppl else None,
            "seq_len": primary["seq_len"], "predicted_tokens": primary["predicted_tokens"],
            "corpus_tokens": primary["total_tokens"],
            "primary_corpus": primary["corpus"],
            "evidence_quality": "pilot_self_authored_multi_corpus",
            "all_corpus_probes": all_clean,
            "context_probes": probes_clean,
        }
        if (base_model, precision) in task_probes:
            accuracy["task_accuracy"] = task_probes[(base_model, precision)]
        candidates.append({
            "id": "%s/cpu/%s/t%d" % (base_model, precision, threads),
            "model": base_model, "backend": "cpu", "precision": precision, "threads": threads,
            "status": "pending", "steady": None, "accuracy": accuracy,
            "notes": "PPL from %d run(s); no steady-state latency evidence." % len(items),
        })
    return candidates, audit


def build_evidence_pack(results_root, wishlist_path=None, max_start_temp_c=66.0, min_valid_n=5):
    results_root = Path(results_root)
    steady, steady_audit = collect_steady_candidates(results_root, max_start_temp_c=max_start_temp_c, min_valid_n=min_valid_n)
    accuracy, accuracy_audit = collect_accuracy_candidates(results_root)
    candidates = []
    by_key = {}
    for c in steady + accuracy:
        key = (c["model"], c["backend"], c["precision"], c["threads"])
        if key in by_key:
            # merge accuracy onto a steady candidate if same key exists
            by_key[key]["accuracy"] = c.get("accuracy")
        else:
            by_key[key] = c
            candidates.append(c)
    if wishlist_path:
        wl = json.loads(Path(wishlist_path).read_text(encoding="utf-8"))
        for c in wl.get("pending_candidates", []):
            key = (c["model"], c["backend"], c["precision"], c["threads"])
            if key not in by_key:
                by_key[key] = c
                candidates.append(c)
    return {
        "schema": "evidence_pack_v1",
        "generated_by": "nninsight.evidence.build_evidence_pack",
        "rules": {
            "max_start_temp_c": max_start_temp_c,
            "min_valid_n": min_valid_n,
            "steady_only": True,
            "exclude_profile_kind": True,
        },
        "candidates": candidates,
        "ingest_audit": {"steady": steady_audit, "accuracy": accuracy_audit},
    }
