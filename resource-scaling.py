"""Plot resource measurements for incomplete PQK training sweeps."""

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def read(p):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


def number(v):
    try:
        v = float(v)
        return v if math.isfinite(v) and v >= 0 else None
    except (TypeError, ValueError):
        return None


def usage(m):
    u = m.get("usage") or {}
    if not isinstance(u, dict) or u.get("status") == "pending":
        return None, None, None
    # Do not interpret provisional zeros or unfinalized billing as final usage.
    final = u.get("status") == "complete" or (
        not u.get("status") and bool((m.get("timestamps") or {}).get("finished"))
    )
    if not final:
        return None, None, None
    ru = number(u.get("value")) if u.get("unit") == "resource_units" else None
    sec = number(u.get("qpu_charge_time_seconds"))
    legacy = number(u.get("quantum_seconds"))
    if ru is not None:
        return ru, sec, "provider_ru"
    if sec is not None:
        return sec / 60, sec, "charge_seconds_div_60"
    return None, legacy, "legacy_quantum_seconds" if legacy is not None else None


def mean(vals):
    vals = [v for v in vals if v is not None and math.isfinite(v)]
    return float(np.mean(vals)) if vals else None


def save(fig, path):
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot(df, col, ylabel, out):
    if not df[col].notna().any():
        return
    groups = list(df.groupby(["backend", "account"], dropna=False))
    fig, axes = plt.subplots(
        1,
        len(groups),
        figsize=(5.6 * len(groups), 4.1),
        squeeze=False,
        layout="constrained",
        sharey=True,
    )
    for ax, ((backend, account), g) in zip(axes[0], groups):
        for q, h in g.groupby("qubits"):
            h = h.sort_values("reps")
            ax.plot(h.reps, h[col], "o-", label=f"{q} qubits")
        ax.set(
            title=f"{backend} ({account})",
            xlabel="Feature-map repetitions",
            ylabel=ylabel,
        )
        ax.set_xticks(sorted(g.reps.unique()))
        ax.grid(alpha=0.2)
        ax.legend()
    save(fig, out / f"{col}.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument(
        "--output", type=Path, default=Path("data/comparisons/resource-scaling")
    )
    ap.add_argument(
        "--offline",
        action="store_true",
        help="Use only saved metadata, including prior fetches",
    )
    a = ap.parse_args()
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "metrics-cache"
    cache.mkdir(exist_ok=True)
    services = {}
    jobs = []
    summaries = []
    seen = set()
    for p in sorted(a.data_root.glob("q*_r*/*/*/manifest.json")):
        m = read(p)
        if not m or m.get("demo_only"):
            continue
        run = p.parent
        q, r = m["num_qubits"], m["feature_map"]["reps"]
        backend, alias = m["backend"], m.get("account_alias")
        key = dict(qubits=q, reps=r, backend=backend, account=alias or "default")
        print(f"{backend} q={q} r={r}", flush=True)
        compiled = []
        for f in sorted((run / "circuits").glob("train_*/resources.json")):
            s = read(f)
            if s:
                compiled.append(s)
        dry = read(run / "dry-run" / "manifest.json")
        estimates = {
            j["index"]: number(j.get("estimated_ru"))
            for j in dry.get("jobs", [])
            if j.get("split") == "train" and j.get("status") == "estimated"
        }
        estimates = {i: v for i, v in estimates.items() if v is not None}
        rows = []
        for j in m.get("jobs", []):
            if j["split"] != "train":
                continue
            jid = j["job_id"]
            if jid in seen:
                raise ValueError(f"Duplicate job ID: {jid}")
            seen.add(jid)
            i = j["index"]
            f = cache / f"{jid}.json"
            local = read(run / "results" / jid / "metrics.json")
            fetched = read(f)
            metrics = local if usage(local)[0] is not None else fetched or local
            ru, sec, source = usage(metrics)
            err = None
            status = (
                str(
                    read(run / "results" / jid / "job_metadata.json").get("status")
                    or fetched.get("_job_status")
                    or ""
                )
                .upper()
                .split(".")[-1]
            )
            projection = (run / "results" / jid / "projections.npy").exists()
            if projection:
                status = "DONE"
            if not a.offline and (
                ru is None or status not in ("DONE", "ERROR", "CANCELLED", "CANCELED")
            ):
                try:
                    if alias not in services:
                        from qiskit_ibm_runtime import QiskitRuntimeService

                        services[alias] = (
                            QiskitRuntimeService(name=alias)
                            if alias
                            else QiskitRuntimeService()
                        )
                    job = services[alias].job(jid)
                    status = str(job.status()).upper().split(".")[-1]
                    if (
                        status in ("DONE", "ERROR", "CANCELLED", "CANCELED")
                        and ru is None
                    ):
                        metrics = job.metrics()
                        # Save only fields needed for resource analysis, not job inputs.
                        metrics = {
                            k: metrics[k]
                            for k in ("usage", "timestamps")
                            if k in metrics
                        }
                        metrics["_job_status"] = status
                        tmp = f.with_suffix(".tmp")
                        tmp.write_text(json.dumps(metrics, default=str))
                        tmp.replace(f)
                        ru, sec, source = usage(metrics)
                    elif status in ("DONE", "ERROR", "CANCELLED", "CANCELED"):
                        metrics = {**metrics, "_job_status": status}
                        tmp = f.with_suffix(".tmp")
                        tmp.write_text(json.dumps(metrics, default=str))
                        tmp.replace(f)
                except Exception as exc:
                    err = f"{type(exc).__name__}: {exc}"
                    print(f"  {jid}: {err}", flush=True)
            row = dict(
                **key,
                index=i,
                job_id=jid,
                status=status or "unknown",
                projection_cached=projection,
                actual_ru=ru,
                reported_seconds=sec,
                usage_source=source,
                estimated_ru=estimates.get(i),
                error=err,
            )
            rows.append(row)
            jobs.append(row)
        # Means compare successful jobs only; failed/cancelled charges remain in total.
        good = [j for j in rows if j["status"] == "DONE" and j["actual_ru"] is not None]
        actual = [j["actual_ru"] for j in rows if j["actual_ru"] is not None]
        matched = [j for j in good if j["estimated_ru"] is not None]
        rec = dict(
            **key,
            planned_training_jobs=m.get("train_count"),
            submitted_training_jobs=len(rows),
            completed_training_jobs=sum(j["status"] == "DONE" for j in rows),
            jobs_with_final_ru=len(actual),
            successful_jobs_with_ru=len(good),
            recorded_training_ru=sum(actual) if actual else None,
            mean_actual_ru=mean([j["actual_ru"] for j in good]),
            estimated_training_jobs=len(estimates),
            mean_estimated_ru=mean(list(estimates.values())),
            legacy_seconds_jobs=sum(
                j["usage_source"] == "legacy_quantum_seconds" for j in rows
            ),
            mean_legacy_quantum_seconds=mean(
                [
                    j["reported_seconds"]
                    for j in rows
                    if j["status"] == "DONE"
                    and j["usage_source"] == "legacy_quantum_seconds"
                ]
            ),
            matched_jobs=len(matched),
            matched_mean_actual_ru=mean([j["actual_ru"] for j in matched]),
            matched_mean_estimated_ru=mean([j["estimated_ru"] for j in matched]),
            compiled_training_circuits=len(compiled),
        )
        for stage in ("bound", "simplified", "isa"):
            for field in ("depth", "two_qubit_gates"):
                rec[f"mean_{stage}_{field}"] = mean(
                    [number(s.get(stage, {}).get(field)) for s in compiled]
                )
        rec["mean_compile_cpu_seconds"] = mean(
            [number(s.get("compile_cpu_seconds")) for s in compiled]
        )
        rec["mean_compile_wall_seconds"] = mean(
            [number(s.get("compile_wall_seconds")) for s in compiled]
        )
        summaries.append(rec)
        pd.DataFrame(jobs).to_csv(out / "per_job_resources.csv", index=False)
        pd.DataFrame(summaries).to_csv(out / "resource_summary.csv", index=False)
    if not summaries:
        raise SystemExit("No real experiment manifests found under " + str(a.data_root))
    df = pd.DataFrame(summaries)
    for col, label in [
        ("mean_actual_ru", "Mean RU / successful training job"),
        ("recorded_training_ru", "Recorded RU (partial sums possible)"),
        ("successful_jobs_with_ru", "Successful jobs with final RU"),
        ("mean_estimated_ru", "Mean estimated RU / training job"),
        ("mean_legacy_quantum_seconds", "Mean legacy quantum seconds / successful job"),
        ("mean_isa_depth", "Mean ISA depth"),
        ("mean_bound_depth", "Mean bound depth"),
        ("mean_isa_two_qubit_gates", "Mean ISA two-qubit gates"),
        ("mean_bound_two_qubit_gates", "Mean bound two-qubit gates"),
        ("mean_compile_cpu_seconds", "Mean compilation CPU seconds / sample"),
        ("mean_compile_wall_seconds", "Mean compilation wall seconds / sample"),
    ]:
        plot(df, col, label, out)
    paired = df[df.matched_jobs > 0]
    if not paired.empty:
        fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
        for (b, account), g in paired.groupby(["backend", "account"]):
            ax.scatter(
                g.matched_mean_estimated_ru,
                g.matched_mean_actual_ru,
                label=f"{b} ({account})",
            )
        upper = max(
            paired.matched_mean_estimated_ru.max(), paired.matched_mean_actual_ru.max()
        )
        ax.plot([0, upper], [0, upper], "--", label="Equal usage")
        ax.set(
            xlabel="Mean estimated RU / matched successful job",
            ylabel="Mean actual RU / matched successful job",
        )
        ax.legend()
        save(fig, out / "estimated_vs_actual_ru.png")
    print(f"Resource tables and plots: {out}", flush=True)


if __name__ == "__main__":
    main()

