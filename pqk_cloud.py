"""IBM cloud dry-run estimation."""

import csv
import json
import math
import time
from importlib.metadata import version
from pathlib import Path

from pqk_common import file_hash, config_id, comparison_path

PAYLOAD_FILES = ("circuits.qpy", "observables.json", "estimator_options.json")
DRY_TAG = "CAPSTONE_PQK_DRY_RUN"


def fingerprint(run, rows):
    return {
        f"{split}_{index:04d}": {
            name: file_hash(run / "circuits" / f"{split}_{index:04d}" / name)
            for name in PAYLOAD_FILES
        }
        for split, index, _ in rows
    }


def validate_cache(run, rows):
    state = json.loads((run / "dry-run" / "manifest.json").read_text())
    if state["payload_sha256"] != fingerprint(run, rows):
        raise RuntimeError(
            f"Dry-run payloads no longer match archived circuits: {run}. Use a new data root to recompile/re-estimate."
        )
    return state


def write_csv(path, rows, fields):
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with tmp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def is_usage_auth_failure(exc):
    # This endpoint is called before the job POST. Only this exact failure
    # is safe to retry without reconciling an uncertain remote submission.
    message = str(exc)
    return (
        type(exc).__name__ == "IBMNotAuthorizedError"
        and "401" in message
        and "/api/v1/instances/usage" in message
    )


def reconnect(account, backend_name):
    from qiskit_ibm_runtime import QiskitRuntimeService
    from pqk_common import account_service

    service = account_service(account, QiskitRuntimeService)
    return service, service.backend(backend_name)


def collect_usage(job):
    # Result is randomized by design. Discard it, and never archive projections.
    job.result()
    # A successful result can precede the final usage calculation. Treat zero
    # as unresolved, not as a free estimate, for these nonempty workloads.
    for attempt in range(12):
        seconds = float(job.usage(partial=False))
        ru = float(job.usage(partial=False, resource_units=True))
        if math.isfinite(seconds) and math.isfinite(ru) and seconds > 0 and ru > 0:
            return seconds, ru
        if attempt < 11:
            time.sleep(5)
    raise RuntimeError("Final nonzero provider usage not yet available")


def report(run, state, write_json):
    folder = run / "dry-run"
    rows = state["jobs"]
    good = [x for x in rows if x.get("status") == "estimated"]
    n = state["planned_jobs"]
    total_ru = sum(x["estimated_ru"] for x in good)
    total_sec = sum(x["estimated_qpu_seconds"] for x in good)
    complete = len(good) == n and len(rows) == n and state.get("inflight") is None
    summary = {
        "qubits": state["qubits"],
        "reps": state["reps"],
        "backend": state["backend"],
        "account_alias": state["account_alias"],
        "planned_jobs": n,
        "submitted_dry_jobs": len(rows),
        "estimated_jobs": len(good),
        "complete": complete,
        "estimated_ru": total_ru if complete else None,
        "estimated_qpu_seconds": total_sec if complete else None,
        "partial_estimated_ru": total_ru if good else None,
        "partial_estimated_qpu_seconds": total_sec if good else None,
        "source": "IBM cloud dry-run job.usage(partial=False, resource_units=True)",
        "note": "No QPU execution; estimates are not a reservation or a spending limit.",
    }
    write_csv(
        folder / "per_job_usage.csv",
        rows,
        [
            "split",
            "index",
            "job_id",
            "batch_id",
            "status",
            "estimated_ru",
            "estimated_qpu_seconds",
            "submitted_at_utc",
            "estimated_at_utc",
            "error_type",
        ],
    )
    write_json(folder / "summary.json", summary)
    print(
        f"q={state['qubits']} r={state['reps']}: {len(good)}/{n} estimates, "
        f"{total_ru:.6g} RU {'(complete)' if complete else '(partial sum only)'}",
        flush=True,
    )
    return summary


def run_cloud(
    args,
    run,
    m,
    rows,
    backend,
    service,
    make_estimator,
    load_pubs,
    Batch,
    write_json,
    utcnow,
):
    folder = run / "dry-run"
    folder.mkdir(exist_ok=True)
    path = folder / "manifest.json"
    if path.exists():
        state = validate_cache(run, rows)
        if (
            state["backend"],
            state["account_alias"],
            state["qubits"],
            state["reps"],
        ) != (
            m["backend"],
            m["account_alias"],
            m["num_qubits"],
            m["feature_map"]["reps"],
        ):
            raise RuntimeError("Dry-run manifest identity mismatch")
        if state.get("inflight"):
            raise RuntimeError(
                f"Uncertain previous mock submission: {path}. Reconcile mock ID before continuing; no real jobs submitted."
            )
    else:
        state = {
            "schema": "pqk-cloud-dry-run-v1",
            "backend": m["backend"],
            "account_alias": m["account_alias"],
            "qubits": m["num_qubits"],
            "reps": m["feature_map"]["reps"],
            "planned_jobs": len(rows),
            "created_at_utc": utcnow(),
            "runtime_version": version("qiskit-ibm-runtime"),
            "qiskit_version": version("qiskit"),
            "payload_sha256": fingerprint(run, rows),
            "job_tag": DRY_TAG,
            "jobs": [],
            "batches": {},
            "inflight": None,
        }
        write_json(path, state)
    known = {(j["split"], j["index"]) for j in state["jobs"]}
    if len(known) != len(state["jobs"]):
        raise RuntimeError("Duplicate mock rows")
    expected = {(s, i) for s, i, _ in rows}
    if not known <= expected or state["planned_jobs"] != len(rows):
        raise RuntimeError("Dry-run workload mismatch")

    # Submit all independent mock jobs first, then collect. Each submission is
    # explicitly dry_run=True, with no fallback to real execution on failure.
    def submit(split, index, mode):
        circuit_dir = run / "circuits" / f"{split}_{index:04d}"
        pubs = load_pubs(circuit_dir)
        nonlocal service, backend
        for attempt in range(2):
            # Always individual job mode, never a physical-backend batch.
            estimator = make_estimator(
                circuit_dir,
                split,
                backend,
                [DRY_TAG, config_id(m["num_qubits"], m["feature_map"]["reps"])],
            )
            state["inflight"] = {
                "split": split,
                "index": index,
                "started_at_utc": utcnow(),
            }
            write_json(path, state)
            try:
                job = estimator.run(pubs, dry_run=True)
                break
            except Exception as exc:
                if not is_usage_auth_failure(exc):
                    raise  # Ambiguous failures retain the in-flight marker.
                # The usage preflight failed before job creation, so no job
                # ID exists for this attempt. Persist that fact before retry.
                state.setdefault("rejected_preflights", []).append(
                    {
                        **state["inflight"],
                        "error_type": type(exc).__name__,
                        "http_status": 401,
                    }
                )
                state["inflight"] = None
                write_json(path, state)
                if attempt:
                    raise
                print(
                    "IBM usage authentication failed; reconnecting once with the saved account.",
                    flush=True,
                )
                service, backend = reconnect(m["account_alias"], m["backend"])
        batch_id = None
        entry = {
            "split": split,
            "index": index,
            "job_id": job.job_id(),
            "batch_id": batch_id,
            "status": "submitted",
            "submitted_at_utc": utcnow(),
        }
        state["jobs"].append(entry)
        if batch_id is not None:
            ids = state["batches"].setdefault(split, [])
            if batch_id not in ids:
                ids.append(batch_id)
        state["inflight"] = None
        write_json(path, state)
        print(f"DRY {split}_{index:04d}: {entry['job_id']}", flush=True)

    try:
        for split in ("demo", "train", "test"):
            pending = [i for s, i, _ in rows if s == split and (s, i) not in known]
            if not pending:
                continue
            # Use individual job mode for all dry runs. Runtime redirects the
            # real backend to its mock counterpart; a batch tied to the real
            # backend can reject that redirected job (HTTP 400, code 1373).
            # Keep the real backend for target validation, and dry_run=True
            # in submit(). Do not open a real-backend batch here.
            for index in pending:
                submit(split, index, backend)
        if not args.dry_run_submit_only:
            for entry in state["jobs"]:
                if entry.get("status") == "estimated":
                    continue
                try:
                    job = service.job(entry["job_id"])
                    seconds, ru = collect_usage(job)
                    entry.update(
                        status="estimated",
                        estimated_qpu_seconds=seconds,
                        estimated_ru=ru,
                        estimated_at_utc=utcnow(),
                    )
                    entry.pop("error_type", None)
                    print(
                        f"DRY {entry['split']}_{entry['index']:04d}: {ru:.6g} RU ({seconds:.6g} s)",
                        flush=True,
                    )
                except Exception as exc:
                    # Save only the exception type; avoid accidental credential disclosure.
                    entry.update(status="unresolved", error_type=type(exc).__name__)
                    print(
                        f"DRY {entry['job_id']}: estimate unavailable ({type(exc).__name__})",
                        flush=True,
                    )
                write_json(path, state)
    finally:
        summary = report(run, state, write_json)
    return summary


def matrix_summary(args, summaries, write_json):
    folder = comparison_path(args) / "dry-run"
    folder.mkdir(parents=True, exist_ok=True)
    fields = [
        "qubits",
        "reps",
        "backend",
        "account_alias",
        "planned_jobs",
        "submitted_dry_jobs",
        "estimated_jobs",
        "complete",
        "estimated_ru",
        "estimated_qpu_seconds",
        "partial_estimated_ru",
        "partial_estimated_qpu_seconds",
    ]
    write_csv(folder / "matrix_usage.csv", summaries, fields)
    complete = len(summaries) == len(args.qubits) * len(args.reps) and all(
        s["complete"] for s in summaries
    )
    partial_ru = sum(s["partial_estimated_ru"] or 0 for s in summaries)
    partial_seconds = sum(s["partial_estimated_qpu_seconds"] or 0 for s in summaries)
    count = sum(s["estimated_jobs"] for s in summaries)
    summary = {
        "complete": complete,
        "configurations": summaries,
        "estimated_ru": partial_ru if complete else None,
        "estimated_qpu_seconds": partial_seconds if complete else None,
        "partial_estimated_ru": partial_ru if count else None,
        "partial_estimated_qpu_seconds": partial_seconds if count else None,
        "estimated_jobs": count,
        "planned_jobs": sum(s["planned_jobs"] for s in summaries),
    }
    write_json(folder / "matrix_usage.json", summary)
    print(
        f"Matrix {'complete' if complete else 'incomplete'}: {count}/{summary['planned_jobs']} estimated jobs; {partial_ru:.6g} RU {'total' if complete else 'partial sum only'}. {folder}",
        flush=True,
    )
    # Optional plotting, never prevents the resource CSV/JSON from being saved.
    good = [s for s in summaries if s["complete"]]
    if good:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(max(6, min(20, len(good) * 0.65)), 4))
            ax.bar(
                [config_id(s["qubits"], s["reps"]) for s in good],
                [s["estimated_ru"] for s in good],
            )
            ax.set_ylabel("Estimated resource units (RU)")
            ax.set_xlabel("Circuit configuration")
            ax.set_title("IBM cloud dry-run: complete configurations only")
            ax.tick_params(axis="x", labelrotation=45)
            fig.tight_layout()
            images = folder / "images"
            images.mkdir(exist_ok=True)
            fig.savefig(images / "estimated_ru.png", dpi=300)
            plt.close(fig)
        except Exception as exc:
            print(f"Optional RU plot unavailable ({type(exc).__name__})", flush=True)
