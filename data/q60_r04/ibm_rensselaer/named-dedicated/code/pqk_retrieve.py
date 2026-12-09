"""Shared retrieval/analysis adapted from the original tutorial and depth scripts."""

import argparse
import os
import resource
from pqk_common import (
    parse_args,
    experiment_path,
    comparison_path,
    account_service,
    cpu_count,
    file_hash,
    file_lock,
)
import hashlib
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from enum import Enum
import traceback
import json
import platform
from importlib.metadata import distributions
import sys
import time
from pathlib import Path
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import inv, sqrtm
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC
from qiskit import qpy
from qiskit_ibm_runtime import QiskitRuntimeService, RuntimeDecoder, RuntimeEncoder
from tqdm import tqdm


DPI = 300
C_RANGE = [0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 4.0, 6.0, 8.5, 10.75, 14.0, 20, 50, 100]
GAMMA_RANGE = [0.001, 0.005, 0.007, 0.01, 0.02, 0.03, 0.04, 0.05, 0.1, 0.5, 1.0]


def environment_info():
    """Record installed versions without requiring pip or any package manager."""
    packages = sorted(
        f"{name}=={dist.version}"
        for dist in distributions()
        if (name := dist.metadata.get("Name")) and dist.version
    )
    return "\n".join([sys.version, platform.platform(), *packages]) + "\n"


def utcnow():
    return datetime.now(timezone.utc).isoformat()


class ArchiveEncoder(RuntimeEncoder):
    """For auxiliary metadata only; retain typed fields when possible.

    Unsupported objects are represented explicitly, never silently discarded.
    Numeric estimator data is saved separately without this lossy fallback.
    """

    def default(self, obj):
        try:
            return super().default(obj)
        except TypeError:
            pass
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, Enum):
            return obj.value
        if isinstance(obj, Mapping):
            return dict(obj)
        for name in ("model_dump", "to_dict", "dict", "_asdict"):
            method = getattr(obj, name, None)
            if callable(method):
                try:
                    value = method()
                    if isinstance(value, Mapping):
                        return dict(value)
                except Exception:
                    pass
        if is_dataclass(obj) and not isinstance(obj, type):
            return asdict(obj)
        type_name = f"{type(obj).__module__}.{type(obj).__qualname__}"
        fields = {
            k: v
            for k, v in getattr(obj, "__dict__", {}).items()
            if not k.startswith("_")
        }
        for cls in type(obj).__mro__:
            slots = getattr(cls, "__slots__", ())
            for key in (slots,) if isinstance(slots, str) else slots:
                if not key.startswith("_") and hasattr(obj, key):
                    fields[key] = getattr(obj, key)
        if fields:
            return {"archive_object_type": type_name, "fields": fields}
        return {"archive_object_type": type_name, "unavailable": "unsupported object"}


def write_json(path, value, encoder=RuntimeEncoder):
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(value, f, cls=encoder, indent=2)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def read_json(path, runtime=False):
    with path.open(encoding="utf-8") as f:
        return json.load(f, cls=RuntimeDecoder) if runtime else json.load(f)


def optional(path, fetch):
    """Best-effort metadata archival: a failure never invalidates the EVs."""
    try:
        value = fetch()
        if hasattr(value, "to_dict"):
            value = value.to_dict()
        write_json(path, value, encoder=ArchiveEncoder)
    except Exception as exc:
        print(
            f"Metadata unavailable: {path.name}: {type(exc).__name__}: {exc}",
            flush=True,
        )
        try:
            write_json(path, {"unavailable": type(exc).__name__, "error": str(exc)})
        except Exception as log_exc:
            print(f"Could not save metadata error: {log_exc}", flush=True)


def validate_projections(values, n):
    values = np.asarray(values, dtype=float)
    if values.shape != (3, n) or not np.isfinite(values).all():
        raise ValueError(
            f"Expected finite projections of shape (3, {n}), got {values.shape}"
        )
    return values


def result_projections(result, n):
    if len(result) != 3:
        raise ValueError(f"Expected three PUBs, got {len(result)}")
    return validate_projections(
        [np.asarray(pub.data.evs, dtype=float) for pub in result], n
    )


def save_projections(folder, values):
    path = folder / "projections.npy"
    tmp = folder / "projections.npy.tmp"
    try:
        with tmp.open("wb") as f:
            np.save(f, values, allow_pickle=False)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def cached_projections(folder, n):
    """Read the new numeric cache, or migrate a valid old Runtime JSON cache."""
    errors = []
    path = folder / "projections.npy"
    if path.exists():
        try:
            return validate_projections(np.load(path, allow_pickle=False), n)
        except Exception as exc:
            errors.append(f"{path.name}: {exc}")
    path = folder / "result.json"
    if path.exists():
        try:
            values = result_projections(read_json(path, runtime=True), n)
            save_projections(folder, values)
            return values
        except Exception as exc:
            errors.append(f"{path.name}: {exc}")
    if errors:
        raise ValueError("; ".join(errors))
    return None


def archive_result(folder, result):
    """Save the full Runtime result, or a structured archive if it fails.

    The independent projections.npy has already been saved by the caller.
    All PUB data fields (including stds/ZNE arrays) are also attempted separately
    from metadata so a metadata serialization problem cannot hide them.
    """
    status = {"numeric_projections": "projections.npy"}
    try:
        write_json(folder / "result.json", result)
        status["runtime_result"] = "result.json"
    except Exception as exc:
        status["runtime_result_error"] = f"{type(exc).__name__}: {exc}"
        print(
            f"Full Runtime JSON unavailable for {folder.name}: {exc}; using separate data/metadata archives.",
            flush=True,
        )
        # Leave any older Runtime file intact for forensic recovery.
        optional(folder / "result_metadata.json", lambda: result.metadata)
        for i, pub in enumerate(result):
            # DataBin.items() is the public iterator of named result fields.
            optional(
                folder / f"pub_{i}_data.json", lambda pub=pub: dict(pub.data.items())
            )
            optional(folder / f"pub_{i}_metadata.json", lambda pub=pub: pub.metadata)
        status["fallback"] = (
            "See pub_*_data.json, pub_*_metadata.json and result_metadata.json; unsupported metadata may be represented as text. Not a RuntimeDecoder round trip."
        )
    optional(folder / "archive_status.json", lambda: status)


def collect(run, manifest, selected, completed_only=False, offline=False):
    service = None
    failures = {}
    n = manifest["num_qubits"]
    counts = {"cached": 0, "retrieved": 0, "failed": 0, "pending": 0}
    for item in tqdm(manifest["jobs"], desc="Retrieving recorded jobs"):
        jid = item["job_id"]
        if jid not in selected:
            continue
        folder = run / "results" / jid
        folder.mkdir(parents=True, exist_ok=True)
        stage = "checking cache"
        try:
            try:
                cached = cached_projections(folder, n)
            except Exception as exc:
                print(f"Invalid cache for {jid}; retrieving again: {exc}", flush=True)
                cached = None
            if cached is not None:
                counts["cached"] += 1
                continue
            if offline:
                counts["pending"] += 1
                continue
            stage = "connecting to IBM / fetching job"
            if service is None:
                service = account_service(
                    manifest.get("account_alias"), QiskitRuntimeService
                )
            job = service.job(jid)
            stage = "checking backend"
            backend = job.backend()
            if backend.name != manifest["backend"]:
                raise ValueError(f"Unexpected backend: {backend.name}")
            if completed_only:
                stage = "checking status"
                status = job.status()
                status = str(getattr(status, "name", status)).upper().split(".")[-1]
                if status not in {"DONE", "ERROR", "CANCELLED", "CANCELED"}:
                    counts["pending"] += 1
                    continue
            stage = "job.result()"
            result = job.result()
            stage = "extracting expectation values"
            values = result_projections(result, n)
            stage = "saving numerical projections"
            save_projections(folder, values)
        except Exception as exc:
            counts["failed"] += 1
            failures[jid] = f"{stage}: {type(exc).__name__}: {exc}"
            print(f"Could not retrieve {jid}: {failures[jid]}", flush=True)
            optional(
                folder / "retrieval_error.json",
                lambda: {
                    "stage": stage,
                    "error": failures[jid],
                    "traceback": traceback.format_exc(),
                },
            )
            continue
        counts["retrieved"] += 1
        (folder / "retrieval_error.json").unlink(missing_ok=True)
        # Independently cache the returned standard errors, when present.
        optional(
            folder / "standard_errors.json",
            lambda: [np.asarray(pub.data.stds, dtype=float).tolist() for pub in result],
        )
        # None of the following archival work is required for the classifier.
        try:
            archive_result(folder, result)
        except Exception as exc:
            print(f"Result archival warning for {jid}: {exc}", flush=True)
        optional(folder / "metrics.json", lambda: job.metrics())
        # Original PUB circuits, observables and settings are archived locally.
        # Do not dump job.inputs, which could contain provider-specific fields.
        optional(folder / "execution_calibration.json", lambda: job.properties())
        optional(
            folder / "job_metadata.json",
            lambda: {
                "job_id": jid,
                "backend": manifest["backend"],
                "creation_date": job.creation_date,
                "session_id": job.session_id,
                "tags": job.tags,
                "status": job.status(),
                "retrieved_at_utc": utcnow(),
            },
        )
        print(f"Retrieved {jid}: {values.shape} expectation values saved", flush=True)
    write_json(run / "analysis" / "retrieval_failures.json", failures)
    write_json(run / "analysis" / "retrieval_counts.json", counts)
    print(
        f"Retrieval summary: {counts['retrieved']} newly retrieved, {counts['cached']} cached, {counts['failed']} failed, {counts['pending']} pending.",
        flush=True,
    )
    return failures


def savefig(fig, path):
    fig.savefig(path, dpi=DPI, format="png", bbox_inches="tight")
    plt.close(fig)


def plot_circuit(circuit, path, style):
    # Keep the complete circuit as QPY. Shrink overview diagrams to avoid
    # exceeding raster limits for 60 qubits x 24 repetitions.
    fig = circuit.draw(output="mpl", style=style, fold=-1, idle_wires=False, scale=0.25)
    w, h = fig.get_size_inches()
    if max(w, h) > 48:
        fig.set_size_inches(w * 48 / max(w, h), h * 48 / max(w, h))
    fig.savefig(path, dpi=DPI, format="png")
    plt.close(fig)


def circuit_plots(run, manifest, skip_diagrams=False):
    images = run / "images"
    # Circuit diagrams are the original tutorial's only figures (excluding
    # its optional, unused Heisenberg embedding).
    with (run / "circuits" / "feature_map.qpy").open("rb") as f:
        qc = qpy.load(f)[0]
    try:
        if not skip_diagrams:
            plot_circuit(qc.decompose(), images / "01_feature_map.png", "iqp")
    except Exception as exc:
        write_json(
            run / "analysis" / "feature_map_plot_error.json", {"error": str(exc)}
        )
        print(f"Feature map diagram unavailable: {exc}")
    rows = []
    for j in manifest["jobs"]:
        folder = run / j["circuit_dir"]
        stats = read_json(folder / "resources.json")
        for stage in ("bound", "simplified", "isa"):
            rows.append(
                {
                    "split": j["split"],
                    "index": j["index"],
                    "job_id": j["job_id"],
                    "stage": stage,
                    **stats[stage],
                    "compile_cpu_seconds": stats["compile_cpu_seconds"],
                    "compile_wall_seconds": stats["compile_wall_seconds"],
                }
            )
        if not skip_diagrams and j["split"] in ("train", "demo") and j["index"] == 0:
            with (folder / "circuits.qpy").open("rb") as f:
                _, _, isa = qpy.load(f)
            try:
                plot_circuit(
                    isa, images / "02_transpiled_first_train_circuit.png", "clifford"
                )
            except Exception as exc:
                write_json(
                    run / "analysis" / "demo_circuit_plot_error.json",
                    {"error": str(exc)},
                )
                print(f"Transpiled circuit diagram unavailable: {exc}")
    if not rows:
        return
    resources = pd.DataFrame(rows)
    resources.to_csv(run / "analysis" / "circuit_resources.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, field, label in zip(
        axes, ("depth", "two_qubit_gates"), ("Circuit depth", "Two-qubit gate count")
    ):
        vals = [
            resources.loc[resources.stage == s, field].to_numpy()
            for s in ("bound", "simplified", "isa")
        ]
        ax.boxplot(vals)
        ax.set_xticks([1, 2, 3], ["Bound", "Simplified", "ISA"])
        ax.set_ylabel(label)
    fig.tight_layout()
    savefig(fig, images / "03_circuit_resources.png")


def load_projections(run, manifest):
    """Reconstruct IBM's exact (sample, basis, qubit) order from the manifest."""
    n = manifest["num_qubits"]
    by_split = {s: {} for s in ("demo", "train", "test")}
    for j in manifest["jobs"]:
        folder = run / "results" / j["job_id"]
        try:
            values = cached_projections(folder, n)
        except Exception as exc:
            print(f"Skipping invalid cache for {j['job_id']}: {exc}", flush=True)
            continue
        if values is None:
            continue
        if j["index"] in by_split[j["split"]]:
            raise ValueError("Duplicate dataset row in manifest")
        by_split[j["split"]][j["index"]] = values
    return by_split


def model_complexity(kernel, labels, regularization):
    # IBM tutorial uses predicted training labels (not true training labels).
    ki = inv(kernel + regularization * np.eye(len(kernel)))
    pred_matrix = np.outer(labels, labels)
    first = regularization * np.sqrt(np.sum((ki @ ki) * pred_matrix) / len(kernel))
    second = np.sqrt(np.sum((ki @ kernel @ ki) * pred_matrix) / len(kernel))
    return float(first + second)


def analyze(
    run, train, test, ytrain, ytest, projections_train, projections_test, workers=1
):
    """The same SVC, grid, weighted-F1 CV, and appendix formulas as IBM."""
    out, images = run / "analysis", run / "images"
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    # Tutorial reshapes the (sample, basis, qubit) array to a 2D feature matrix.
    pt = projections_train.reshape(len(train), -1)
    pe = projections_test.reshape(len(test), -1)
    np.savez_compressed(
        out / "projections.npz", train=projections_train, test=projections_test
    )
    np.savetxt(out / "projections_train.csv", pt)
    np.savetxt(out / "projections_test.csv", pe)
    grid = dict(C=C_RANGE, gamma=GAMMA_RANGE)
    fitted = {}
    for name, a, b in (("quantum", pt, pe), ("classical", train, test)):
        gs = GridSearchCV(
            SVC(kernel="rbf"),
            grid,
            cv=StratifiedKFold(n_splits=10),
            verbose=1,
            n_jobs=workers,
            pre_dispatch=workers,
            scoring="f1_weighted",
        )
        gs.fit(a, ytrain)
        model = gs.best_estimator_
        pred = model.predict(b)
        fitted[name] = (gs, model, pred)
        pd.DataFrame(gs.cv_results_).to_csv(
            out / f"{name}_grid_search.csv", index=False
        )
        pd.DataFrame({"label": ytest, "prediction": pred}).to_csv(
            out / f"{name}_predictions.csv", index=False
        )
        print(
            f"{name}: {gs.best_params_}; CV weighted F1={gs.best_score_:.4f}; test accuracy={model.score(b, ytest):.4f}"
        )
    gq, q, qp = fitted["quantum"]
    gc, c, cp = fitted["classical"]
    Kc = rbf_kernel(train, train, gamma=gc.best_params_["gamma"])
    Kq = rbf_kernel(pt, pt, gamma=gq.best_params_["gamma"])
    lc, lq = 1 / gc.best_params_["C"], 1 / gq.best_params_["C"]
    # Exact tutorial convention: NumPy's infinity norm (maximum absolute row sum).
    # This is not silently replaced with a spectral norm.
    sc, sq = sqrtm(Kc), sqrtm(Kq)
    ci = inv(Kc + lc * np.eye(len(Kc)))
    geometric = float(np.sqrt(np.linalg.norm(sq @ sc @ ci @ ci @ sc @ sq, ord=np.inf)))
    mc = model_complexity(Kc, c.predict(train), lc)
    mq = model_complexity(Kq, q.predict(pt), lq)
    Kct = rbf_kernel(test, train, gamma=gc.best_params_["gamma"])
    Kqt = rbf_kernel(pe, pt, gamma=gq.best_params_["gamma"])
    np.savez_compressed(
        out / "kernels.npz",
        classical_train=Kc,
        quantum_train=Kq,
        classical_test_train=Kct,
        quantum_test_train=Kqt,
    )
    summary = {
        "geometric_separation_tutorial_infinity_norm": geometric,
        "sqrt_training_count": float(np.sqrt(len(train))),
        "classical_model_complexity": mc,
        "quantum_model_complexity": mq,
        "geometric_norm_note": "Matches tutorial code: maximum absolute row sum, not operator spectral norm.",
    }
    for name, gs, model, pred, b in (
        ("quantum", gq, q, qp, pe),
        ("classical", gc, c, cp, test),
    ):
        summary[name] = {
            "best_params": gs.best_params_,
            "cv_weighted_f1": float(gs.best_score_),
            "test_accuracy": float(model.score(b, ytest)),
            "test_weighted_f1": float(f1_score(ytest, pred, average="weighted")),
            "confusion_matrix": confusion_matrix(ytest, pred, labels=[-1, 1]).tolist(),
        }
    summary["analysis_wall_seconds"] = time.perf_counter() - start_wall
    summary["analysis_cpu_seconds"] = time.process_time() - start_cpu
    summary["analysis_cpu_note"] = (
        "Parent process CPU time only; parallel grid-search worker CPU time not included."
    )
    summary["worker_limit"] = workers
    summary["analysis_process_peak_rss_kib_linux"] = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform.startswith("linux")
        else None
    )
    summary["analysis_child_peak_rss_kib_linux"] = (
        resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        if sys.platform.startswith("linux")
        else None
    )
    summary["slurm_job_id"] = os.environ.get("SLURM_JOB_ID")
    summary["gpu_used"] = False
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    # Additional plots, purely visualizing the tutorial's computed quantities.
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(2)
    ax.bar(
        x - 0.18,
        [summary[s]["cv_weighted_f1"] for s in ("classical", "quantum")],
        0.36,
        label="CV weighted F1",
    )
    ax.bar(
        x + 0.18,
        [summary[s]["test_accuracy"] for s in ("classical", "quantum")],
        0.36,
        label="Test accuracy",
    )
    ax.set_xticks(x, ["Classical RBF", "Projected quantum"])
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.set_ylabel("Score")
    savefig(fig, images / "05_classifier_comparison.png")
    for filename, matrices in (
        ("06_training_kernels.png", (Kc, Kq)),
        ("07_test_train_kernels.png", (Kct, Kqt)),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for ax, matrix, title in zip(
            axes, matrices, ("Classical RBF", "Projected quantum")
        ):
            im = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis", aspect="auto")
            ax.set(title=title, xlabel="Training sample", ylabel="Sample")
        fig.colorbar(im, ax=axes, label="Kernel value")
        savefig(fig, images / filename)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
    for ax, pred, title in zip(axes, (cp, qp), ("Classical", "Projected quantum")):
        cm = confusion_matrix(ytest, pred, labels=[-1, 1])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="black" if cm[i, j] < cm.max() * 0.65 else "white",
                )
        ax.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=[-1, 1],
            yticklabels=[-1, 1],
            xlabel="Predicted",
            ylabel="Actual",
            title=title,
        )
    savefig(fig, images / "08_confusion_matrices.png")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].bar(["Classical", "Quantum"], [mc, mq])
    axes[0].set_ylabel("Model complexity")
    axes[1].bar(["Geometric separation", "sqrt(N)"], [geometric, np.sqrt(len(train))])
    axes[1].set_ylabel("Tutorial metric")
    fig.tight_layout()
    savefig(fig, images / "09_appendix_metrics.png")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    for ax, gs, title in zip(axes, (gc, gq), ("Classical", "Projected quantum")):
        df = (
            pd.DataFrame(gs.cv_results_)
            .pivot(index="param_C", columns="param_gamma", values="mean_test_score")
            .reindex(index=C_RANGE, columns=GAMMA_RANGE)
        )
        im = ax.imshow(
            df.to_numpy(), aspect="auto", origin="lower", vmin=0, vmax=1, cmap="viridis"
        )
        ax.set(
            xticks=range(len(GAMMA_RANGE)),
            xticklabels=[str(v) for v in GAMMA_RANGE],
            yticks=range(len(C_RANGE)),
            yticklabels=[str(v) for v in C_RANGE],
            xlabel="Gamma",
            ylabel="C",
            title=title,
        )
        ax.tick_params(axis="x", labelrotation=60)
    fig.colorbar(im, ax=axes, label="Mean CV weighted F1")
    savefig(fig, images / "10_grid_search.png")
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), layout="constrained")
    for ax, a, title in zip(
        axes, (pt, pe), ("Training projections", "Test projections")
    ):
        lim = max(1.0, float(np.abs(a).max()))
        im = ax.imshow(a, aspect="auto", cmap="coolwarm", vmin=-lim, vmax=lim)
        ax.set(title=title, xlabel="Pauli feature (X, Y, Z blocks)", ylabel="Sample")
        fig.colorbar(im, ax=ax, label="Expectation value")
    savefig(fig, images / "11_projected_features.png")


FIXED_GAMMA = 1.0  # Predeclared common kernel bandwidth for cross-depth diagnostics.


def feature_diagnostics(projections, labels, optimized_gamma):
    """Compare data-dependent features, not just their mean magnitudes."""
    p = np.asarray(projections, dtype=float)
    x = p.reshape(len(p), -1)
    norms2 = np.sum(p * p, axis=1)  # sample x logical qubit
    purity = (1 + norms2) / 2  # estimate, not necessarily physical after ZNE
    dist = np.sum((x[:, None, :] - x[None, :, :]) ** 2, axis=-1)
    off = ~np.eye(len(x), dtype=bool)
    same = (labels[:, None] == labels[None, :]) & off
    different = labels[:, None] != labels[None, :]
    target = np.outer(labels, labels)

    def center(k):
        return (
            k - k.mean(axis=0, keepdims=True) - k.mean(axis=1, keepdims=True) + k.mean()
        )

    target = center(target)
    out = {
        "mean_abs_ev": float(np.abs(p).mean()),
        "mean_feature_variance": float(x.var(axis=0).mean()),
        "mean_pairwise_squared_distance_per_feature": float(
            dist[off].mean() / x.shape[1]
        ),
        "mean_local_purity_proxy": float(purity.mean()),
        "fraction_unphysical_bloch_vectors": float((norms2 > 1 + 1e-9).mean()),
        "fixed_gamma": FIXED_GAMMA,
        "optimized_gamma": float(optimized_gamma),
    }
    for name, gamma in (
        ("fixed", FIXED_GAMMA),
        ("optimized", optimized_gamma),
        ("per_feature", 1.0 / x.shape[1]),
    ):
        k = rbf_kernel(x, x, gamma=gamma)
        kc = center(k)
        denom = np.linalg.norm(kc) * np.linalg.norm(target)
        eig = np.clip(np.linalg.eigvalsh(k), 0, None)
        out.update(
            {
                f"{name}_kernel_offdiag_mean": float(k[off].mean()),
                f"{name}_kernel_offdiag_variance": float(k[off].var()),
                f"{name}_kernel_within_class_mean": float(k[same].mean()),
                f"{name}_kernel_between_class_mean": float(k[different].mean()),
                f"{name}_kernel_centered_alignment": float(np.sum(kc * target) / denom)
                if denom > 1e-14
                else None,
                f"{name}_kernel_effective_rank": float(eig.sum() ** 2 / np.sum(eig**2)),
            }
        )
    return out


def job_resource_rows(run, manifest):
    rows = []

    def finite_number(value):
        try:
            x = float(value)
            return x if np.isfinite(x) else None
        except (ValueError, TypeError):
            return None

    def seconds_between(a, b):
        try:
            a, b = pd.Timestamp(a), pd.Timestamp(b)
            v = (b - a).total_seconds()
            return v if np.isfinite(v) and v >= 0 else None
        except Exception:
            return None

    for j in manifest["jobs"]:
        if j["split"] not in ("train", "test"):
            continue
        row = {"job_id": j["job_id"], "split": j["split"], "index": j["index"]}
        try:
            stats = read_json(run / j["circuit_dir"] / "resources.json")
            for stage in ("bound", "simplified", "isa"):
                for field in (
                    "depth",
                    "two_qubit_gates",
                    "two_qubit_depth",
                    "size",
                    "active_gate_qubits",
                ):
                    row[f"{stage}_{field}"] = stats[stage].get(field)
            for field in (
                "compile_wall_seconds",
                "compile_cpu_seconds",
                "bare_isa_duration_seconds",
                "process_peak_rss_kib_linux",
            ):
                row[field] = stats.get(field)
        except (OSError, ValueError, KeyError):
            pass
        try:
            metrics = read_json(run / "results" / j["job_id"] / "metrics.json")
            ts = metrics.get("timestamps") or {}
            usage = metrics.get("usage") or {}
            row["queue_seconds"] = seconds_between(ts.get("created"), ts.get("running"))
            row["running_wall_seconds"] = seconds_between(
                ts.get("running"), ts.get("finished")
            )
            # Keep legacy quantum_seconds and newer QPU charge time separate.
            row["quantum_seconds"] = finite_number(usage.get("quantum_seconds"))
            row["qpu_charge_time_seconds"] = finite_number(
                usage.get("qpu_charge_time_seconds")
            )
            row["circuits_execution_time_ns"] = finite_number(
                metrics.get("circuits_execution_time_ns")
            )
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(run / "analysis" / "job_resources.csv", index=False)
    out = {"recorded_classification_jobs": len(rows)}
    for field in (
        "bound_depth",
        "simplified_depth",
        "isa_depth",
        "isa_two_qubit_depth",
        "bound_two_qubit_gates",
        "simplified_two_qubit_gates",
        "isa_two_qubit_gates",
        "isa_active_gate_qubits",
        "bare_isa_duration_seconds",
    ):
        values = pd.to_numeric(
            df.get(field, pd.Series(dtype=float)), errors="coerce"
        ).dropna()
        out[f"mean_{field}"] = float(values.mean()) if len(values) else None
        out[f"{field}_available_jobs"] = len(values)
    for field in (
        "compile_wall_seconds",
        "compile_cpu_seconds",
        "queue_seconds",
        "running_wall_seconds",
        "quantum_seconds",
        "qpu_charge_time_seconds",
        "circuits_execution_time_ns",
    ):
        values = pd.to_numeric(
            df.get(field, pd.Series(dtype=float)), errors="coerce"
        ).dropna()
        out[f"sum_{field}"] = float(values.sum()) if len(values) else None
        out[f"{field}_available_jobs"] = len(values)
    return out


def load_data(run):
    with np.load(run / "data" / "encoded_data.npz", allow_pickle=False) as data:
        return tuple(
            data[k] for k in ("train_data", "test_data", "train_labels", "test_labels")
        )


def demo_plot(run, projections):
    if 0 not in projections["demo"]:
        return
    a = projections["demo"][0]
    fig, ax = plt.subplots(figsize=(10, 4))
    for basis, values in zip("XYZ", a):
        ax.plot(range(a.shape[1]), values, marker=".", label=basis)
    ax.set(
        xlabel="Observable index (logical qubit n-1 to 0)",
        ylabel="Expectation value",
        title="Demonstration Pauli expectations",
    )
    ax.legend()
    savefig(fig, run / "images" / "04_demo_expectations.png")


def compare(run, rows, widths, reps):
    df = pd.DataFrame(rows).sort_values(["qubits", "reps"])
    df.to_csv(run / "analysis" / "matrix_summary.csv", index=False)
    write_json(run / "analysis" / "matrix_summary.json", rows, encoder=ArchiveEncoder)
    # Each field gets width and repetition slices; absent cells remain blank.
    fields = [
        ("quantum_test_accuracy", "Quantum test accuracy"),
        ("classical_test_accuracy", "Matched classical test accuracy"),
        ("quantum_cv_weighted_f1", "Quantum CV weighted F1"),
        ("accuracy_gap", "Quantum minus classical test accuracy"),
        ("mean_bound_depth", "Mean bound depth"),
        ("mean_simplified_depth", "Mean simplified depth"),
        ("mean_isa_depth", "Mean ISA depth"),
        ("mean_isa_two_qubit_depth", "Mean ISA two-qubit depth"),
        ("mean_bare_isa_duration_seconds", "Mean bare ISA circuit seconds"),
        ("analysis_cpu_seconds", "Analysis CPU seconds (parent)"),
        ("analysis_wall_seconds", "Analysis wall seconds"),
        ("analysis_peak_rss_kib_linux", "Analysis process peak RSS (KiB)"),
        ("mean_isa_two_qubit_gates", "Mean ISA two-qubit gates"),
        ("mean_abs_ev", "Mean absolute Pauli expectation"),
        ("mean_feature_variance", "Mean feature variance"),
        ("mean_local_purity_proxy", "Local purity proxy"),
        (
            "mean_pairwise_squared_distance_per_feature",
            "Mean squared distance per feature",
        ),
        ("fixed_kernel_offdiag_mean", "Kernel mean (gamma=1)"),
        ("fixed_kernel_offdiag_variance", "Kernel variance (gamma=1)"),
        ("fixed_kernel_centered_alignment", "Kernel alignment (gamma=1)"),
        ("per_feature_kernel_offdiag_mean", "Kernel mean (gamma=1/feature count)"),
        (
            "per_feature_kernel_centered_alignment",
            "Kernel alignment (gamma=1/feature count)",
        ),
        ("quantum_model_complexity", "Tutorial quantum model complexity"),
        ("fixed_kernel_effective_rank", "Kernel effective rank"),
        ("sum_compile_cpu_seconds", "Compilation CPU seconds (parent)"),
        ("sum_quantum_seconds", "Reported legacy quantum seconds"),
        ("sum_qpu_charge_time_seconds", "Reported QPU charge seconds"),
        ("sum_queue_seconds", "Sum of job queue seconds"),
    ]
    for field, label in fields:
        if field not in df:
            continue
        vals = pd.to_numeric(df[field], errors="coerce")
        if field.startswith("sum_"):
            available = field.removeprefix("sum_") + "_available_jobs"
            vals = vals.where(df[available] == df["recorded_classification_jobs"])
        if not vals.notna().any():
            continue
        frame = df.assign(metric=vals)
        pivot = frame.pivot(index="qubits", columns="reps", values="metric").reindex(
            index=widths, columns=reps
        )
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
        im = axes[0].imshow(pivot.to_numpy(dtype=float), aspect="auto", cmap="viridis")
        axes[0].set(
            xticks=range(len(pivot.columns)),
            xticklabels=pivot.columns,
            yticks=range(len(pivot.index)),
            yticklabels=pivot.index,
            xlabel="Repetitions",
            ylabel="Logical qubits",
            title=label,
        )
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                v = pivot.iloc[i, j]
                if pd.notna(v):
                    axes[0].text(
                        j,
                        i,
                        f"{v:.3g}",
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=8,
                    )
        fig.colorbar(im, ax=axes[0])
        for n, g in frame.groupby("qubits"):
            g = g.sort_values("reps")
            axes[1].plot(g.reps, g.metric, marker="o", label=f"{n}q")
        for r, g in frame.groupby("reps"):
            g = g.sort_values("qubits")
            axes[2].plot(g.qubits, g.metric, marker="o", label=f"r={r}")
        axes[1].set(xlabel="Repetitions", ylabel=label, title="Depth scaling")
        axes[2].set(xlabel="Logical qubits", ylabel=label, title="Width scaling")
        for ax in axes[1:]:
            ax.legend(fontsize=7)
            ax.grid(alpha=0.2)
        savefig(fig, run / "images" / f"{field}.png")


def main(tutorial=False):
    args = parse_args("retrieve", tutorial)
    workers = cpu_count(args.workers)
    root = comparison_path(args)
    for d in ("analysis", "images"):
        (root / d).mkdir(parents=True, exist_ok=True)
    with file_lock(root / ".retrieve.lock"):
        run_all(args, root, workers)


def run_all(args, root, workers):
    rows, status = [], []
    source_hashes = None
    encoded_by_width = {}
    for n in args.qubits:
        for r in args.reps:
            run = experiment_path(args, n, r)
            entry = {"qubits": n, "reps": r, "analysis_complete": False}
            status.append(entry)
            path = run / "manifest.json"
            if not path.exists():
                entry["status"] = "missing_manifest"
                print(f"Missing: {path}")
                continue
            # Same lock prevents simultaneous submit/retrieve or two readers writing caches.
            with file_lock(run / ".submit.lock"):
                m = read_json(path)
                if (
                    m.get("schema"),
                    m.get("backend"),
                    m.get("account_alias"),
                    m.get("num_qubits"),
                    m.get("feature_map", {}).get("reps"),
                    m.get("demo_only"),
                ) != (
                    "pqk-matrix-v1",
                    args.backend,
                    args.account,
                    n,
                    r,
                    args.demo_only,
                ):
                    raise ValueError(f"Manifest mismatch: {path}")
                if source_hashes is None:
                    source_hashes = m["source_hashes"]
                if source_hashes != m["source_hashes"]:
                    raise ValueError("Different raw datasets across configurations")
                if (
                    file_hash(run / "data" / "encoded_data.npz")
                    != m["encoded_data_sha256"]
                ):
                    raise ValueError(f"Encoded data changed: {run}")
                train, test, yt, ye = load_data(run)
                if n in encoded_by_width and not all(
                    np.array_equal(a, b)
                    for a, b in zip(encoded_by_width[n], (train, test, yt, ye))
                ):
                    raise ValueError(f"Different encodings at width {n}")
                encoded_by_width[n] = (train, test, yt, ye)
                (run / "analysis" / "retrieval_environment.txt").write_text(
                    environment_info()
                )
                failures = collect(
                    run,
                    m,
                    {j["job_id"] for j in m["jobs"]},
                    args.completed_only,
                    args.offline,
                )
                proj = load_projections(run, m)
                entry["retrieval_failures"] = len(failures)
                try:
                    circuit_plots(run, m, args.skip_circuit_plots)
                    demo_plot(run, proj)
                except Exception as exc:
                    print(f"Circuit/demo plot warning: {type(exc).__name__}: {exc}")
                if args.demo_only:
                    entry["analysis_complete"] = 0 in proj["demo"]
                    entry["status"] = (
                        "demo_complete"
                        if entry["analysis_complete"]
                        else "demo_pending"
                    )
                    if entry["analysis_complete"]:
                        np.save(
                            run / "analysis" / "demo_projections.npy",
                            proj["demo"][0],
                            allow_pickle=False,
                        )
                    continue
                missing = {
                    s: sorted(set(range(m[f"{s}_count"])) - set(proj[s]))
                    for s in ("train", "test")
                }
                entry.update(
                    missing_train=len(missing["train"]),
                    missing_test=len(missing["test"]),
                )
                write_json(run / "analysis" / "missing_rows.json", missing)
                if any(missing.values()):
                    entry["status"] = "incomplete"
                    print(f"Incomplete q={n}, r={r}: {entry}")
                    continue
                pt = np.stack([proj["train"][i] for i in range(len(train))])
                pe = np.stack([proj["test"][i] for i in range(len(test))])
                try:
                    analyze(run, train, test, yt, ye, pt, pe, workers=workers)
                    summary = read_json(run / "analysis" / "summary.json")
                    diag = feature_diagnostics(
                        pt, yt, summary["quantum"]["best_params"]["gamma"]
                    )
                    write_json(run / "analysis" / "feature_diagnostics.json", diag)
                    row = {
                        "qubits": n,
                        "reps": r,
                        "backend": args.backend,
                        "account_alias": args.account,
                        **diag,
                        **job_resource_rows(run, m),
                        "classical_model_complexity": summary[
                            "classical_model_complexity"
                        ],
                        "quantum_model_complexity": summary["quantum_model_complexity"],
                        "geometric_separation": summary[
                            "geometric_separation_tutorial_infinity_norm"
                        ],
                        "analysis_cpu_seconds": summary["analysis_cpu_seconds"],
                        "analysis_wall_seconds": summary["analysis_wall_seconds"],
                        "analysis_peak_rss_kib_linux": summary[
                            "analysis_process_peak_rss_kib_linux"
                        ],
                    }
                    for kind in ("classical", "quantum"):
                        for key in (
                            "test_accuracy",
                            "test_weighted_f1",
                            "cv_weighted_f1",
                        ):
                            row[f"{kind}_{key}"] = summary[kind][key]
                        for key, val in summary[kind]["best_params"].items():
                            row[f"{kind}_best_{key}"] = val
                    row["accuracy_gap"] = (
                        row["quantum_test_accuracy"] - row["classical_test_accuracy"]
                    )
                    write_json(
                        run / "analysis" / "comparison_row.json",
                        row,
                        encoder=ArchiveEncoder,
                    )
                    rows.append(row)
                    entry.update(analysis_complete=True, status="complete")
                except Exception as exc:
                    entry["status"] = "analysis_failed"
                    entry["error"] = f"{type(exc).__name__}: {exc}"
                    optional(
                        run / "analysis" / "analysis_error.json",
                        lambda: {
                            "error": str(exc),
                            "traceback": traceback.format_exc(),
                        },
                    )
                    print(entry)
            write_json(root / "analysis" / "matrix_status.json", status)
    write_json(root / "analysis" / "matrix_status.json", status)
    if rows:
        compare(root, rows, args.qubits, args.reps)
    print(f"Comparison output: {root}")
    if not all(s["analysis_complete"] for s in status):
        raise SystemExit(1)
