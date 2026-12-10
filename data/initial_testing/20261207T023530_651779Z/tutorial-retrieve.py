import argparse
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

BACKEND = "ibm_rensselaer"
ROOT = Path(__file__).resolve().parent / "tutorial-runs"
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


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, cls=RuntimeEncoder, indent=2)
    tmp.replace(path)


def read_json(path, runtime=False):
    with path.open(encoding="utf-8") as f:
        return json.load(f, cls=RuntimeDecoder) if runtime else json.load(f)


def locate_run(ids):
    # A manifest path selects every recorded job, even on a different machine.
    if len(ids) == 1 and Path(ids[0]).is_file():
        path = Path(ids[0]).resolve()
        manifest = read_json(path)
        return path.parent, manifest, {j["job_id"] for j in manifest["jobs"]}
    matches = []
    for path in ROOT.glob("*/manifest.json"):
        m = read_json(path)
        known = {j["job_id"] for j in m["jobs"]} | set(m["batches"].values())
        if set(ids) <= known:
            selected = {
                j["job_id"]
                for j in m["jobs"]
                if j["job_id"] in ids or j.get("batch_id") in ids
            }
            matches.append((path.parent, m, selected))
    if len(matches) != 1:
        raise SystemExit(
            "IDs must belong to one archived tutorial run. Keep the run folder or pass its manifest.json path."
        )
    return matches[0]


def optional(path, fetch):
    try:
        value = fetch()
        if hasattr(value, "to_dict"):
            value = value.to_dict()
        write_json(path, value)
    except Exception as exc:
        write_json(path, {"unavailable": type(exc).__name__})
        print(f"Metadata unavailable: {path.name}: {type(exc).__name__}")


def collect(run, manifest, selected):
    service = None
    failures = {}
    for item in tqdm(manifest["jobs"], desc="Retrieving recorded jobs"):
        jid = item["job_id"]
        if jid not in selected:
            continue
        folder = run / "results" / jid
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "result.json").exists():
            continue
        try:
            if service is None:
                service = QiskitRuntimeService()
            job = service.job(jid)
            if job.backend().name != BACKEND:
                raise ValueError(f"Unexpected backend: {job.backend().name}")
            # result() waits if needed. No new hardware jobs are submitted.
            result = job.result()
            # Save the entire PrimitiveResult, including EVs, errors, ZNE fields,
            # and execution metadata, not merely the final three projections.
            write_json(folder / "result.json", result)
            optional(folder / "metrics.json", job.metrics)
            optional(folder / "job_inputs.json", lambda: job.inputs)
            optional(folder / "execution_calibration.json", job.properties)
            optional(
                folder / "job_metadata.json",
                lambda: {
                    "job_id": jid,
                    "backend": BACKEND,
                    "creation_date": job.creation_date,
                    "session_id": job.session_id,
                    "tags": job.tags,
                    "status": job.status(),
                    "retrieved_at_utc": utcnow(),
                },
            )
        except Exception as exc:
            failures[jid] = f"{type(exc).__name__}: {exc}"
            print(f"Could not retrieve {jid}: {type(exc).__name__}: {exc}")
    write_json(run / "analysis" / "retrieval_failures.json", failures)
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


def circuit_plots(run, manifest):
    images = run / "images"
    # Circuit diagrams are the original tutorial's only figures (excluding
    # its optional, unused Heisenberg embedding).
    with (run / "circuits" / "feature_map.qpy").open("rb") as f:
        qc = qpy.load(f)[0]
    try:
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
        if j["split"] == "demo":
            with (folder / "circuits.qpy").open("rb") as f:
                _, _, isa = qpy.load(f)
            try:
                plot_circuit(isa, images / "02_transpiled_demo_circuit.png", "clifford")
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
        path = run / "results" / j["job_id"] / "result.json"
        if not path.exists():
            continue
        result = read_json(path, runtime=True)
        if len(result) != 3:
            raise ValueError(
                f"Expected three PUBs for {j['job_id']}, got {len(result)}"
            )
        values = np.array([np.asarray(pub.data.evs, dtype=float) for pub in result])
        if values.shape != (3, n) or not np.isfinite(values).all():
            raise ValueError(
                f"Unexpected/nonfinite projections for {j['job_id']}: {values.shape}"
            )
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


def analyze(run, train, test, ytrain, ytest, projections_train, projections_test):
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
            n_jobs=-1,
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "ids", nargs="+", help="Job IDs, batch IDs, or one manifest.json path"
    )
    args = parser.parse_args()
    run, manifest, selected = locate_run(args.ids)
    if manifest.get("backend") != BACKEND:
        raise SystemExit(f"Expected {BACKEND} manifest")
    for d in ("images", "analysis", "results"):
        (run / d).mkdir(exist_ok=True)
    (run / "analysis" / "retrieval_environment.txt").write_text(
        environment_info(), encoding="utf-8"
    )
    failures = collect(run, manifest, selected)
    circuit_plots(run, manifest)
    proj = load_projections(run, manifest)
    if 0 in proj["demo"]:
        a = proj["demo"][0]
        np.save(run / "analysis" / "demo_projections.npy", a)
        fig, ax = plt.subplots(figsize=(10, 4))
        for p, v in zip("XYZ", a):
            ax.plot(np.arange(a.shape[1] - 1, -1, -1), v, label=p)
        ax.set(
            xlabel="Logical qubit (tutorial order)",
            ylabel="Expectation value",
            title="Demonstration sample",
        )
        ax.legend()
        savefig(fig, run / "images" / "04_demo_expectations.png")
    missing = {
        s: sorted(set(range(manifest[f"{s}_count"])) - set(proj[s]))
        for s in ("train", "test")
    }
    if any(missing.values()):
        write_json(run / "analysis" / "missing_rows.json", missing)
        print(
            f"Incomplete dataset: missing {len(missing['train'])} training and {len(missing['test'])} test samples."
        )
        print(
            "Retrieve remaining IDs (or pass manifest.json) before fitting. No IBM reference projections substituted."
        )
        raise SystemExit(1)
    (run / "analysis" / "missing_rows.json").unlink(missing_ok=True)
    with np.load(run / "data" / "encoded_data.npz", allow_pickle=False) as d:
        train, test, yt, ye = (
            d[k] for k in ("train_data", "test_data", "train_labels", "test_labels")
        )
    pt = np.stack([proj["train"][i] for i in range(len(train))])
    pe = np.stack([proj["test"][i] for i in range(len(test))])
    analyze(run, train, test, yt, ye, pt, pe)
    print(f"Results: {run / 'analysis'}\nImages: {run / 'images'} (PNG, 300 DPI)")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
