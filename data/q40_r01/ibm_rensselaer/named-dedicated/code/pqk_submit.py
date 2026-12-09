"""Submission engine, adapted from IBM's PQK tutorial."""

import hashlib
import inspect
import json
import platform
import shutil
from importlib.metadata import distributions, version
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from qiskit import qpy
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime import Batch
from qiskit_ibm_runtime.options import EstimatorOptions

try:
    from qiskit_ibm_runtime.server_side import EstimatorV2 as Estimator
except ImportError:
    from qiskit_ibm_runtime import EstimatorV2 as Estimator
from qiskit_ibm_runtime import QiskitRuntimeService, RuntimeEncoder
from tqdm import tqdm
import os
import resource
from pqk_common import (
    parse_args,
    experiment_path,
    account_service,
    file_lock,
    cpu_count,
    file_hash,
    configure_threads,
    config_id,
)

SEED_TRANSPILER = 42
SOURCE = "https://quantum.cloud.ibm.com/docs/en/tutorials/projected-quantum-kernels"
DATA_URL = (
    "https://raw.githubusercontent.com/Qiskit/documentation/main/datasets/tutorials/pqk"
)

ARGS = {
    "file_train_data": "train_data.csv",
    "file_test_data": "test_data.csv",
    "motifs_to_use": ["motif", "motif.1", "motif.2", "motif.3"],
    "label_name": "Nalm 6 Cytotoxicity",
    "label_binarization_threshold": 0.62,
    "filter_for_spacer_motif_third_position": False,
    "allow_spacer_motif_last_position": True,
    "min_label_value": -1,
    "encoder": "one-hot",
}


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
    """Atomic write: keep the preceding manifest if interrupted during a write."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(value, f, cls=RuntimeEncoder, indent=2)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def snapshot(path, fetch):
    """Record unavailable optional metadata explicitly rather than fabricate it."""
    try:
        value = fetch()
        if hasattr(value, "to_dict"):
            value = value.to_dict()
        write_json(path, value)
    except Exception as exc:
        write_json(path, {"unavailable": type(exc).__name__})
        print(f"Metadata unavailable: {path.name}: {type(exc).__name__}")


def preprocess_data(data_dir):
    """IBM tutorial's selected preprocessing and one-hot encoding branch."""
    frames = []
    labels = []
    for name in (ARGS["file_train_data"], ARGS["file_test_data"]):
        df = pd.read_csv(data_dir / name, sep=",").replace(17, 14)
        df.columns = [
            "Cell Number",
            "motif",
            "motif.1",
            "motif.2",
            "motif.3",
            "motif.4",
            "Nalm 6 Cytotoxicity",
        ]
        # The tutorial defaults leave both optional spacer filters disabled.
        y = np.array(df[ARGS["label_name"]], copy=True)
        y[y > ARGS["label_binarization_threshold"]] = 1
        y[y < 1] = ARGS["min_label_value"]
        labels.append(y)
        frames.append(df[ARGS["motifs_to_use"]].to_numpy())
    values = np.concatenate(frames)
    lo, hi = int(values.min()), int(values.max())
    num_class = hi - lo + 1
    encoded = []
    for x in frames:
        one_hot = np.eye(num_class)[(x - lo).astype(int)]
        one_hot = one_hot.reshape(len(x), -1)
        one_hot[one_hot == 1] = np.pi / 2
        encoded.append(one_hot)
    return encoded[0], encoded[1], labels[0], labels[1]


def experiment_options(full=True):
    # IBM's tutorial uses extra experimental ZNE return fields in the full run.
    zne = {
        "noise_factors": [1, 3, 5],
        "amplifier": "gate_folding",
        "extrapolated_noise_factors": [0, 1, 3, 5],
    }
    if full:
        zne.update(return_all_extrapolated=True, return_unextrapolated=True)
    return {
        "resilience": {"measure_mitigation": True, "zne_mitigation": True, "zne": zne},
        "twirling": {
            "num_randomizations": 300,
            "shots_per_randomization": 100,
            "strategy": "active-accum",
        },
    }


def circuit_stats(circuit):
    two = lambda instruction: (
        instruction.operation.num_qubits == 2
        and instruction.operation.name != "barrier"
    )
    active = {
        circuit.find_bit(q).index
        for inst in circuit.data
        if inst.operation.name not in ("barrier", "delay")
        for q in inst.qubits
    }
    return {
        "register_qubits": circuit.num_qubits,
        "active_gate_qubits": len(active),
        "depth": circuit.depth(),
        "size": circuit.size(),
        "two_qubit_depth": circuit.depth(two),
        "two_qubit_gates": circuit.size(two),
        "gate_counts": dict(circuit.count_ops()),
    }


def prepare_one(run, qc, parameters, split, index, target):
    name = f"{split}_{index:04d}"
    folder = run / "circuits" / name
    folder.mkdir(parents=True, exist_ok=True)
    t0, c0 = time.perf_counter(), time.process_time()
    bound = qc.assign_parameters(parameters)
    simplified = generate_preset_pass_manager(
        optimization_level=3, basis_gates=["u3", "cz"], seed_transpiler=SEED_TRANSPILER
    ).run(bound)
    isa = generate_preset_pass_manager(
        optimization_level=3, target=target, seed_transpiler=SEED_TRANSPILER
    ).run(simplified)
    # Preserve IBM's Pauli-string order (leftmost character first, so logical
    # qubit n-1 first). Apply layout to every observable after transpilation.
    identity = "I" * qc.num_qubits
    observables = [
        [
            SparsePauliOp(identity[:i] + p + identity[i + 1 :]).apply_layout(isa.layout)
            for i in range(qc.num_qubits)
        ]
        for p in "XYZ"
    ]
    pubs = [(isa, ops) for ops in observables]
    stats = {
        "bound": circuit_stats(bound.decompose()),
        "simplified": circuit_stats(simplified),
        "isa": circuit_stats(isa),
        "compile_wall_seconds": time.perf_counter() - t0,
        "compile_cpu_seconds": time.process_time() - c0,
    }
    with (folder / "circuits.qpy").open("wb") as f:
        qpy.dump([bound, simplified, isa], f)
    write_json(
        folder / "observables.json",
        [[op.to_list() for op in ops] for ops in observables],
    )
    try:
        # Bare ISA circuit only: no measurements, reset, ZNE or Runtime overhead.
        stats["bare_isa_duration_seconds"] = float(
            isa.estimate_duration(target, unit="s")
        )
    except Exception as exc:
        stats["bare_isa_duration_seconds"] = None
        stats["duration_unavailable"] = type(exc).__name__
    stats["process_peak_rss_kib_linux"] = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform.startswith("linux")
        else None
    )
    write_json(folder / "resources.json", stats)
    write_json(
        folder / "estimator_options.json", experiment_options(full=split != "demo")
    )
    return folder, pubs


def load_pubs(folder):
    with (folder / "circuits.qpy").open("rb") as f:
        _, _, isa = qpy.load(f)
    from qiskit_ibm_runtime import RuntimeDecoder

    with (folder / "observables.json").open() as f:
        observables = json.load(f, cls=RuntimeDecoder)
    return [(isa, [SparsePauliOp.from_list(op) for op in ops]) for ops in observables]


def source_data(args):
    source = args.dataset_dir or (args.data_root / "_source")
    source.mkdir(parents=True, exist_ok=True)
    with file_lock(source / ".source.lock", wait=True):
        for filename in ("train_data.csv", "test_data.csv"):
            dest = source / filename
            if not dest.exists():
                if args.dataset_dir is not None:
                    raise FileNotFoundError(dest)
                tmp = dest.with_suffix(".download")
                try:
                    urllib.request.urlretrieve(f"{DATA_URL}/{filename}", tmp)
                    tmp.replace(dest)
                finally:
                    tmp.unlink(missing_ok=True)
        arrays = preprocess_data(source)
        if arrays[0].shape != (172, 60) or arrays[1].shape != (74, 60):
            raise ValueError("Unexpected IBM tutorial data shape")
        hashes = {f: file_hash(source / f) for f in ("train_data.csv", "test_data.csv")}
    return source, arrays, hashes


def encode(arrays, n):
    train, test, yt, ye = arrays
    if n == 60:
        return arrays, {"method": "original_one_hot"}, None
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import MinMaxScaler

    # Fit on training only. Same full PCA basis at all reduced widths.
    pca = PCA(n_components=60, svd_solver="full")
    a = pca.fit_transform(train)[:, :n]
    b = pca.transform(test)[:, :n]
    scaler = MinMaxScaler(feature_range=(0, np.pi / 2), clip=True)
    a = scaler.fit_transform(a)
    b = scaler.transform(b)
    meta = {
        "method": "train_only_PCA_minmax",
        "components": n,
        "angle_range": [0, float(np.pi / 2)],
        "test_clip": True,
        "retained_variance_ratio": float(pca.explained_variance_ratio_[:n].sum()),
    }
    state = dict(
        components=pca.components_[:n],
        mean=pca.mean_,
        explained_variance_ratio=pca.explained_variance_ratio_[:n],
        scale=scaler.scale_,
        offset=scaler.min_,
        data_min=scaler.data_min_,
        data_max=scaler.data_max_,
    )
    return (a, b, yt, ye), meta, state


def read_manifest(path):
    return json.loads(path.read_text())


def work_rows(train, test, demo_only=False, include_demo=False):
    if demo_only or include_demo:
        yield "demo", 0, train[0]
    if not demo_only:
        for split, data in (("train", train), ("test", test)):
            for i, x in enumerate(data):
                yield split, i, x


def new_manifest(run, args, n, r, backend, source, arrays, hashes):
    for d in ("data", "calibration", "circuits", "images", "results", "analysis"):
        (run / d).mkdir(parents=True, exist_ok=True)
    train, test, yt, ye = arrays
    (train, test, yt, ye), encoding, state = encode(arrays, n)
    for filename, digest in hashes.items():
        dest = run / "data" / filename
        shutil.copy2(source / filename, dest)
        if file_hash(dest) != digest:
            raise RuntimeError("Source changed during copy")
    write_json(
        run / "data" / "source_hashes.json", {"source": DATA_URL, "sha256": hashes}
    )
    np.savez_compressed(
        run / "data" / "encoded_data.npz",
        train_data=train,
        test_data=test,
        train_labels=yt,
        test_labels=ye,
    )
    if state is not None:
        np.savez_compressed(run / "data" / "pca_state.npz", **state)
    qc = ZZFeatureMap(
        feature_dimension=n,
        reps=r,
        entanglement="pairwise",
        insert_barriers=True,
        name="ZZFeatureMap",
    )
    with (run / "circuits" / "feature_map.qpy").open("wb") as f:
        qpy.dump(qc, f)
    (run / "environment.txt").write_text(environment_info())
    for name in (
        "pqk_common.py",
        "pqk_submit.py",
        "pqk_retrieve.py",
        "pqk_cloud.py",
        "tutorial-submit.py",
        "tutorial-retrieve.py",
        "depth-submit.py",
        "depth-retrieve.py",
    ):
        src = Path(__file__).with_name(name)
        if src.exists():
            (run / "code").mkdir(exist_ok=True)
            shutil.copy2(src, run / "code" / name)
    snapshot(run / "calibration" / "submission_properties.json", backend.properties)
    snapshot(run / "calibration" / "backend_configuration.json", backend.configuration)
    snapshot(run / "calibration" / "backend_status.json", backend.status)
    manifest = {
        "schema": "pqk-matrix-v1",
        "tutorial": SOURCE,
        "backend": args.backend,
        "account_alias": args.account,
        "job_tag": "CAPSTONE_PQK",
        "created_at_utc": utcnow(),
        "num_qubits": n,
        "train_count": len(train),
        "test_count": len(test),
        "demo_only": args.demo_only,
        "include_demo": args.demo_only or args.include_demo,
        "source_hashes": hashes,
        "encoded_data_sha256": file_hash(run / "data" / "encoded_data.npz"),
        "encoding": encoding,
        "preprocessing": ARGS,
        "transpiler_seed": SEED_TRANSPILER,
        "feature_map": {
            "name": "ZZFeatureMap",
            "reps": r,
            "entanglement": "pairwise",
            "insert_barriers": True,
        },
        "pauli_order": "X,Y,Z; logical qubit n-1 through 0 within each basis",
        "estimator_options": experiment_options(),
        "jobs": [],
        "batches": {},
        "prepared": [],
        "submission_complete": False,
        "inflight": None,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cpu_limit": cpu_count(args.workers),
    }
    write_json(run / "manifest.json", manifest)
    return manifest


def make_estimator(folder, split, mode, tags):
    opts = read_manifest(folder / "estimator_options.json")
    if opts != experiment_options(full=split != "demo"):
        raise RuntimeError(f"Archived Estimator options differ: {folder}")
    estimator = Estimator(
        mode=mode,
        options=opts if split == "demo" else EstimatorOptions(experimental=opts),
    )
    estimator.options.environment.job_tags = tags
    return estimator


def submit_prepared(run, manifest, folder, split, index, batch, pubs):
    estimator = make_estimator(
        folder,
        split,
        batch,
        [
            manifest["job_tag"],
            config_id(manifest["num_qubits"], manifest["feature_map"]["reps"]),
        ],
    )
    # If an interruption occurs after the remote API accepts a job but before
    # its ID is saved, do not automatically resubmit that ambiguous row.
    manifest["inflight"] = {
        "split": split,
        "index": index,
        "started_at_utc": utcnow(),
        "batch_id": getattr(batch, "session_id", None),
    }
    write_json(run / "manifest.json", manifest)
    job = estimator.run(pubs)
    entry = {
        "job_id": job.job_id(),
        "split": split,
        "index": index,
        "submitted_at_utc": utcnow(),
        "circuit_dir": str(folder.relative_to(run)),
        "batch_id": getattr(batch, "session_id", None),
    }
    manifest["jobs"].append(entry)
    if split != "demo" and entry["batch_id"] is not None:
        ids = manifest["batches"].setdefault(split, [])
        if entry["batch_id"] not in ids:
            ids.append(entry["batch_id"])
    manifest["inflight"] = None
    write_json(run / "manifest.json", manifest)
    print(f"{split}_{index:04d}: {entry['job_id']}", flush=True)


def run_config(args, n, r, backend, source, arrays, hashes, service=None):
    run = experiment_path(args, n, r)
    run.mkdir(parents=True, exist_ok=True)
    with file_lock(run / ".submit.lock"):
        path = run / "manifest.json"
        if path.exists():
            if not args.resume:
                raise RuntimeError(
                    f"Existing experiment {run}; use --resume to continue without duplicating recorded jobs"
                )
            m = read_manifest(path)
            expected = (args.backend, args.account, n, r, args.demo_only, hashes)
            actual = (
                m["backend"],
                m["account_alias"],
                m["num_qubits"],
                m["feature_map"]["reps"],
                m["demo_only"],
                m["source_hashes"],
            )
            if (
                expected != actual
                or m["schema"] != "pqk-matrix-v1"
                or m["estimator_options"] != experiment_options()
                or m["transpiler_seed"] != SEED_TRANSPILER
            ):
                raise RuntimeError(f"Experiment settings differ: {run}")
            if m.get("inflight"):
                raise RuntimeError(
                    f"Uncertain previous submission in {path}; reconcile IBM job ID before continuing"
                )
            if file_hash(run / "data" / "encoded_data.npz") != m["encoded_data_sha256"]:
                raise RuntimeError("Encoded dataset hash mismatch")
            if m["submission_complete"] and not args.dry_run:
                print(f"Already submitted: {run}")
                return
            if args.include_demo and not m["include_demo"]:
                print(
                    "Existing manifest excludes demo; preserving its original workload."
                )
        else:
            # Refuse overwriting unrecognized files, but allow the lock file.
            if any(x.name not in {".submit.lock"} for x in run.iterdir()):
                raise RuntimeError(f"Nonempty directory without manifest: {run}")
            m = new_manifest(run, args, n, r, backend, source, arrays, hashes)
        with np.load(run / "data" / "encoded_data.npz", allow_pickle=False) as z:
            train, test = z["train_data"], z["test_data"]
        with (run / "circuits" / "feature_map.qpy").open("rb") as f:
            qc = qpy.load(f)[0]
        rows = list(work_rows(train, test, m["demo_only"], m["include_demo"]))
        submitted = {(j["split"], j["index"]) for j in m["jobs"]}
        prepared = {(j["split"], j["index"]) for j in m["prepared"]}
        print(f"Prepared cache: {len(prepared)} of {len(rows)} rows", flush=True)
        # Compile all circuits before opening the batch: less idle batch time.
        for split, index, x in tqdm(rows, desc=f"Compile q={n} r={r}"):
            if (split, index) in submitted or (split, index) in prepared:
                continue
            folder, _ = prepare_one(run, qc, x, split, index, backend.target)
            m["prepared"].append(
                {
                    "split": split,
                    "index": index,
                    "circuit_dir": str(folder.relative_to(run)),
                }
            )
            write_json(path, m)
        resources = []
        for split, index, _ in rows:
            stats = read_manifest(
                run / "circuits" / f"{split}_{index:04d}" / "resources.json"
            )
            resources.append(
                {
                    "split": split,
                    "index": index,
                    "logical_qubits": n,
                    "reps": r,
                    "isa_depth": stats["isa"]["depth"],
                    "isa_two_qubit_gates": stats["isa"]["two_qubit_gates"],
                    "isa_active_gate_qubits": stats["isa"]["active_gate_qubits"],
                    "bare_isa_duration_seconds": stats.get("bare_isa_duration_seconds"),
                    "compile_cpu_seconds": stats["compile_cpu_seconds"],
                    "compile_wall_seconds": stats["compile_wall_seconds"],
                    "process_peak_rss_kib_linux": stats.get(
                        "process_peak_rss_kib_linux"
                    ),
                }
            )
        pd.DataFrame(resources).to_csv(
            run / "analysis" / "prepared_resources.csv", index=False
        )
        if args.prepare_only:
            print(f"Prepared {len(rows)} circuits; zero submissions: {run}")
            return
        if args.dry_run:
            from pqk_cloud import run_cloud

            return run_cloud(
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
            )
        # Check dry-run payload integrity before any real submission, if estimated.
        if (run / "dry-run" / "manifest.json").exists():
            from pqk_cloud import validate_cache

            estimate = validate_cache(run, rows)
            if estimate["runtime_version"] != version("qiskit-ibm-runtime") or estimate[
                "qiskit_version"
            ] != version("qiskit"):
                print(
                    "Warning: Qiskit/Runtime versions differ from dry-run; provider usage estimate may no longer match.",
                    flush=True,
                )
            print(
                "Using cached ISA circuits from cloud dry-run; actual QPU usage may differ with calibration.",
                flush=True,
            )
        for split in ("demo", "train", "test"):
            pending = [
                (s, i) for s, i, _ in rows if s == split and (s, i) not in submitted
            ]
            if not pending:
                continue
            if split == "demo":
                folder = run / "circuits" / "demo_0000"
                submit_prepared(run, m, folder, split, 0, backend, load_pubs(folder))
                continue
            with Batch(backend=backend) as batch:
                # Keep all batch IDs on resume; previous retrieval needs only job IDs.
                for s, i in pending:
                    folder = run / "circuits" / f"{s}_{i:04d}"
                    submit_prepared(run, m, folder, s, i, batch, load_pubs(folder))
        m["submission_complete"] = True
        m["submission_finished_at_utc"] = utcnow()
        write_json(path, m)
        print(f"Submitted {len(m['jobs'])} jobs: {run}", flush=True)


def main(tutorial=False):
    args = parse_args("submit", tutorial)
    if args.dry_plan:
        print(
            f"Configurations: {len(args.qubits) * len(args.reps)}; planned jobs: {len(args.qubits) * len(args.reps) * (1 if args.demo_only else 246 + int(args.include_demo))}; no IBM connection or submission"
        )
        for n in args.qubits:
            for r in args.reps:
                print(experiment_path(args, n, r))
        return
    configs = [(n, r) for n in args.qubits for r in args.reps]
    print(
        f"{len(configs)} configurations; up to {len(configs) * (1 if args.demo_only else 246 + int(args.include_demo))} jobs; prepare_only={args.prepare_only}; cloud_dry_run={args.dry_run}",
        flush=True,
    )
    for n, r in configs:
        path = experiment_path(args, n, r) / "manifest.json"
        if path.exists() and not args.resume:
            raise SystemExit(
                f"Existing experiment: {path}; use --resume or a different data root"
            )
    if args.dry_run:
        from packaging.version import Version

        if (
            Version(version("qiskit-ibm-runtime")) < Version("0.51.0")
            or "dry_run" not in inspect.signature(Estimator.run).parameters
        ):
            raise SystemExit(
                "Cloud dry-run requires qiskit-ibm-runtime >=0.51.0 and a server-side Estimator supporting dry_run. No jobs submitted."
            )
    service = account_service(args.account, QiskitRuntimeService)
    backend = service.backend(args.backend)
    if max(args.qubits) > backend.num_qubits:
        raise SystemExit(f"Requested width exceeds {args.backend} capacity")
    source, arrays, hashes = source_data(args)
    if getattr(backend, "is_mock", False) and not (args.dry_run or args.prepare_only):
        raise SystemExit("Refusing real experiment on a mock backend.")
    summaries = []
    for n, r in configs:
        result = run_config(args, n, r, backend, source, arrays, hashes, service)
        if args.dry_run:
            summaries.append(result)
    if args.dry_run:
        from pqk_cloud import matrix_summary

        matrix_summary(args, summaries, write_json)
        if not args.dry_run_submit_only and not all(s["complete"] for s in summaries):
            raise SystemExit(
                "Incomplete RU estimates; rerun --dry-run --resume to collect existing jobs. No QPU jobs submitted."
            )
    else:
        print("Submission/preparation finished; no job.result() calls.")
