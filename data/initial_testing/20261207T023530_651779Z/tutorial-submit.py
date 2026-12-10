import hashlib
import json
import platform
import shutil
from importlib.metadata import distributions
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
from qiskit_ibm_runtime import Batch, EstimatorOptions, EstimatorV2 as Estimator
from qiskit_ibm_runtime import QiskitRuntimeService, RuntimeEncoder
from tqdm import tqdm

BACKEND = "ibm_rensselaer"
JOB_TAG = "qml_kernel_methods"
SEED_TRANSPILER = 42
SOURCE = "https://quantum.cloud.ibm.com/docs/en/tutorials/projected-quantum-kernels"
DATA_URL = (
    "https://raw.githubusercontent.com/Qiskit/documentation/main/datasets/tutorials/pqk"
)
ROOT = Path(__file__).resolve().parent / "tutorial-runs"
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
REPS = 24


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
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, cls=RuntimeEncoder, indent=2)
    tmp.replace(path)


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


def submit_one(run, manifest, qc, parameters, split, index, mode, target):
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
    write_json(folder / "resources.json", stats)
    opts = experiment_options(full=split != "demo")
    if split == "demo":
        estimator = Estimator(mode=mode, options=opts)
    else:
        estimator = Estimator(mode=mode, options=EstimatorOptions(experimental=opts))
    estimator.options.environment.job_tags = [JOB_TAG]
    write_json(folder / "estimator_options.json", opts)
    job = estimator.run(pubs)
    # Persist the job ID immediately, before any other remote request.
    entry = {
        "job_id": job.job_id(),
        "split": split,
        "index": index,
        "submitted_at_utc": utcnow(),
        "circuit_dir": str(folder.relative_to(run)),
        "batch_id": None,
    }
    manifest["jobs"].append(entry)
    write_json(run / "manifest.json", manifest)
    if split != "demo":
        entry["batch_id"] = mode.session_id
        manifest["batches"][split] = mode.session_id
        write_json(run / "manifest.json", manifest)
    print(f"{name}: {entry['job_id']}", flush=True)


def main():
    if len(sys.argv) != 1:
        raise SystemExit("tutorial-submit.py takes no CLI arguments.")
    service = QiskitRuntimeService()
    backend = service.backend(BACKEND)
    target = backend.target
    run = ROOT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    for folder in ("data", "calibration", "circuits", "images", "results", "analysis"):
        (run / folder).mkdir(parents=True, exist_ok=True)
    print(f"Run folder: {run}", flush=True)
    manifest = {
        "schema": 1,
        "tutorial": SOURCE,
        "backend": BACKEND,
        "job_tag": JOB_TAG,
        "created_at_utc": utcnow(),
        "transpiler_seed": SEED_TRANSPILER,
        "jobs": [],
        "batches": {},
        "submission_complete": False,
        "preprocessing": ARGS,
        "feature_map": {
            "name": "ZZFeatureMap",
            "reps": REPS,
            "entanglement": "pairwise",
            "insert_barriers": True,
        },
        "pauli_order": "X,Y,Z; logical qubit n-1 through 0 within each basis",
    }
    write_json(run / "manifest.json", manifest)
    shutil.copy2(__file__, run / "tutorial-submit.py")
    other = Path(__file__).with_name("tutorial-retrieve.py")
    if other.exists():
        shutil.copy2(other, run / other.name)
    (run / "environment.txt").write_text(environment_info(), encoding="utf-8")
    snapshot(run / "calibration" / "submission_properties.json", backend.properties)
    snapshot(run / "calibration" / "backend_configuration.json", backend.configuration)
    snapshot(run / "calibration" / "backend_status.json", backend.status)
    write_json(run / "calibration" / "snapshot_time.json", {"utc": utcnow()})
    # Download all four tutorial CSVs; IBM's projections are reference data ONLY.
    hashes = {}
    for filename in (
        "train_data.csv",
        "test_data.csv",
        "projections_train.csv",
        "projections_test.csv",
    ):
        dest = run / "data" / filename
        urllib.request.urlretrieve(f"{DATA_URL}/{filename}", dest)
        hashes[filename] = hashlib.sha256(dest.read_bytes()).hexdigest()
    write_json(run / "data" / "source_hashes.json", {"url": DATA_URL, "sha256": hashes})
    train, test, ytrain, ytest = preprocess_data(run / "data")
    if train.shape != (172, 60) or test.shape != (74, 60):
        raise RuntimeError(
            f"IBM tutorial dataset changed: {train.shape}, {test.shape}. Review before submission."
        )
    np.savez_compressed(
        run / "data" / "encoded_data.npz",
        train_data=train,
        test_data=test,
        train_labels=ytrain,
        test_labels=ytest,
    )
    manifest.update(
        num_qubits=train.shape[1], train_count=len(train), test_count=len(test)
    )
    write_json(run / "manifest.json", manifest)
    qc = ZZFeatureMap(
        feature_dimension=train.shape[1],
        reps=REPS,
        entanglement="pairwise",
        insert_barriers=True,
        name="ZZFeatureMap",
    )
    with (run / "circuits" / "feature_map.qpy").open("wb") as f:
        qpy.dump(qc, f)
    print(
        "Submitting IBM's full 60-qubit workload: 1 demonstration + 172 training + 74 test jobs.",
        flush=True,
    )
    # Same separate single-point demonstration, then two batches as in IBM's notebook.
    submit_one(run, manifest, qc, train[0], "demo", 0, backend, target)
    for split, data in (("train", train), ("test", test)):
        with Batch(backend=backend) as batch:
            for i in tqdm(range(len(data)), desc=f"Submitting {split}"):
                submit_one(run, manifest, qc, data[i], split, i, batch, target)
    manifest["submission_complete"] = True
    manifest["submission_finished_at_utc"] = utcnow()
    write_json(run / "manifest.json", manifest)
    print("Submission complete; no job.result() calls were made.")
    print("Batch IDs:", manifest["batches"])
    print(f"Retrieve all jobs: python tutorial-retrieve.py '{run / 'manifest.json'}'")


if __name__ == "__main__":
    main()
