"""Shared CLI, account selection and storage for PQK."""

import argparse
import contextlib
import hashlib
import os
import re
from pathlib import Path

DEFAULT_BACKEND = "ibm_rensselaer"
DEFAULT_DATA_ROOT = Path(__file__).resolve().parent / "data"


def label(value):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", value) or value in {".", ".."}:
        raise argparse.ArgumentTypeError(
            "Use a nonempty name containing only letters, digits, dots, underscores or hyphens"
        )
    return value


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("Must be positive")
    return n


def config_id(n, r):
    return f"q{n:02d}_r{r:02d}"


def account_label(account):
    return "default" if account is None else f"named-{account}"


def experiment_path(args, n, r):
    path = args.data_root / config_id(n, r) / args.backend / account_label(args.account)
    return path / "demo-only" if args.demo_only else path


def comparison_path(args):
    q = "-".join(map(str, args.qubits))
    r = "-".join(map(str, args.reps))
    path = (
        args.data_root
        / "comparisons"
        / args.backend
        / account_label(args.account)
        / f"q{q}_r{r}"
    )
    return path / "demo-only" if args.demo_only else path


def account_service(account, service_type):
    return service_type() if account is None else service_type(name=account)


def cpu_count(requested=None):
    # Stay within Slurm's allocated CPU count and OS affinity when available.
    limits = [
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else (os.cpu_count() or 1)
    ]
    if os.environ.get("SLURM_CPUS_PER_TASK"):
        limits.append(int(os.environ["SLURM_CPUS_PER_TASK"]))
    elif os.environ.get("SLURM_JOB_ID"):
        limits.append(1)
    if requested is not None:
        limits.append(requested)
    # Conservative local default; don't grab an entire shared node.
    if requested is None and not os.environ.get("SLURM_JOB_ID"):
        limits.append(4)
    return max(1, min(limits))


def configure_threads():
    # Set before NumPy/Qiskit imports. Parallel GridSearchCV uses separate workers.
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ["QISKIT_PARALLEL"] = "FALSE"
    os.environ["QISKIT_NUM_PROCS"] = "1"


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


@contextlib.contextmanager
def file_lock(path, wait=False):
    import fcntl

    with path.open("a") as f:
        try:
            flags = fcntl.LOCK_EX

            if not wait:
                flags |= fcntl.LOCK_NB

            fcntl.flock(f, flags)

        except BlockingIOError:
            raise RuntimeError(
                f"Experiment is locked by another process: {path}"
            ) from None

        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def parse_args(action, tutorial=False):
    parser = argparse.ArgumentParser(
        description=(
            "Single IBM tutorial configuration (60 qubits, 24 reps)"
            if tutorial
            else "Projected quantum kernel Cartesian width/repetition sweep"
        )
        + f": {action}"
    )
    if not tutorial:
        parser.add_argument(
            "--qubits",
            nargs="+",
            type=positive,
            required=True,
            help="Logical widths (2–60), space separated",
        )
        parser.add_argument(
            "--reps",
            nargs="+",
            type=positive,
            required=True,
            help="Feature-map repetition counts, space separated",
        )
    parser.add_argument(
        "--account", type=label, help="Saved Qiskit account NAME, not token or CRN"
    )
    parser.add_argument("--backend", type=label, default=DEFAULT_BACKEND)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--demo-only",
        action="store_true",
        help="Only one sample per configuration; no classifier",
    )
    parser.add_argument(
        "--workers",
        type=positive,
        help="CPU worker cap (retrieval grid search); also bounded by Slurm",
    )
    if action == "submit":
        parser.add_argument(
            "--dataset-dir",
            type=Path,
            help="Directory containing the original train_data.csv and test_data.csv",
        )
        parser.add_argument(
            "--resume",
            action="store_true",
            help="Skip submitted rows; continue an existing experiment",
        )
        modes = parser.add_mutually_exclusive_group()
        modes.add_argument(
            "--prepare-only",
            action="store_true",
            help="Compile/archive ISA circuits but do not submit quantum jobs",
        )
        modes.add_argument(
            "--dry-plan",
            action="store_true",
            help="Print intended paths and job count without connecting to IBM",
        )
        modes.add_argument(
            "--dry-run",
            action="store_true",
            help="Compile/cache and submit IBM cloud mock jobs; report provider RU estimates, never execute on QPU",
        )
        parser.add_argument(
            "--dry-run-submit-only",
            action="store_true",
            help="With --dry-run, submit mock jobs without waiting; resume to collect estimates",
        )
        if not tutorial:
            parser.add_argument(
                "--include-demo",
                action="store_true",
                help="Also submit one demonstration job per configuration",
            )
    else:
        parser.add_argument(
            "--completed-only", action="store_true", help="Skip unfinished quantum jobs"
        )
        parser.add_argument(
            "--offline",
            action="store_true",
            help="Read caches only; never connect to IBM",
        )
        parser.add_argument(
            "--skip-circuit-plots",
            action="store_true",
            help="Skip large circuit illustrations; retain resource plots",
        )
    args = parser.parse_args()
    if tutorial:
        args.qubits, args.reps = [60], [24]
    else:
        args.qubits, args.reps = sorted(set(args.qubits)), sorted(set(args.reps))
    if any(n < 2 or n > 60 for n in args.qubits):
        parser.error("Widths must be in [2,60] for this dataset and ZZ feature map")
    if action == "submit":
        if args.dry_run_submit_only and not args.dry_run:
            parser.error("--dry-run-submit-only requires --dry-run")
        args.include_demo = tutorial or getattr(args, "include_demo", False)
        if args.dataset_dir is not None:
            args.dataset_dir = args.dataset_dir.expanduser().resolve()
    args.data_root = args.data_root.expanduser().resolve()
    return args
