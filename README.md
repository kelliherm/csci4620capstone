# CSCI 4620 Capstone

This repository lays out all of the files that were used during out capstone project
for the course "Quantum Computer Organization" in Fall 2026 at RPI. For more information
on the experiment which was run, take a look at the [final report](report.pdf).

## Installation Instructions

The following instructions are applicable for use on the CCI AiMOS supercomputer,
where all of the results for this project were run. The following instructions also
assume that a prexisting Conda installation is available. To install Conda, visit the
[CCI Documentation](https://docs.cci.rpi.edu/software/Conda/). Additionally, a
[proxy](https://docs.cci.rpi.edu/landingpads/Proxy/) is required.

```bash
conda create -n csci4620capstone python=3.12
conda activate csci4620capstone
```

The following commands are used to install the project's dependencies.

```bash
conda install -c conda-forge qiskit[visualization]
conda install -c conda-forge qiskit-ibm-runtime
conda install -c conda-forge packaging
conda install -c conda-forge pandas
conda install -c conda-forge scikit-learn
conda install -c conda-forge tqdm
conda install -c conda-forge matplotlib
```

Alternatively, the `environment.yml` file can be used to install the required dependencies.

```bash
conda env update --file environment.yml
```

The then finish the setup of Qiskit, execute the `setup.py` script. This requires an
additional file called `credentials.json`, which stores your API key and two different CRNs.
The file has the following format:

```json
{
    "name": "capstone",
    "apikey": "API_KEY_GOES_HERE",
    "CSCI-4620": "CRN_FOR_PREMIUM_INSTANCE_GOES_HERE",
    "CSCI-4620-dedicated": "CRN_FOR_DEDICATED_INSTANCE_GOES_HERE"
}
```

## Executing Jobs

Slurm is used to run jobs on the AiMOS supercomputer, which is then responsible for
sending jobs to the target quantum backend. We do all of the computation through Slurm
to keep heavy computation off the front-end nodes.

We start with a dry run of the jobs that we want to run, which creates all of the required
circuits, saves them, and creates resource estimates of the jobs should they be run on
quantum hardware. The first two commands are a basic tutorial, while the second set of
commands run a full sweep across a range of qubit sizes and repetitions.

```bash
sbatch run-pqk.slurm tutorial-submit.py --account dedicated --backend ibm_rensselaer --dry-run
sbatch run-pqk.slurm tutorial-submit.py --account premium --backend ibm_boston --dry-run
sbatch run-pqk.slurm \
    depth-submit.py \
    --qubits 10 20 40 60 \
    --reps 1 2 4 8 24 \
    --account dedicated \
    --backend ibm_rensselaer \
    --dry-run
sbatch run-pqk.slurm \
    depth-submit.py \
    --qubits 10 20 40 60 \
    --reps 1 2 4 8 24 \
    --account premium \
    --backend ibm_boston \
    --dry-run
```

To then execute on an actual quantum backend, we use the following:

```bash
sbatch run-pqk.slurm tutorial-submit.py --account dedicated --backend ibm_rensselaer --resume
sbatch run-pqk.slurm tutorial-submit.py --account premium --backend ibm_boston --resume
sbatch run-pqk.slurm \
    depth-submit.py \
    --qubits 10 20 40 60 \
    --reps 1 2 4 8 24 \
    --account dedicated \
    --backend ibm_rensselaer \
    --resume
sbatch run-pqk.slurm \
    depth-submit.py \
    --qubits 10 20 40 60 \
    --reps 1 2 4 8 24 \
    --account premium \
    --backend ibm_boston \
    --resume
```

## Retrieving Jobs

Once the quantum hardware jobs have completed, the following commands are used
to retrieve the results, perform the classical analysis, and generate the
corresponding figures. The retrieval scripts use the same arguments as the
submission scripts to locate the saved manifests and job IDs.

```bash
sbatch run-pqk.slurm tutorial-retrieve.py --account dedicated --backend ibm_rensselaer
sbatch run-pqk.slurm tutorial-retrieve.py --account premium --backend ibm_boston
sbatch run-pqk.slurm \
    depth-retrieve.py \
    --qubits 10 20 40 60 \
    --reps 1 2 4 8 24 \
    --account dedicated \
    --backend ibm_rensselaer
sbatch run-pqk.slurm \
    depth-retrieve.py \
    --qubits 10 20 40 60 \
    --reps 1 2 4 8 24 \
    --account premium \
    --backend ibm_boston
```

If some of the quantum hardware jobs are still running, the `--completed-only`
argument can be appended to retrieve only completed jobs. The retrieval commands
can be executed again to retrieve the remaining results without downloading
previously cached results.

The `--offline` argument can also be appended to repeat the classical analysis
using previously retrieved results without connecting to IBM Quantum.
