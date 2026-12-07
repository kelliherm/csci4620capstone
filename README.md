# CSCI 4620 Capstone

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

The then finish the setup of Qiskit, execute the `setup.py` script. This requires an additional file called `credentials.json`, which stores your API key and two different CRNs. The file has the following format:

```json
{
    "name": "capstone",
    "apikey": "API_KEY_GOES_HERE",
    "CSCI-4620": "CRN_FOR_PREMIUM_INSTANCE_GOES_HERE",
    "CSCI-4620-dedicated": "CRN_FOR_DEDICATED_INSTANCE_GOES_HERE"
}
```
