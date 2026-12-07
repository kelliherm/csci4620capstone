import json

from qiskit_ibm_runtime import QiskitRuntimeService

with open("credentials.json", "r", encoding="utf-8") as file:
    creds = json.load(file)

QiskitRuntimeService.save_account(
    name="premium",
    channel="ibm_quantum_platform",
    token=creds["apikey"],
    instance=creds["CSCI-4620"],
    set_as_default=False,
    overwrite=True,
)

QiskitRuntimeService.save_account(
    name="dedicated",
    channel="ibm_quantum_platform",
    token=creds["apikey"],
    instance=creds["CSCI-4620-dedicated"],
    set_as_default=True,
    overwrite=True,
)
