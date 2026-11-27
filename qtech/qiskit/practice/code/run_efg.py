"""Parts e)-g): SWAP test for |<+|+>|^2 on real IBM hardware.

First run submits a job and stores its id in data/efg_job.json; later runs reload that job
(no new QPU time is used). Run from practice/:  python code/run_efg.py
"""
import json
from pathlib import Path
import numpy as np
from qiskit import QuantumRegister, ClassicalRegister, QuantumCircuit
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"; DATA.mkdir(exist_ok=True)
JOBFILE = DATA / "efg_job.json"
BACKEND = "ibm_marrakesh"
SHOTS = 4096

# ---- circuit (same as Composer, part d) ----
qreg_q = QuantumRegister(3, 'q')
creg_c = ClassicalRegister(1, 'c')
circuit = QuantumCircuit(qreg_q, creg_c)
circuit.h(qreg_q[1])                      # |psi> = |+>
circuit.h(qreg_q[2])                      # |phi> = |+>
circuit.barrier(qreg_q[0], qreg_q[1], qreg_q[2])
circuit.h(qreg_q[0])
circuit.cswap(qreg_q[0], qreg_q[1], qreg_q[2])
circuit.h(qreg_q[0])
circuit.measure(qreg_q[0], creg_c[0])

service = QiskitRuntimeService()

if JOBFILE.exists():
    info = json.loads(JOBFILE.read_text())
    job = service.job(info["job_id"])
    backend = service.backend(info["backend"])
    print("Reloading job", info["job_id"])
else:
    backend = service.backend(BACKEND)
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
    isa = pm.run(circuit)
    job = Sampler(backend).run([isa], shots=SHOTS)
    JOBFILE.write_text(json.dumps({"job_id": job.job_id(), "backend": backend.name, "shots": SHOTS}))
    print("Submitted job", job.job_id(), "to", backend.name)

res = job.result()            # waits for the job
counts = res[0].join_data().get_counts()

# transpiled circuit that actually ran (stored by the service)
isa = job.inputs["quantum_program"].items[0].circuit
ops = dict(isa.count_ops())
layout = isa.layout.initial_index_layout(filter_ancillas=True)      # virtual q0,q1,q2 -> physical
final_layout = isa.layout.final_index_layout(filter_ancillas=True)  # where they end (after routing)
n2q = sum(1 for inst in isa.data if inst.operation.num_qubits == 2)

# ---- hardware properties of the chosen qubits ----
target = backend.target
props = backend.properties()
def q_info(q):
    return {"q": q, "T1_us": props.t1(q)*1e6, "T2_us": props.t2(q)*1e6,
            "readout_err": props.readout_error(q)}
def cz_err(a, b):
    for pair in ((a, b), (b, a)):
        if "cz" in target and pair in target["cz"]:
            return target["cz"][pair].error
    return None
coupling = set(map(tuple, backend.coupling_map.get_edges()))
edges = [(a, b) for i, a in enumerate(layout) for b in layout[i+1:] if (a, b) in coupling or (b, a) in coupling]

all_cz = [p.error for p in target["cz"].values() if p and p.error is not None]
all_ro = [props.readout_error(q) for q in range(backend.num_qubits)]

out = {
    "job_id": job.job_id(), "backend": backend.name, "shots": sum(counts.values()), "counts": counts,
    "ops": ops, "depth": isa.depth(), "n_2q": n2q,
    "layout_virtual_to_physical": layout, "final_layout": final_layout,
    "qubits": [q_info(q) for q in layout],
    "edges": [{"pair": e, "cz_err": cz_err(*e)} for e in edges],
    "device_median_cz_err": float(np.median(all_cz)),
    "device_median_readout_err": float(np.median(all_ro)),
}
(DATA / "efg_results.json").write_text(json.dumps(out, indent=1))

# transpiled-circuit figure for f)
(ROOT / "figures").mkdir(exist_ok=True)
fig = isa.draw("mpl", idle_wires=False, plot_barriers=False, fold=26)
fig.savefig(ROOT / "figures" / "transpiled_efg.pdf", bbox_inches="tight")
print(json.dumps(out, indent=1))
