# quantum_real.py
import os
from dotenv import load_dotenv
from qiskit import QuantumCircuit
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

# .env laden
load_dotenv()
TOKEN = os.getenv("IBM_QUANTUM_TOKEN")

if not TOKEN:
    raise ValueError("IBM_QUANTUM_TOKEN nicht in .env gefunden!")

# Einmalig Account speichern
QiskitRuntimeService.save_account(
    channel="ibm_quantum_platform",
    token=TOKEN,
    overwrite=True
)

# Service starten
service = QiskitRuntimeService(channel="ibm_quantum")

# Quantum Circuit: Superposition
qc = QuantumCircuit(1, 1)
qc.h(0)          # Hadamard Gate
qc.measure(0, 0)

print("=" * 50)
print("QUANTUM CIRCUIT")
print("=" * 50)
print(qc.draw())

# Echten Quantencomputer wählen
backend = service.least_busy(operational=True, simulator=False)
print(f"\n🖥️  Backend: {backend.name}")
print("⏳ Warte auf Quantencomputer...")

# Ausführen
sampler = SamplerV2(backend)
job = sampler.run([qc], shots=1000)
result = job.result()

# Ergebnisse
counts = result[0].data.c.get_counts()

print("\n" + "=" * 50)
print("🔬 ECHTE QUANTEN-MESSUNGEN")
print("=" * 50)
print(f"  |0⟩ : {counts.get('0', 0):4} mal ({counts.get('0', 0)/10:.1f}%)")
print(f"  |1⟩ : {counts.get('1', 0):4} mal ({counts.get('1', 0)/10:.1f}%)")
print("\n→ Perfekte Superposition wäre 50/50")
print("→ Abweichung = echtes Quantenrauschen!")
