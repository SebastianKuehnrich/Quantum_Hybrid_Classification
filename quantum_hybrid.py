# quantum_hybrid.py
# ============================================
# HYBRID: CNN + Quantum Computer
# ============================================

import os
import numpy as np
from dotenv import load_dotenv
from qiskit import QuantumCircuit, transpile
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

# .env laden
load_dotenv()
TOKEN = os.getenv("IBM_QUANTUM_TOKEN")

if not TOKEN:
    raise ValueError("IBM_QUANTUM_TOKEN nicht in .env gefunden!")

# ============================================
# Konfiguration
# ============================================
CLASSES = ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']
CNN_OUTPUT = [0.05, 0.70, 0.08, 0.10, 0.05, 0.02]


# ============================================
# 1. Quantum State Preparation
# ============================================
def prepare_quantum_state(probabilities):
    """
    Kodiert 6 Klassen-Wahrscheinlichkeiten in 3 Qubits.
    3 Qubits = 2³ = 8 Zustände (wir nutzen 6)
    """
    amplitudes = np.sqrt(probabilities + [0.0, 0.0])
    amplitudes = amplitudes / np.linalg.norm(amplitudes)

    qc = QuantumCircuit(3, 3)
    qc.initialize(amplitudes, [0, 1, 2])
    qc.measure([0, 1, 2], [0, 1, 2])

    return qc


# ============================================
# 2. Binär zu Klasse
# ============================================
def binary_to_class(binary_str):
    """Konvertiert Qubit-Messung zu Klasse"""
    mapping = {
        '000': 'buildings',
        '001': 'forest',
        '010': 'glacier',
        '011': 'mountain',
        '100': 'sea',
        '101': 'street',
        '110': 'UNUSED',
        '111': 'UNUSED'
    }
    return mapping.get(binary_str, 'UNKNOWN')


# ============================================
# 3. Main
# ============================================
def main():
    print("=" * 60)
    print("🧠 CNN + ⚛️  QUANTUM HYBRID CLASSIFIER")
    print("=" * 60)

    # CNN Output anzeigen
    print("\n📊 CNN SOFTMAX OUTPUT:")
    print("-" * 40)
    for cls, prob in zip(CLASSES, CNN_OUTPUT):
        bar = "█" * int(prob * 30)
        print(f"  {cls:12} |{bar:30}| {prob:.1%}")

    klassisch = CLASSES[np.argmax(CNN_OUTPUT)]
    print(f"\n→ Klassische Entscheidung: {klassisch}")

    # Quantum Circuit erstellen
    print("\n" + "=" * 60)
    print("⚛️  QUANTUM CIRCUIT (vor Transpilation)")
    print("=" * 60)
    qc = prepare_quantum_state(CNN_OUTPUT)
    print(qc.draw())

    # IBM Quantum Service
    print("\n" + "=" * 60)
    print("🔌 VERBINDE MIT QUANTUM COMPUTER")
    print("=" * 60)

    service = QiskitRuntimeService(channel="ibm_quantum_platform")
    backend = service.least_busy(operational=True, simulator=False)
    print(f"✓ Backend: {backend.name}")
    print(f"✓ Qubits: {backend.num_qubits}")

    # WICHTIG: Circuit für echte Hardware transpilieren
    print("\n🔧 Transpiliere Circuit für Hardware...")
    qc_transpiled = transpile(qc, backend=backend, optimization_level=3)
    print(f"✓ Transpilation fertig")
    print(f"✓ Gates: {dict(qc_transpiled.count_ops())}")

    print("\n⏳ Job wird an Quantum Computer gesendet...")

    # Ausführen mit TRANSPILIERTEM Circuit
    sampler = SamplerV2(backend)
    job = sampler.run([qc_transpiled], shots=1000)

    print(f"✓ Job ID: {job.job_id()}")
    print("⏳ Warte auf Ergebnis... (kann 1-5 Minuten dauern)")

    result = job.result()

    # Ergebnisse auswerten
    counts = result[0].data.c.get_counts()

    print("\n" + "=" * 60)
    print("🔬 QUANTUM MESSUNGEN (1000 Shots)")
    print("=" * 60)

    sorted_counts = sorted(counts.items(), key=lambda x: x[1], reverse=True)

    class_counts = {cls: 0 for cls in CLASSES}

    for binary, count in sorted_counts:
        cls = binary_to_class(binary)
        if cls in CLASSES:
            class_counts[cls] += count
        pct = count / 10
        bar = "█" * int(pct / 3)
        print(f"  |{binary}⟩ = {cls:12} : {count:4}x ({pct:.1f}%)")

    # Zusammenfassung
    print("\n" + "-" * 40)
    print("ZUSAMMENFASSUNG:")
    print("-" * 40)

    for cls in CLASSES:
        count = class_counts[cls]
        bar = "█" * int(count / 30)
        print(f"  {cls:12} |{bar:30}| {count:4}x ({count / 10:.1f}%)")

    quantum_result = max(class_counts, key=class_counts.get)

    print("\n" + "=" * 60)
    print("📊 VERGLEICH")
    print("=" * 60)
    print(f"  CNN (klassisch):    {klassisch}")
    print(f"  CNN + Quantum:      {quantum_result}")
    print("\n  → Quantum misst probabilistisch!")


if __name__ == "__main__":
    main()