# quantum_simulation.py
# ============================================
# Quanten-Simulation für Klassifikation
# ============================================

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Vor allen anderen matplotlib imports!
import matplotlib.pyplot as plt
from dataclasses import dataclass


# ============================================
# 1. Qubit-Klasse (Superposition simulieren)
# ============================================
@dataclass
class Qubit:
    """Ein Qubit das 0 UND 1 gleichzeitig sein kann"""
    alpha: complex = 1.0  # Amplitude für |0⟩
    beta: complex = 0.0  # Amplitude für |1⟩

    @property
    def prob_0(self):
        """Wahrscheinlichkeit für 0"""
        return abs(self.alpha) ** 2

    @property
    def prob_1(self):
        """Wahrscheinlichkeit für 1"""
        return abs(self.beta) ** 2

    def hadamard(self):
        """Hadamard-Gate: Bringt Qubit in Superposition (50/50)"""
        new_alpha = (self.alpha + self.beta) / np.sqrt(2)
        new_beta = (self.alpha - self.beta) / np.sqrt(2)
        self.alpha, self.beta = new_alpha, new_beta
        return self

    def measure(self):
        """Messung: Kollabiert Superposition zu 0 oder 1"""
        result = 0 if np.random.random() < self.prob_0 else 1
        # Nach Messung: Zustand kollabiert
        if result == 0:
            self.alpha, self.beta = 1.0, 0.0
        else:
            self.alpha, self.beta = 0.0, 1.0
        return result

    def __repr__(self):
        return f"|ψ⟩ = {self.alpha:.3f}|0⟩ + {self.beta:.3f}|1⟩  (P(0)={self.prob_0:.1%}, P(1)={self.prob_1:.1%})"


# ============================================
# 2. Quanten-Klassifikator (6 Klassen)
# ============================================
class QuantumClassifier:
    """Simuliert Quanten-Klassifikation für 6 Klassen"""

    def __init__(self, classes):
        self.classes = classes
        self.n_classes = len(classes)
        # 6 Qubits - eines pro Klasse
        self.qubits = [Qubit() for _ in range(self.n_classes)]

    def superposition_all(self):
        """Alle Qubits in Superposition bringen"""
        for q in self.qubits:
            q.hadamard()
        print("Alle Qubits in Superposition!")
        self._show_state()

    def set_probabilities(self, probs):
        """Setze Wahrscheinlichkeiten basierend auf CNN-Output"""
        # Normalisieren
        probs = np.array(probs) / sum(probs)

        for i, (q, p) in enumerate(zip(self.qubits, probs)):
            # Amplitude = sqrt(Wahrscheinlichkeit)
            q.alpha = np.sqrt(1 - p)
            q.beta = np.sqrt(p)

        print("\nWahrscheinlichkeiten aus CNN übernommen:")
        self._show_state()

    def measure_all(self):
        """Messung: Welche Klasse 'gewinnt'?"""
        print("\n🔬 MESSUNG - Superposition kollabiert...")

        # Wahrscheinlichkeiten sammeln
        probs = [q.prob_1 for q in self.qubits]
        probs = np.array(probs) / sum(probs)  # Normalisieren

        # Gewichtete Zufallsauswahl (wie Quanten-Messung)
        result_idx = np.random.choice(self.n_classes, p=probs)

        print(f"\n✓ Ergebnis: {self.classes[result_idx]}")
        return self.classes[result_idx]

    def _show_state(self):
        """Zeigt aktuellen Quanten-Zustand"""
        for i, (cls, q) in enumerate(zip(self.classes, self.qubits)):
            bar = "█" * int(q.prob_1 * 20)
            print(f"  {cls:12} |{bar:20}| {q.prob_1:.1%}")


# ============================================
# 3. Simulation: Klassisch vs Quanten
# ============================================
def simulate_classification():
    print("=" * 60)
    print("QUANTEN-KLASSIFIKATION SIMULATION")
    print("=" * 60)

    # Unsere 6 Klassen
    CLASSES = ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']

    # --- KLASSISCH ---
    print("\n KLASSISCH (dein CNN):")
    print("-" * 40)
    # Simulierte CNN-Ausgabe (Softmax)
    cnn_output = [0.05, 0.70, 0.08, 0.10, 0.05, 0.02]

    print("Softmax Output:")
    for cls, prob in zip(CLASSES, cnn_output):
        bar = "█" * int(prob * 30)
        print(f"  {cls:12} |{bar:30}| {prob:.1%}")

    klassisch_result = CLASSES[np.argmax(cnn_output)]
    print(f"\n→ Klassische Entscheidung: {klassisch_result} (immer gleich!)")

    # --- QUANTEN ---
    print("\n\n⚛️  QUANTEN-SIMULATION:")
    print("-" * 40)

    qc = QuantumClassifier(CLASSES)

    # Schritt 1: Superposition
    print("\n1️⃣  Initiale Superposition:")
    qc.superposition_all()

    # Schritt 2: CNN-Wahrscheinlichkeiten einprägen
    print("\n2️⃣  CNN-Wahrscheinlichkeiten übernehmen:")
    qc.set_probabilities(cnn_output)

    # Schritt 3: Mehrfach messen (zeigt probabilistische Natur)
    print("\n3️⃣  10 Messungen durchführen:")
    print("-" * 40)
    results = []
    for i in range(10):
        qc.set_probabilities(cnn_output)  # Reset
        result = qc.measure_all()
        results.append(result)
        print(f"    Messung {i + 1}: {result}")

    # Statistik
    print("\n📈 STATISTIK:")
    print("-" * 40)
    for cls in CLASSES:
        count = results.count(cls)
        bar = "█" * (count * 3)
        print(f"  {cls:12} |{bar:30}| {count}/10")

    # Vergleich
    print("\n\n VERGLEICH:")
    print("=" * 60)
    print(f"  Klassisch: Immer '{klassisch_result}' (deterministisch)")
    print(f"  Quanten:   Verschiedene Ergebnisse (probabilistisch)")
    print("\n  → Quanten nutzt ALLE Möglichkeiten gleichzeitig,")
    print("    bis die Messung den Zustand 'kollabiert'.")


# ============================================
# 4. Visualisierung: Superposition vs Kollaps
# ============================================
def visualize_superposition():
    print("\n" + "=" * 60)
    print("VISUALISIERUNG: SUPERPOSITION → KOLLAPS")
    print("=" * 60)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    CLASSES = ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#4169E1', '#FFD93D']

    # 1. Superposition (alle gleich)
    ax = axes[0]
    probs = [1 / 6] * 6
    bars = ax.bar(CLASSES, probs, color=colors, alpha=0.7)
    ax.set_title('1️⃣ Superposition\n(Alle Zustände gleichzeitig)', fontsize=12)
    ax.set_ylabel('Wahrscheinlichkeit')
    ax.set_ylim(0, 1)
    ax.tick_params(axis='x', rotation=45)
    for bar, p in zip(bars, probs):
        ax.text(bar.get_x() + bar.get_width() / 2, p + 0.02, f'{p:.1%}',
                ha='center', fontsize=9)

    # 2. Nach CNN (gewichtete Superposition)
    ax = axes[1]
    probs = [0.05, 0.70, 0.08, 0.10, 0.05, 0.02]
    bars = ax.bar(CLASSES, probs, color=colors, alpha=0.7)
    ax.set_title('2️⃣ CNN-Gewichtung\n(Verschränkte Wahrscheinlichkeiten)', fontsize=12)
    ax.set_ylabel('Wahrscheinlichkeit')
    ax.set_ylim(0, 1)
    ax.tick_params(axis='x', rotation=45)
    for bar, p in zip(bars, probs):
        ax.text(bar.get_x() + bar.get_width() / 2, p + 0.02, f'{p:.1%}',
                ha='center', fontsize=9)

    # 3. Nach Messung (kollabiert)
    ax = axes[2]
    probs = [0, 1, 0, 0, 0, 0]  # Kollabiert zu 'forest'
    bars = ax.bar(CLASSES, probs, color=colors, alpha=0.7)
    ax.set_title('3️⃣ Nach Messung\n(Zustand kollabiert)', fontsize=12)
    ax.set_ylabel('Wahrscheinlichkeit')
    ax.set_ylim(0, 1)
    ax.tick_params(axis='x', rotation=45)
    ax.annotate('KOLLAPS!', xy=(1, 1), fontsize=14, color='red',
                fontweight='bold', ha='center')

    plt.tight_layout()
    plt.savefig('quantum_superposition.png', dpi=150)
    plt.show()
    print("\nBild gespeichert: quantum_superposition.png")


# ============================================
# Main
# ============================================
if __name__ == "__main__":
    simulate_classification()
    visualize_superposition()

    print("\n" + "=" * 60)
    print(" FAZIT")
    print("=" * 60)
    print("""
    KLASSISCH (dein CNN):
    → Softmax gibt Wahrscheinlichkeiten
    → argmax wählt IMMER die höchste
    → Deterministisch: Gleiches Input = Gleiches Output

    QUANTEN:
    → Qubit ist 0 UND 1 GLEICHZEITIG (Superposition)
    → Erst bei Messung wird EIN Zustand 'real'
    → Probabilistisch: Gleiches Input = Verschiedene Outputs

    VORTEIL QUANTEN:
    → N Qubits = 2^N Zustände GLEICHZEITIG berechnen
    → 50 Qubits > alle klassischen Computer zusammen
    """)