# Hybrid Quantum-Classical Image Classification

Integration eines Convolutional Neural Networks (CNN) mit dem IBM Quantum Computer (156-Qubit IBM Fez) zur probabilistischen Bildklassifikation.

## Idee

Klassische CNNs treffen Entscheidungen deterministisch per `argmax` auf die Softmax-Ausgabe. Dieses Projekt untersucht, ob Quantenmessung die vollstaendige Wahrscheinlichkeitsverteilung bewahren kann und wie sich Quantenrauschen auf die Klassifikationsentscheidung auswirkt.

**Ansatz:** Die 6-Klassen-Softmax-Wahrscheinlichkeiten des CNNs werden per Amplitude Encoding in 3 Qubits kodiert. Durch wiederholte Quantenmessung entsteht eine probabilistische Verteilung, die mit der klassischen CNN-Vorhersage verglichen wird.

```
Input-Bild --> CNN --> Softmax [0.05, 0.70, 0.08, 0.10, 0.05, 0.02]
                          |
                    Amplitude Encoding (alpha_i = sqrt(p_i))
                          |
                    3-Qubit Zustand |psi> = Summe alpha_i |i>
                          |
                    IBM Quantum (1000 Messungen)
                          |
                    Probabilistische Klassifikation
```

## Experimentdesign

Das Experiment testet 3 Szenarien, um die Auswirkung von Quantenrauschen unter verschiedenen Bedingungen zu untersuchen:

| Szenario | Verteilung | Fragestellung |
|---|---|---|
| **Dominant** | `[0.05, 0.70, 0.08, 0.10, 0.05, 0.02]` | Bleibt ein klarer Favorit stabil? |
| **Knapp** | `[0.10, 0.30, 0.25, 0.20, 0.10, 0.05]` | Kann Rauschen die Entscheidung kippen? |
| **Gleichverteilt** | `[0.17, 0.17, 0.17, 0.17, 0.16, 0.16]` | Wie verhaelt sich Rauschen bei Unsicherheit? |

Jedes Szenario wird mit 10 Runs a 1000 Shots auf echtem Quantum-Backend ausgefuehrt.

## Ergebnisse

- **Fidelity:** RMSE 1.24% zwischen CNN und Quantenmessung (dominantes Szenario)
- **Korrelation:** 0.998 (nahezu perfekte Wahrscheinlichkeitserhaltung)
- **Winner Accuracy:** 100% im dominanten Szenario
- **Noise Leakage:** ~0.3% ungueltige Qubit-Zustaende (110, 111)

Die detaillierte Auswertung mit allen Szenarien liegt in den generierten Visualisierungen.

## Projektstruktur

```
quantum_experiment.py       # Multi-Szenario Experiment (Hauptskript)
quantum_hybrid.py           # Einzellauf: CNN + Quantum
Quantum_simulation.py       # Simulation ohne Hardware (Lehrzwecke)
quantum_real.py             # Minimaler IBM Quantum Verbindungstest
visualize_results.py        # Visualisierung der Ergebnisse aus JSON
quantum_report.md           # Technischer Bericht
```

## Visualisierungen

| Datei | Inhalt |
|---|---|
| `fig1_comparison.png` | CNN Expected vs Quantum Measured mit 95%-Konfidenzintervallen |
| `fig2_architecture.png` | Pipeline-Architektur Diagramm |
| `fig3_runs.png` | Ergebnisse pro Run |
| `fig4_error_analysis.png` | Fehleranalyse + Noise Leakage |
| `fig5_dashboard.png` | Summary Dashboard |
| `fig6_scenarios.png` | Vergleich aller 3 Szenarien |

## Setup

### Voraussetzungen

- Python 3.13+
- IBM Quantum Account ([quantum.ibm.com](https://quantum.ibm.com))

### Installation

```bash
pip install qiskit qiskit-ibm-runtime numpy matplotlib scipy python-dotenv
```

### Konfiguration

`.env` Datei im Projektroot erstellen:
```
IBM_QUANTUM_TOKEN=dein_token_hier
```

### Ausfuehrung

```bash
# Experiment starten (3 Szenarien, 10 Runs, echte Hardware)
python quantum_experiment.py

# Visualisierungen generieren (laedt automatisch neueste JSON)
python visualize_results.py

# Simulation ohne Hardware
python Quantum_simulation.py
```

## Technologie

- **Quantum:** Qiskit 1.x, qiskit-ibm-runtime
- **Hardware:** IBM Fez (156 Qubits, Heron-Prozessor)
- **ML:** TensorFlow/Keras (CNN Training)
- **Daten:** Intel Image Classification Dataset (6 Klassen, 150x150 RGB)
- **Analyse:** NumPy, SciPy, Matplotlib
