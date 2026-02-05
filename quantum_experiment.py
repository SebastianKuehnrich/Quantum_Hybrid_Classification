# quantum_experiment.py
# ============================================
# QUANTUM EXPERIMENT: Mehrfache Messungen
# mit mehreren CNN-Szenarien
# ============================================

import os
import json
import numpy as np
from datetime import datetime
from scipy import stats as scipy_stats
from dotenv import load_dotenv
from qiskit import QuantumCircuit, transpile
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

load_dotenv()
TOKEN = os.getenv("IBM_QUANTUM_TOKEN")

CLASSES = ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']

# Mehrere Szenarien: verschiedene CNN-Softmax-Verteilungen
SCENARIOS = {
    'dominant': {
        'label': 'Klarer Fall (forest dominant)',
        'cnn_output': [0.05, 0.70, 0.08, 0.10, 0.05, 0.02]
    },
    'close': {
        'label': 'Knapper Fall (forest vs glacier)',
        'cnn_output': [0.10, 0.30, 0.25, 0.20, 0.10, 0.05]
    },
    'uniform': {
        'label': 'Gleichverteilung (unsicher)',
        'cnn_output': [0.17, 0.17, 0.17, 0.17, 0.16, 0.16]
    }
}

UNUSED_STATES = ['110', '111']


def prepare_quantum_state(probabilities):
    amplitudes = np.sqrt(probabilities + [0.0, 0.0])
    amplitudes = amplitudes / np.linalg.norm(amplitudes)
    qc = QuantumCircuit(3, 3)
    qc.initialize(amplitudes, [0, 1, 2])
    qc.measure([0, 1, 2], [0, 1, 2])
    return qc


def binary_to_class(binary_str):
    mapping = {
        '000': 'buildings', '001': 'forest', '010': 'glacier',
        '011': 'mountain', '100': 'sea', '101': 'street',
        '110': 'UNUSED', '111': 'UNUSED'
    }
    return mapping.get(binary_str, 'UNKNOWN')


def compute_confidence_interval(values, confidence=0.95):
    """Berechnet Konfidenzintervall mit t-Verteilung (für kleines n)."""
    n = len(values)
    mean = np.mean(values)
    if n < 2:
        return mean, mean, mean
    se = scipy_stats.sem(values)
    ci = scipy_stats.t.interval(confidence, df=n - 1, loc=mean, scale=se)
    return ci[0], ci[1], se


def run_scenario(scenario_key, backend, sampler, n_runs=10, shots_per_run=1000):
    """Führt ein einzelnes Szenario auf dem Quantum-Backend aus."""
    scenario = SCENARIOS[scenario_key]
    cnn_output = scenario['cnn_output']

    print(f"\n{'=' * 70}")
    print(f"  SZENARIO: {scenario['label']}")
    print(f"  CNN-Output: {cnn_output}")
    print(f"{'=' * 70}")

    qc = prepare_quantum_state(cnn_output)
    qc_transpiled = transpile(qc, backend=backend, optimization_level=3)

    all_results = []
    all_class_counts = []

    for run in range(n_runs):
        print(f"\n--- Run {run + 1}/{n_runs} ---")

        job = sampler.run([qc_transpiled], shots=shots_per_run)
        print(f"Job ID: {job.job_id()}")

        result = job.result()
        counts = result[0].data.c.get_counts()

        # Klassen zählen + UNUSED tracken
        class_counts = {cls: 0 for cls in CLASSES}
        unused_count = 0
        for binary, count in counts.items():
            cls = binary_to_class(binary)
            if cls in CLASSES:
                class_counts[cls] += count
            elif cls in ('UNUSED', 'UNKNOWN'):
                unused_count += count

        valid_shots = shots_per_run - unused_count

        # Winner
        winner = max(class_counts, key=class_counts.get)
        winner_pct = class_counts[winner] / valid_shots * 100 if valid_shots > 0 else 0
        noise_pct = unused_count / shots_per_run * 100

        print(f"Winner: {winner} ({winner_pct:.1f}%)")
        if unused_count > 0:
            print(f"Noise Leakage: {unused_count} shots ({noise_pct:.1f}%)")

        all_results.append({
            'run': run + 1,
            'job_id': job.job_id(),
            'raw_counts': counts,
            'class_counts': class_counts,
            'unused_count': unused_count,
            'valid_shots': valid_shots,
            'noise_leakage_pct': round(noise_pct, 2),
            'winner': winner
        })
        all_class_counts.append(class_counts)

    # Statistik berechnen (normiert auf valid_shots)
    stats = {}
    for cls in CLASSES:
        values = [
            r[cls] / all_results[i]['valid_shots'] * 100
            for i, r in enumerate(all_class_counts)
        ]
        ci_low, ci_high, se = compute_confidence_interval(values)
        stats[cls] = {
            'expected': cnn_output[CLASSES.index(cls)] * 100,
            'mean': round(float(np.mean(values)), 2),
            'std': round(float(np.std(values, ddof=1)), 2),
            'min': round(float(np.min(values)), 2),
            'max': round(float(np.max(values)), 2),
            'ci_95_low': round(float(ci_low), 2),
            'ci_95_high': round(float(ci_high), 2)
        }

    # Noise-Leakage Statistik
    noise_values = [r['noise_leakage_pct'] for r in all_results]
    noise_stats = {
        'mean_pct': round(float(np.mean(noise_values)), 2),
        'max_pct': round(float(np.max(noise_values)), 2),
        'total_unused_shots': sum(r['unused_count'] for r in all_results)
    }

    # Ausgabe
    print(f"\n{'Klasse':<12} | {'Erwartet':>8} | {'Mittel':>8} | {'Std':>6} | {'95%-KI':>16} | {'Δ':>6}")
    print("-" * 75)

    for cls in CLASSES:
        s = stats[cls]
        delta = s['mean'] - s['expected']
        print(
            f"{cls:<12} | {s['expected']:>7.1f}% | {s['mean']:>7.1f}% | {s['std']:>5.2f}% | "
            f"[{s['ci_95_low']:>5.1f}, {s['ci_95_high']:>5.1f}]% | {delta:>+5.1f}%")

    print(f"\nNoise Leakage: {noise_stats['mean_pct']:.2f}% "
          f"(max: {noise_stats['max_pct']:.2f}%, "
          f"total: {noise_stats['total_unused_shots']} ungültige Shots)")

    # Winner-Verteilung
    winners = [r['winner'] for r in all_results]
    print(f"\nWinner-Verteilung über {n_runs} Runs:")
    for cls in CLASSES:
        count = winners.count(cls)
        if count > 0:
            print(f"  {cls}: {count}x ({count / n_runs * 100:.0f}%)")

    return {
        'scenario': scenario_key,
        'label': scenario['label'],
        'cnn_output': cnn_output,
        'results': all_results,
        'statistics': stats,
        'noise_stats': noise_stats
    }


def run_experiment(scenario_keys=None, n_runs=10, shots_per_run=1000):
    if scenario_keys is None:
        scenario_keys = list(SCENARIOS.keys())

    print("=" * 70)
    print("  QUANTUM EXPERIMENT: CNN + IBM QUANTUM COMPUTER")
    print("=" * 70)
    print(f"Datum: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Szenarien: {len(scenario_keys)} | Runs pro Szenario: {n_runs} | Shots pro Run: {shots_per_run}")

    # Setup
    service = QiskitRuntimeService(channel="ibm_quantum_platform")
    backend = service.least_busy(operational=True, simulator=False)

    print(f"\nBackend: {backend.name}")
    print(f"Qubits: {backend.num_qubits}")

    sampler = SamplerV2(backend)

    # Alle Szenarien durchführen
    all_scenarios = {}
    for key in scenario_keys:
        scenario_data = run_scenario(key, backend, sampler, n_runs, shots_per_run)
        all_scenarios[key] = scenario_data

    # Ergebnisse speichern
    experiment_data = {
        'timestamp': datetime.now().isoformat(),
        'backend': backend.name,
        'n_qubits': backend.num_qubits,
        'n_runs': n_runs,
        'shots_per_run': shots_per_run,
        'classes': CLASSES,
        'scenarios': all_scenarios
    }

    filename = f"quantum_experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(filename, 'w') as f:
        json.dump(experiment_data, f, indent=2, default=str)

    print(f"\n{'=' * 70}")
    print(f"Ergebnisse gespeichert: {filename}")
    print(f"{'=' * 70}")

    return experiment_data


if __name__ == "__main__":
    data = run_experiment(n_runs=10, shots_per_run=1000)
