# visualize_results.py
# ============================================
# Professional Visualizations for Portfolio
# Dynamisch aus JSON-Ergebnissen generiert
# ============================================

import json
import sys
import glob
import os
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from scipy import stats as scipy_stats

matplotlib.use('Agg')

# Set professional style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['figure.titlesize'] = 16

COLORS = {
    'buildings': '#FF6B6B',
    'forest': '#4ECDC4',
    'glacier': '#45B7D1',
    'mountain': '#96CEB4',
    'sea': '#4169E1',
    'street': '#FFD93D'
}

SCENARIO_COLORS = {
    'dominant': '#2E86AB',
    'close': '#A23B72',
    'uniform': '#F18F01'
}


def load_experiment_data(filepath=None):
    """Lädt die neueste JSON-Experimentdatei oder eine spezifische Datei."""
    if filepath:
        with open(filepath) as f:
            return json.load(f)

    # Neueste Datei finden
    files = glob.glob("quantum_experiment_*.json")
    if not files:
        print("FEHLER: Keine Experiment-JSON-Dateien gefunden.")
        sys.exit(1)

    latest = max(files, key=os.path.getmtime)
    print(f"Lade: {latest}")
    with open(latest) as f:
        return json.load(f)


def is_multi_scenario(data):
    """Prüft ob die Daten das neue Multi-Szenario-Format haben."""
    return 'scenarios' in data


def extract_scenario_data(data, scenario_key):
    """Extrahiert Daten für ein bestimmtes Szenario."""
    scenario = data['scenarios'][scenario_key]
    classes = data['classes']
    stats = scenario['statistics']

    cnn_expected = [stats[cls]['expected'] for cls in classes]
    quantum_mean = [stats[cls]['mean'] for cls in classes]
    quantum_std = [stats[cls]['std'] for cls in classes]
    ci_low = [stats[cls].get('ci_95_low', stats[cls]['mean'] - stats[cls]['std']) for cls in classes]
    ci_high = [stats[cls].get('ci_95_high', stats[cls]['mean'] + stats[cls]['std']) for cls in classes]

    # Volle Run-Daten
    full_run_data = []
    for r in scenario['results']:
        run_dict = {}
        valid = r.get('valid_shots', data['shots_per_run'])
        for cls in classes:
            run_dict[cls] = r['class_counts'][cls] / valid * 100
        full_run_data.append(run_dict)

    return {
        'classes': classes,
        'cnn_expected': cnn_expected,
        'quantum_mean': quantum_mean,
        'quantum_std': quantum_std,
        'ci_low': ci_low,
        'ci_high': ci_high,
        'full_run_data': full_run_data,
        'noise_stats': scenario.get('noise_stats', {}),
        'label': scenario.get('label', scenario_key)
    }


def extract_legacy_data(data):
    """Extrahiert Daten aus dem alten Format (einzelnes Szenario)."""
    classes = data['classes']
    stats = data['statistics']

    cnn_expected = [stats[cls]['expected'] for cls in classes]
    quantum_mean = [stats[cls]['mean'] for cls in classes]
    quantum_std = [stats[cls]['std'] for cls in classes]

    full_run_data = []
    for r in data['results']:
        run_dict = {}
        valid = r.get('valid_shots', data['shots_per_run'])
        for cls in classes:
            run_dict[cls] = r['class_counts'][cls] / valid * 100
        full_run_data.append(run_dict)

    return {
        'classes': classes,
        'cnn_expected': cnn_expected,
        'quantum_mean': quantum_mean,
        'quantum_std': quantum_std,
        'ci_low': [m - s for m, s in zip(quantum_mean, quantum_std)],
        'ci_high': [m + s for m, s in zip(quantum_mean, quantum_std)],
        'full_run_data': full_run_data,
        'noise_stats': {},
        'label': 'Experiment'
    }


# ============================================
# Figure 1: CNN vs Quantum Comparison
# ============================================
def plot_comparison(sd):
    """Vergleich CNN Expected vs Quantum Measured mit Konfidenzintervallen."""
    fig, ax = plt.subplots(figsize=(12, 6))

    classes = sd['classes']
    x = np.arange(len(classes))
    width = 0.35

    # Asymmetrische Error Bars aus Konfidenzintervallen
    ci_err_low = [sd['quantum_mean'][i] - sd['ci_low'][i] for i in range(len(classes))]
    ci_err_high = [sd['ci_high'][i] - sd['quantum_mean'][i] for i in range(len(classes))]

    bars1 = ax.bar(x - width / 2, sd['cnn_expected'], width, label='CNN Expected',
                   color='#2E86AB', alpha=0.8, edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x + width / 2, sd['quantum_mean'], width, label='Quantum Measured (95% KI)',
                   color='#A23B72', alpha=0.8, edgecolor='black', linewidth=0.5,
                   yerr=[ci_err_low, ci_err_high], capsize=5, error_kw={'linewidth': 1.5})

    ax.set_xlabel('Classification Class')
    ax.set_ylabel('Probability (%)')
    ax.set_title(f'CNN Softmax vs Quantum Measurement Results\n{sd["label"]}',
                 fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.legend(loc='upper right', framealpha=0.9)
    ax.set_ylim(0, max(sd['cnn_expected'] + sd['quantum_mean']) * 1.25)

    # Value labels
    for bar, val in zip(bars1, sd['cnn_expected']):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=9)
    for bar, val in zip(bars2, sd['quantum_mean']):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.5,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')

    # Metriken berechnen
    rmse = np.sqrt(np.mean([(m - e) ** 2 for m, e in zip(sd['quantum_mean'], sd['cnn_expected'])]))
    corr = np.corrcoef(sd['cnn_expected'], sd['quantum_mean'])[0, 1]
    textstr = f'RMSE: {rmse:.2f}%\nCorrelation: {corr:.3f}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=props)

    plt.tight_layout()
    return fig


# ============================================
# Figure 2: Quantum Pipeline Architecture
# ============================================
def plot_architecture(data):
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis('off')

    ax.text(7, 9.5, 'Hybrid Quantum-Classical Classification Pipeline',
            ha='center', fontsize=18, fontweight='bold')

    boxes = [
        (1, 6.5, 2.5, 1.5, 'INPUT\nIMAGE', '#E8F4FD'),
        (4.5, 6.5, 2.5, 1.5, 'CNN\n(TensorFlow)', '#FFE4B5'),
        (8, 6.5, 2.5, 1.5, 'SOFTMAX\nOutput', '#E8F4FD'),
        (11, 6.5, 2.5, 1.5, 'AMPLITUDE\nEncoding', '#DDA0DD'),
        (6.25, 3, 3, 2, f'IBM QUANTUM\nCOMPUTER\n({data.get("n_qubits", 156)} Qubits)', '#98FB98'),
        (6.25, 0.3, 3, 1.5, 'MEASUREMENT\nResult', '#FFB6C1'),
    ]

    for bx, by, w, h, text, color in boxes:
        rect = mpatches.FancyBboxPatch((bx, by), w, h, boxstyle="round,pad=0.05",
                                       facecolor=color, edgecolor='black', linewidth=2)
        ax.add_patch(rect)
        ax.text(bx + w / 2, by + h / 2, text, ha='center', va='center',
                fontsize=11, fontweight='bold')

    arrow_style = dict(arrowstyle='->', color='#333', lw=2)
    ax.annotate('', xy=(4.4, 7.25), xytext=(3.6, 7.25), arrowprops=arrow_style)
    ax.annotate('', xy=(7.9, 7.25), xytext=(7.1, 7.25), arrowprops=arrow_style)
    ax.annotate('', xy=(10.9, 7.25), xytext=(10.6, 7.25), arrowprops=arrow_style)
    ax.annotate('', xy=(9.25, 5.1), xytext=(12.25, 6.4), arrowprops=arrow_style)
    ax.annotate('', xy=(7.75, 1.9), xytext=(7.75, 2.9), arrowprops=arrow_style)

    ax.text(7, 5.5, 'Qiskit\nTranspile', ha='center', fontsize=9, style='italic')
    ax.text(7.75, 2.4, f'{data.get("shots_per_run", 1000)}\nshots', ha='center', fontsize=9, style='italic')

    plt.tight_layout()
    return fig


# ============================================
# Figure 3: Run-by-Run Results
# ============================================
def plot_runs(sd):
    n_runs = len(sd['full_run_data'])
    classes = sd['classes']

    fig, axes = plt.subplots(1, min(n_runs, 10), figsize=(min(n_runs * 3.2, 20), 4), sharey=True)
    if n_runs == 1:
        axes = [axes]

    for idx in range(min(n_runs, 10)):
        ax = axes[idx]
        run_data = sd['full_run_data'][idx]
        values = [run_data[cls] for cls in classes]
        colors_list = [COLORS[cls] for cls in classes]

        bars = ax.bar(range(len(classes)), values, color=colors_list,
                      edgecolor='black', linewidth=0.5)

        max_idx = values.index(max(values))
        bars[max_idx].set_edgecolor('red')
        bars[max_idx].set_linewidth(3)

        ax.set_title(f'Run {idx + 1}', fontweight='bold')
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels([c[:4] for c in classes], rotation=45, ha='right', fontsize=8)
        ax.set_ylim(0, max(max(v for rd in sd['full_run_data'] for v in rd.values()), 10) * 1.15)

        if idx == 0:
            ax.set_ylabel('Probability (%)')

        ax.text(max_idx, values[max_idx] + 1, f'{values[max_idx]:.1f}%',
                ha='center', fontsize=8, fontweight='bold', color='red')

    fig.suptitle(f'Quantum Measurement Results: {sd["label"]}\n'
                 f'Red border = winning class',
                 fontweight='bold', fontsize=14)

    plt.tight_layout()
    return fig


# ============================================
# Figure 4: Error Analysis + Noise Leakage
# ============================================
def plot_error_analysis(sd):
    has_noise = bool(sd['noise_stats'])
    ncols = 3 if has_noise else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 5))
    classes = sd['classes']

    # Links: Deviation from expected
    ax1 = axes[0]
    deviations = [q - c for q, c in zip(sd['quantum_mean'], sd['cnn_expected'])]
    colors_list = ['#4ECDC4' if d >= 0 else '#FF6B6B' for d in deviations]

    bars = ax1.barh(classes, deviations, color=colors_list, edgecolor='black', linewidth=0.5)
    ax1.axvline(x=0, color='black', linestyle='-', linewidth=1)
    ax1.set_xlabel('Deviation from Expected (%)')
    ax1.set_title('Quantum Noise Analysis\nDeviation from CNN', fontweight='bold')

    max_dev = max(abs(d) for d in deviations)
    ax1.set_xlim(-max_dev * 1.5, max_dev * 1.5)

    for bar, dev in zip(bars, deviations):
        x_pos = bar.get_width() + 0.1 if dev >= 0 else bar.get_width() - 0.1
        ha = 'left' if dev >= 0 else 'right'
        ax1.text(x_pos, bar.get_y() + bar.get_height() / 2, f'{dev:+.2f}%',
                 va='center', ha=ha, fontsize=10, fontweight='bold')

    # Mitte: Standard deviation (consistency)
    ax2 = axes[1]
    bars = ax2.barh(classes, sd['quantum_std'], color='#9B59B6', edgecolor='black', linewidth=0.5)
    ax2.set_xlabel('Standard Deviation (%)')
    ax2.set_title('Measurement Consistency\nLower = More Consistent', fontweight='bold')
    ax2.set_xlim(0, max(sd['quantum_std']) * 1.5)

    for bar, std in zip(bars, sd['quantum_std']):
        ax2.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
                 f'{std:.2f}%', va='center', fontsize=10)

    avg_std = np.mean(sd['quantum_std'])
    ax2.axvline(x=avg_std, color='red', linestyle='--', linewidth=2, label=f'Mean: {avg_std:.2f}%')
    ax2.legend(loc='lower right')

    # Rechts: Noise Leakage (wenn vorhanden)
    if has_noise:
        ax3 = axes[2]
        noise_per_run = []
        for r in sd.get('results_raw', []):
            noise_per_run.append(r.get('noise_leakage_pct', 0))

        if noise_per_run:
            runs_x = range(1, len(noise_per_run) + 1)
            ax3.bar(runs_x, noise_per_run, color='#E74C3C', edgecolor='black', linewidth=0.5, alpha=0.8)
            ax3.axhline(y=sd['noise_stats']['mean_pct'], color='red', linestyle='--',
                        linewidth=2, label=f'Mean: {sd["noise_stats"]["mean_pct"]:.2f}%')
            ax3.set_xlabel('Run')
            ax3.set_ylabel('Noise Leakage (%)')
            ax3.set_xticks(list(runs_x))
        else:
            # Nur Zusammenfassung zeigen
            ax3.text(0.5, 0.5,
                     f'Mean Noise Leakage:\n{sd["noise_stats"]["mean_pct"]:.2f}%\n\n'
                     f'Max: {sd["noise_stats"]["max_pct"]:.2f}%\n'
                     f'Total Invalid: {sd["noise_stats"]["total_unused_shots"]} shots',
                     transform=ax3.transAxes, ha='center', va='center',
                     fontsize=12, bbox=dict(boxstyle='round', facecolor='#FADBD8', alpha=0.8))
            ax3.set_xticks([])
            ax3.set_yticks([])

        ax3.set_title('Noise Leakage\n(Invalid Qubit States)', fontweight='bold')
        if noise_per_run:
            ax3.legend(loc='upper right')

    plt.tight_layout()
    return fig


# ============================================
# Figure 5: Multi-Scenario Comparison
# ============================================
def plot_scenario_comparison(all_scenario_data, data):
    """Vergleicht alle Szenarien nebeneinander."""
    n_scenarios = len(all_scenario_data)
    first_sd = next(iter(all_scenario_data.values()))
    classes = first_sd['classes']

    fig, axes = plt.subplots(1, n_scenarios, figsize=(6 * n_scenarios, 6), sharey=True)
    if n_scenarios == 1:
        axes = [axes]

    for idx, (key, sd) in enumerate(all_scenario_data.items()):
        ax = axes[idx]
        x = np.arange(len(classes))
        width = 0.35

        ci_err_low = [sd['quantum_mean'][i] - sd['ci_low'][i] for i in range(len(classes))]
        ci_err_high = [sd['ci_high'][i] - sd['quantum_mean'][i] for i in range(len(classes))]

        ax.bar(x - width / 2, sd['cnn_expected'], width, label='CNN Expected',
               color='#2E86AB', alpha=0.7, edgecolor='black', linewidth=0.5)
        ax.bar(x + width / 2, sd['quantum_mean'], width, label='Quantum (95% KI)',
               color='#A23B72', alpha=0.7, edgecolor='black', linewidth=0.5,
               yerr=[ci_err_low, ci_err_high], capsize=4, error_kw={'linewidth': 1.2})

        # RMSE + Korrelation berechnen
        rmse = np.sqrt(np.mean([(m - e) ** 2 for m, e in zip(sd['quantum_mean'], sd['cnn_expected'])]))
        corr = np.corrcoef(sd['cnn_expected'], sd['quantum_mean'])[0, 1]

        # Winner-Analyse
        winners = {}
        for rd in sd['full_run_data']:
            winner = max(rd, key=rd.get)
            winners[winner] = winners.get(winner, 0) + 1

        winner_str = ', '.join(f'{k}: {v}x' for k, v in sorted(winners.items(), key=lambda x: -x[1]))

        ax.set_title(sd['label'], fontweight='bold', fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(classes, rotation=45, ha='right', fontsize=9)

        textstr = f'RMSE: {rmse:.2f}%\nr = {corr:.3f}\nWinners: {winner_str}'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=8,
                verticalalignment='top', bbox=props)

        if idx == 0:
            ax.set_ylabel('Probability (%)')
            ax.legend(loc='upper right', fontsize=8)

    fig.suptitle(f'Scenario Comparison: CNN vs Quantum Across Decision Regimes\n'
                 f'{data.get("backend", "IBM Quantum")} | {data.get("n_runs", "?")} Runs x '
                 f'{data.get("shots_per_run", "?")} Shots',
                 fontweight='bold', fontsize=14)

    plt.tight_layout()
    return fig


# ============================================
# Figure 6: Summary Dashboard
# ============================================
def plot_dashboard(sd, data):
    fig = plt.figure(figsize=(16, 10))
    classes = sd['classes']

    fig.suptitle(f'Hybrid Quantum-Classical Image Classification\n'
                 f'Experiment Summary: {sd["label"]}',
                 fontsize=20, fontweight='bold', y=0.98)

    gs = fig.add_gridspec(3, 3, hspace=0.4, wspace=0.3)

    # Top left: CNN vs Quantum bar chart
    ax1 = fig.add_subplot(gs[0, :2])
    x = np.arange(len(classes))
    width = 0.35

    ci_err_low = [sd['quantum_mean'][i] - sd['ci_low'][i] for i in range(len(classes))]
    ci_err_high = [sd['ci_high'][i] - sd['quantum_mean'][i] for i in range(len(classes))]

    ax1.bar(x - width / 2, sd['cnn_expected'], width, label='CNN Expected', color='#2E86AB', alpha=0.8)
    ax1.bar(x + width / 2, sd['quantum_mean'], width, label='Quantum (95% KI)', color='#A23B72', alpha=0.8,
            yerr=[ci_err_low, ci_err_high], capsize=3)
    ax1.set_ylabel('Probability (%)')
    ax1.set_xticks(x)
    ax1.set_xticklabels(classes, fontsize=9)
    ax1.legend(loc='upper right', fontsize=9)
    ax1.set_title('Probability Distribution Comparison', fontweight='bold')
    ax1.set_ylim(0, max(sd['cnn_expected'] + sd['quantum_mean']) * 1.25)

    # Top right: Key metrics
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axis('off')

    rmse = np.sqrt(np.mean([(m - e) ** 2 for m, e in zip(sd['quantum_mean'], sd['cnn_expected'])]))
    corr = np.corrcoef(sd['cnn_expected'], sd['quantum_mean'])[0, 1]
    n_runs = len(sd['full_run_data'])
    noise_mean = sd['noise_stats'].get('mean_pct', 'N/A')

    metrics = [
        ('Backend', data.get('backend', 'N/A')),
        ('Qubits', f'{data.get("n_qubits", "?")} ({3} used)'),
        ('Total Shots', f'{n_runs * data.get("shots_per_run", 1000):,}'),
        ('Runs', str(n_runs)),
        ('RMSE', f'{rmse:.2f}%'),
        ('Correlation', f'{corr:.3f}'),
        ('Noise Leakage', f'{noise_mean}%' if isinstance(noise_mean, float) else noise_mean),
    ]
    for i, (key, val) in enumerate(metrics):
        ax2.text(0.1, 0.9 - i * 0.13, f'{key}:', fontsize=11, fontweight='bold', transform=ax2.transAxes)
        ax2.text(0.6, 0.9 - i * 0.13, val, fontsize=11, transform=ax2.transAxes)
    ax2.set_title('Experiment Metrics', fontweight='bold', pad=20)

    # Middle: Run results (winner class trajectory)
    ax3 = fig.add_subplot(gs[1, :])
    winner_class = max(classes, key=lambda c: np.mean([rd[c] for rd in sd['full_run_data']]))
    run_winners = [rd[winner_class] for rd in sd['full_run_data']]
    expected_val = sd['cnn_expected'][classes.index(winner_class)]

    x_runs = range(1, n_runs + 1)
    ax3.plot(x_runs, run_winners, 'o-', markersize=10, linewidth=2, color='#4ECDC4')
    ax3.axhline(y=expected_val, color='red', linestyle='--', linewidth=1.5,
                label=f'Expected ({expected_val:.1f}%)')

    # Konfidenzband
    mean_val = np.mean(run_winners)
    std_val = np.std(run_winners, ddof=1) if n_runs > 1 else 0
    ax3.fill_between(x_runs, [mean_val - std_val] * n_runs, [mean_val + std_val] * n_runs,
                     alpha=0.2, color='#4ECDC4', label=f'1 Std ({std_val:.2f}%)')
    ax3.set_xlabel('Run Number')
    ax3.set_ylabel(f'{winner_class.title()} Probability (%)')
    ax3.set_title(f'{winner_class.title()} (Top Class) Across Runs', fontweight='bold')
    ax3.set_xticks(list(x_runs))
    ax3.legend()
    for i, (xv, yv) in enumerate(zip(x_runs, run_winners)):
        ax3.annotate(f'{yv:.1f}%', (xv, yv), textcoords="offset points", xytext=(0, 10),
                     ha='center', fontsize=9)

    # Bottom left: Pie chart
    ax4 = fig.add_subplot(gs[2, 0])
    colors_list = [COLORS[c] for c in classes]
    explode_idx = sd['quantum_mean'].index(max(sd['quantum_mean']))
    explode = [0.1 if i == explode_idx else 0 for i in range(len(classes))]
    ax4.pie(sd['quantum_mean'], labels=classes, colors=colors_list,
            autopct='%1.1f%%', startangle=90, explode=explode)
    ax4.set_title('Mean Quantum\nMeasurement', fontweight='bold')

    # Bottom middle: Deviation chart
    ax5 = fig.add_subplot(gs[2, 1])
    deviations = [q - c for q, c in zip(sd['quantum_mean'], sd['cnn_expected'])]
    colors_dev = ['#4ECDC4' if d >= 0 else '#FF6B6B' for d in deviations]
    x_dev = np.arange(len(classes))
    ax5.bar(x_dev, deviations, color=colors_dev, edgecolor='black')
    ax5.axhline(y=0, color='black', linewidth=1)
    ax5.set_ylabel('Deviation (%)')
    ax5.set_title('Quantum Noise\n(Deviation from Expected)', fontweight='bold')
    ax5.set_xticks(x_dev)
    ax5.set_xticklabels(classes, rotation=45, ha='right', fontsize=8)

    # Bottom right: Hardware info
    ax6 = fig.add_subplot(gs[2, 2])
    ax6.axis('off')
    hw_info = [
        'IBM Quantum Hardware',
        '-' * 25,
        f'Backend: {data.get("backend", "N/A")}',
        f'Total Qubits: {data.get("n_qubits", "?")}',
        f'Qubits Used: 3',
        f'Shots/Run: {data.get("shots_per_run", "?")}',
        '',
        'Experiment Config:',
        f'  Runs: {n_runs}',
        f'  Scenarios: {len(data.get("scenarios", {"_": 1}))}',
    ]
    for i, line in enumerate(hw_info):
        weight = 'bold' if i == 0 else 'normal'
        ax6.text(0.1, 0.95 - i * 0.085, line, fontsize=10, fontweight=weight,
                 transform=ax6.transAxes, family='monospace')

    plt.savefig('fig5_dashboard.png', dpi=300, bbox_inches='tight')
    print("  Saved: fig5_dashboard.png")


# ============================================
# Main
# ============================================
if __name__ == "__main__":
    print("=" * 50)
    print("GENERATING PORTFOLIO VISUALIZATIONS")
    print("=" * 50)

    data = load_experiment_data()
    multi = is_multi_scenario(data)

    if multi:
        # Neues Format: mehrere Szenarien
        scenario_keys = list(data['scenarios'].keys())
        all_sd = {}

        for key in scenario_keys:
            sd = extract_scenario_data(data, key)
            # Noise-Leakage: Raw results für detaillierte Ansicht
            sd['results_raw'] = data['scenarios'][key]['results']
            all_sd[key] = sd

        # Fig 1: Vergleich für das dominante Szenario (oder erstes)
        primary_key = 'dominant' if 'dominant' in all_sd else scenario_keys[0]
        fig1 = plot_comparison(all_sd[primary_key])
        fig1.savefig('fig1_comparison.png', dpi=300, bbox_inches='tight')
        print("  Saved: fig1_comparison.png")
        plt.close(fig1)

        # Fig 2: Architektur
        fig2 = plot_architecture(data)
        fig2.savefig('fig2_architecture.png', dpi=300, bbox_inches='tight')
        print("  Saved: fig2_architecture.png")
        plt.close(fig2)

        # Fig 3: Runs für das dominante Szenario
        fig3 = plot_runs(all_sd[primary_key])
        fig3.savefig('fig3_runs.png', dpi=300, bbox_inches='tight')
        print("  Saved: fig3_runs.png")
        plt.close(fig3)

        # Fig 4: Error Analysis für dominantes Szenario
        fig4 = plot_error_analysis(all_sd[primary_key])
        fig4.savefig('fig4_error_analysis.png', dpi=300, bbox_inches='tight')
        print("  Saved: fig4_error_analysis.png")
        plt.close(fig4)

        # Fig 5: Dashboard für dominantes Szenario
        plot_dashboard(all_sd[primary_key], data)
        plt.close()

        # Fig 6: Multi-Szenario Vergleich (NEU)
        if len(all_sd) > 1:
            fig6 = plot_scenario_comparison(all_sd, data)
            fig6.savefig('fig6_scenarios.png', dpi=300, bbox_inches='tight')
            print("  Saved: fig6_scenarios.png")
            plt.close(fig6)

    else:
        # Altes Format: einzelnes Szenario (Rückwärtskompatibilität)
        sd = extract_legacy_data(data)
        sd['results_raw'] = data.get('results', [])

        fig1 = plot_comparison(sd)
        fig1.savefig('fig1_comparison.png', dpi=300, bbox_inches='tight')
        print("  Saved: fig1_comparison.png")
        plt.close(fig1)

        fig2 = plot_architecture(data)
        fig2.savefig('fig2_architecture.png', dpi=300, bbox_inches='tight')
        print("  Saved: fig2_architecture.png")
        plt.close(fig2)

        fig3 = plot_runs(sd)
        fig3.savefig('fig3_runs.png', dpi=300, bbox_inches='tight')
        print("  Saved: fig3_runs.png")
        plt.close(fig3)

        fig4 = plot_error_analysis(sd)
        fig4.savefig('fig4_error_analysis.png', dpi=300, bbox_inches='tight')
        print("  Saved: fig4_error_analysis.png")
        plt.close(fig4)

        plot_dashboard(sd, data)
        plt.close()

    print("\n" + "=" * 50)
    print("ALL FIGURES GENERATED!")
    print("=" * 50)
    print("\nFiles created:")
    print("  fig1_comparison.png     - CNN vs Quantum comparison")
    print("  fig2_architecture.png   - Pipeline architecture")
    print("  fig3_runs.png           - Run-by-run results")
    print("  fig4_error_analysis.png - Error/noise analysis")
    print("  fig5_dashboard.png      - Summary dashboard")
    if multi and len(data.get('scenarios', {})) > 1:
        print("  fig6_scenarios.png      - Multi-scenario comparison")
