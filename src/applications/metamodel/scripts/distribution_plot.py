import os
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Same path convention as data_exploration.py / rec_model_train.py:
# this script is expected to live at <PhysiBench>/src/applications/metamodel/scripts/.
PROJECT_ROOT = Path(os.environ.get("PHYSIBENCH_ROOT", Path(__file__).resolve().parents[4]))
OUTPUT_ROOT = Path(os.environ.get("METAMODEL_OUTPUT_DIR", PROJECT_ROOT / "output" / "applications" / "metamodel"))
folder = str(OUTPUT_ROOT / "experiments")
PLOTS_DIR = OUTPUT_ROOT / "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

bool_models = sorted(
    d for d in os.listdir(folder)
    if os.path.isdir(os.path.join(folder, d))
)

architectures = ['LSTM', 'RNN', 'MLP_FORECASTING', 'MLP_MONDAL']
architecture_final_smape = {architecture: [] for architecture in architectures}
architecture_sum_smape = {architecture: [] for architecture in architectures}
architecture_mean_smape = {architecture: [] for architecture in architectures}
nan_models = []
missing_files = {architecture: 0 for architecture in architectures}
palette = ['#345995', '#03CEA4', '#FB4D3D', '#CA1551']


def make_violin_plot(metric_by_architecture, output_name, y_label, title):
    labels = [a for a in architectures if metric_by_architecture[a]]
    values = [metric_by_architecture[a] for a in labels]

    if not values:
        raise RuntimeError(f"No valid values available for plot {output_name}")

    plt.figure(figsize=(14, 8))
    parts = plt.violinplot(values, showmeans=False, showmedians=True, showextrema=True)

    for i, body in enumerate(parts['bodies']):
        body.set_facecolor(palette[i % len(palette)])
        body.set_alpha(0.55)
        body.set_edgecolor('black')
        body.set_linewidth(1.2)

    if 'cmedians' in parts:
        parts['cmedians'].set_color('black')
        parts['cmedians'].set_linewidth(2.0)

    rng = np.random.default_rng(42)
    for i, arch_values in enumerate(values, start=1):
        jitter = rng.normal(0, 0.05, size=len(arch_values))
        plt.scatter(
            np.full(len(arch_values), i) + jitter,
            arch_values,
            s=22,
            alpha=0.45,
            c='black'
        )

    plt.xticks(
        np.arange(1, len(labels) + 1),
        [label.replace("_", "\n") for label in labels],
        fontsize=14
    )
    plt.yticks(fontsize=12)
    plt.xlabel("Architecture", fontsize=16)
    plt.ylabel(y_label, fontsize=16)
    plt.title(title, fontsize=18)
    plt.grid(axis='y', alpha=0.25)
    plt.tight_layout()
    output_file = os.path.join(str(PLOTS_DIR), output_name)
    plt.savefig(output_file, dpi=200)
    plt.close()
    print(f"Saved violin plot to: {output_file}")

for bool_model in bool_models:
    for architecture in architectures:
        smape_file = os.path.join(folder, bool_model, architecture, 'ncells_trend', 'ncells_rel_trend_epoch3000.npy')
        if not os.path.isfile(smape_file):
            missing_files[architecture] += 1
            continue

        smape_trend = np.load(smape_file)
        if np.isnan(smape_trend).any():
            nan_models.append((bool_model, architecture))
            continue

        if smape_trend.size == 0:
            continue

        architecture_final_smape[architecture].append(float(smape_trend[-1]))
        architecture_sum_smape[architecture].append(float(np.sum(smape_trend)))
        architecture_mean_smape[architecture].append(float(np.mean(smape_trend)))

if nan_models:
    print("Found NaNs in the following models:")
    for bool_model, architecture in nan_models:
        print(f"{bool_model} - {architecture}")
else:
    print("No NaNs found in ncells_rel_trend_epoch3000.npy files.")

make_violin_plot(
    architecture_final_smape,
    "violin_final_smape_by_architecture.png",
    "Final sMAPE (last step)",
    "Distribution of Final sMAPE by Architecture"
)
make_violin_plot(
    architecture_sum_smape,
    "violin_sum_smape_by_architecture.png",
    "Cumulative sMAPE over time",
    "Distribution of Cumulative sMAPE by Architecture"
)
make_violin_plot(
    architecture_mean_smape,
    "violin_mean_smape_by_architecture.png",
    "Mean sMAPE over time",
    "Distribution of Mean sMAPE by Architecture"
)

for label in architectures:
    arr = np.array(architecture_final_smape[label], dtype=float)
    if arr.size == 0:
        print(f"{label}: n=0, missing={missing_files[label]}")
        continue
    print(
        f"{label}: n={len(arr)}, final_median={np.median(arr):.6f}, final_mean={np.mean(arr):.6f}, "
        f"sum_mean={np.mean(architecture_sum_smape[label]):.6f}, mean_mean={np.mean(architecture_mean_smape[label]):.6f}, "
        f"missing={missing_files[label]}"
    )
