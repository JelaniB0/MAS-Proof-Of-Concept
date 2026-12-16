
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "updated_reward_results" / "randomized_runs"
OUTPUT = ROOT / "results" / "updated_reward_results" / "randomized_graphs"
OUTPUT.mkdir(parents=True, exist_ok=True)

runs = [1, 2, 3, 4]

policies = {
    "Weak baseline": ("baseline_weak", "#4C78A8"),
    "Intermediate baseline": ("baseline_intermediate", "#F2A541"),
    "Strong baseline": ("baseline_strong", "#E45756"),
    "LinUCB (3 warm)": ("linucb_3warm", "#54A24B"),
    "LinUCB (30 warm)": ("linucb_30warm", "#B279A2"),
}

results = {name: {"accuracy": [], "cost": []} for name in policies}
selections = {"LinUCB (3 warm)": [], "LinUCB (30 warm)": []}

for run in runs:
    if run == 1:
        folder = RESULTS / "run1_original_order"
    else:
        folder = RESULTS / f"run{run}_random_order_{run}"

    for name, (suffix, color) in policies.items():
        files = list(folder.glob(f"*{suffix}.csv"))

        if not files:
            continue

        df = pd.read_csv(files[0])

        results[name]["accuracy"].append(
            df["correctness"].astype(float).expanding().mean().values
        )

        results[name]["cost"].append(
            df["cost"].astype(float).cumsum().values
        )

        if name in selections:
            selections[name].extend(
                df["model_name"].dropna().astype(str).tolist()
            )

for metric, ylabel, title, filename in [
    ("accuracy", "Cumulative Accuracy",
     "Cumulative Accuracy Across Randomized Runs",
     "randomized_cumulative_accuracy.png"),
    ("cost", "Cumulative Cost ($)",
     "Cumulative Cost Across Randomized Runs",
     "randomized_cumulative_cost.png"),
]:

    plt.figure(figsize=(12, 7))

    for name, (_, color) in policies.items():
        curves = results[name][metric]

        if not curves:
            continue

        min_length = min(len(curve) for curve in curves)
        average = np.mean(
            [curve[:min_length] for curve in curves],
            axis=0
        )

        plt.plot(
            range(1, min_length + 1),
            average,
            label=f"{name} (n={len(curves)})",
            color=color,
            linewidth=2
        )

    plt.xlabel("Question Number")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT / filename, dpi=300)
    plt.close()

models = sorted(set(
    model
    for values in selections.values()
    for model in values
))

if models:
    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, (name, color) in enumerate([
        ("LinUCB (3 warm)", "#54A24B"),
        ("LinUCB (30 warm)", "#B279A2")
    ]):
        counts = [
            selections[name].count(model)
            for model in models
        ]

        ax.bar(
            x + (i - 0.5) * width,
            counts,
            width,
            label=name,
            color=color
        )

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15)
    ax.set_xlabel("Selected Model")
    ax.set_ylabel("Number of Selections")
    ax.set_title("LinUCB Model Selection Across Randomized Runs")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(
        OUTPUT / "randomized_model_selection.png",
        dpi=300
    )
    plt.close()

print(f"Graphs saved to {OUTPUT}")
