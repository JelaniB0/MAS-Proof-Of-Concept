"""Collect report figures and render predictor plots from saved study evidence."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
VISUALS = ROOT / "results/visuals"
OUT = VISUALS / "presentation_report_selection"
STUDY = VISUALS / "sources/difficulty_predictor"
OUT.mkdir(exist_ok=True)
SOURCES = set()
RECORDS = []
BLUE, PURPLE, TEAL, GRAY = "#2563eb", "#7c3aed", "#0f766e", "#94a3b8"


def read(path):
    SOURCES.add(path)
    return json.loads(path.read_text(encoding="utf-8"))


plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12,
    "text.color": "#0f172a", "axes.labelcolor": "#334155",
    "axes.edgecolor": "#cbd5e1", "xtick.color": "#475569", "ytick.color": "#475569",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e2e8f0", "grid.alpha": .8,
    "legend.frameon": False, "lines.linewidth": 2.3,
    "figure.facecolor": "white", "axes.facecolor": "white",
})


def chart(title, subtitle, left=.12):
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    fig.subplots_adjust(left=left, right=.95, top=.78, bottom=.23)
    fig.text(.055, .925, title, fontsize=23, weight="bold", va="top")
    fig.text(.055, .855, subtitle, fontsize=12.5, color="#64748b", va="top")
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, filename, caption, priority):
    fig.text(.055, .105, caption, fontsize=10.5, color="#64748b", va="top", linespacing=1.5)
    fig.savefig(OUT / filename, dpi=250, facecolor="white")
    plt.close(fig)
    RECORDS.append({"file": filename, "caption": caption, "recommended_use": priority,
                    "method": "Rendered from recorded metrics; no retraining or invented training losses."})


histories = [read(STUDY / f"candidates/task_model_sqrt_mse/seed_{seed}/training.json")
             for seed in (42, 43, 44)]
comparison = read(STUDY / "comparison.json")
validation = read(STUDY / "validation_results.json")
test = comparison["test"]

fig, ax = chart("Difficulty predictor: training convergence",
                "Selected per-model head configuration | frozen MPNet encoder | three independent seeds")
for history, color in zip(histories, (BLUE, PURPLE, TEAL)):
    points = history["history"]
    epochs = [p["epoch"] for p in points]
    values = [p["validation_dataset_macro_mse"] for p in points]
    best = history["best_epoch"]
    best_value = next(p["validation_dataset_macro_mse"] for p in points if p["epoch"] == best)
    ax.plot(epochs, values, color=color, label=f"Seed {history['seed']} (best epoch {best})")
    ax.scatter(best, best_value, s=100, marker="*", color=color, edgecolor="white", zorder=4)
ax.set(xlabel="Training epoch", ylabel="Validation family macro MSE (lower is better)", xlim=(1, 56))
ax.legend(loc="upper right")
save(fig, "01_difficulty_training_convergence.png",
     "Stars mark restored best checkpoints; early stopping uses patience 12. Each line is a single head.\n"
     "The three selected heads are averaged at inference. Recorded histories contain validation error, not training loss.",
     "Main presentation: explains learning and checkpoint selection.")

fig, ax = chart("Difficulty predictor: validation model selection",
                "Three-seed ensembles | 5,406 validation questions | configuration selected before test inference")
labels = ["Direct pool head\nNatural sampling", "Direct pool head\nBalanced sampling", "Per-model head\nBalanced sampling"]
values = [item["ensemble_validation"]["dataset_macro_mse"] for item in validation]
bars = ax.bar(range(3), values, width=.55, color=[GRAY, GRAY, BLUE])
ax.set_xticks(range(3), labels)
ax.set(ylabel="Validation family macro MSE (lower is better)", ylim=(0, .105))
ax.grid(axis="x", visible=False)
for i, (bar, value) in enumerate(zip(bars, values)):
    ax.text(bar.get_x()+bar.get_width()/2, value+.002, f"{value:.6f}" + ("\nSelected" if i == 2 else ""),
            ha="center", va="bottom", weight="bold" if i == 2 else "normal", color=BLUE if i == 2 else "#334155")
save(fig, "02_difficulty_validation_selection.png",
     "Each benchmark family receives equal weight during configuration selection. Balanced sampling uses inverse square-root\n"
     "training-family size. The small validation difference is a selection result, not a claim of statistical significance.",
     "Report methods: explains why the final configuration was selected.")

keys = ["global_mean", "dataset_mean", "selected_frozen_ensemble"]
values = [test[k]["prediction"]["macro_mse"] for k in keys]
reduction = 100 * (1 - values[2]/values[1])
fig, ax = chart("Difficulty predictor: held-out prediction error",
                f"5,381 test questions | {reduction:.1f}% lower pooled MSE than the training-family-mean baseline")
bars = ax.bar(range(3), values, width=.55, color=["#cbd5e1", GRAY, BLUE])
ax.set_xticks(range(3), ["Global-mean\nbaseline", "Family-mean\nbaseline", "Selected neural\nensemble"])
ax.set(ylabel="Pooled MSE (lower is better)", ylim=(0, .135))
ax.grid(axis="x", visible=False)
for bar, value in zip(bars, values):
    ax.text(bar.get_x()+bar.get_width()/2, value+.002, f"{value:.6f}", ha="center", weight="bold")
paired = comparison["paired_comparisons"]["dataset_mean"]
save(fig, "03_difficulty_held_out_error.png",
     f"Pooled MSE averages observed errors equally across the three historical model pools. Family-mean uses training outcomes.\n"
     f"Paired MSE reduction: {paired['mean_mse_reduction']:.5f}; 95% bootstrap interval [{paired['ci95'][0]:.5f}, {paired['ci95'][1]:.5f}]. Exploratory historical test split.",
     "Main presentation: strongest concise predictor result.")

families = ["grade-school-math", "mbpp", "mmlu", "arc-challenge", "hellaswag", "winogrande", "mtbench", "additional-evals"]
names = ["GSM8K", "MBPP", "MMLU", "ARC-Challenge", "HellaSwag", "Winogrande", "MT-Bench", "Additional evals"]
baseline = [test["dataset_mean"]["prediction"]["by_dataset"][f]["macro_mse"] for f in families]
selected = [test["selected_frozen_ensemble"]["prediction"]["by_dataset"][f]["macro_mse"] for f in families]
fig, ax = chart("Difficulty predictor: error across task families",
                "All eight reporting groups | selected ensemble improves six of eight point estimates", left=.19)
y = np.arange(len(names))
for row, a, b in zip(y, baseline, selected):
    ax.plot([a, b], [row, row], color="#cbd5e1", linewidth=4, zorder=1)
ax.scatter(baseline, y, color=GRAY, s=85, label="Family-mean baseline", zorder=2)
ax.scatter(selected, y, color=BLUE, s=85, label="Selected ensemble", zorder=3)
ax.set_yticks(y, names)
ax.invert_yaxis()
ax.set(xlabel="Family pooled MSE (lower is better)", xlim=(.025, .18))
ax.legend(loc="upper right", fontsize=10.5)
ax.grid(axis="y", visible=False)
save(fig, "04_difficulty_error_by_family.png",
     "ARC-Challenge and Winogrande have higher error than the family-mean baseline. MT-Bench contains only nine test questions.\n"
     "Scores estimate historical pool quality deficits; they are not calibrated failure probabilities for current answering models.",
     "Report results: shows variation and the two regressions transparently.")

gallery = read(VISUALS / "manifest.json")
selections = [
    ("comparisons/07_cost_accuracy", "05_linucb_cost_vs_accuracy.png", "Main presentation: compares both routers with all fixed baselines."),
    ("comparisons/01_accuracy_cumulative", "06_linucb_accuracy_over_questions.png", "Main presentation: shows online cumulative accuracy."),
    ("comparisons/05_reward_cumulative", "07_linucb_reward_over_questions.png", "Main presentation: shows the cost-aware learning objective."),
    ("linucb_warm_start/01_routing_selection_share", "08_linucb_warm_start_routing.png", "Main presentation: shows which models the warm-start router learns to call."),
    ("linucb_earlier/01_routing_selection_share", "09_linucb_earlier_routing.png", "Report comparison: contrasts earlier routing with warm-start routing."),
    ("linucb_warm_start/07_average_difficulty_by_called_model_post_warm_start", "10_linucb_difficulty_vs_called_model.png", "Main presentation: connects predicted difficulty with adaptive model choice."),
    ("linucb_warm_start/05_ucb_scores", "11_linucb_ucb_score_evolution.png", "Report methods: illustrates LinUCB decision scores during adaptation."),
    ("comparisons/10_linucb_cost_savings", "12_linucb_cost_savings.png", "Report results: compares cost savings against each fixed model."),
]
for source_name, filename, purpose in selections:
    source = VISUALS / (source_name + ".png")
    SOURCES.add(source)
    shutil.copy2(source, OUT / filename)
    folder, name = source_name.split("/")
    details = next(f for f in gallery["figures"] if f["folder"] == folder and f["name"] == name)
    RECORDS.append({"file": filename, "caption": details["caption"], "recommended_use": purpose,
                    "source": source.relative_to(ROOT).as_posix(), "method": "Copied existing figure without alteration."})

live_selections = (
    ("all_policies_matched/cumulative_accuracy", "accuracy.png"),
    ("all_policies_matched/cumulative_reward", "reward.png"),
    ("all_policies_matched/cumulative_cost", "tracked_cost.png"),
    ("all_policies_matched/cumulative_response_time", "answering_time.png"),
    ("figures/adaptive_model_share", "adaptive_model_share.png"),
    ("figures/reward_gap", "llm_reward_gap.png"),
)
live_reports = (
    ("live_ablation_3warm", "routing_3warm", live_selections, "Live routing with 3 warm-up questions."),
    ("live_ablation", "routing_30warm", live_selections, "Live routing with 30 warm-up questions."),
    ("live_warm_start_comparison", "routing_warmup_comparison",
     tuple((f"figures/{name}", f"{name}.png") for name in (
         "accuracy", "reward", "tracked_cost", "answering_time", "accuracy_by_policy_and_order",
         "all_policy_cost_accuracy", "cumulative_reward_gap_3warm", "cumulative_reward_gap_30warm",
     )) + tuple((f"model_selection/{mode}_{warm}warm", f"model_share_{mode}_{warm}warm.png")
                for mode in ("original", "llm", "none") for warm in (3, 30)),
     "Live comparison of 3 and 30 warm-up questions."),
)
current_reports = []
for directory, destination, selected, purpose in live_reports:
    source_manifest = VISUALS / directory / "manifest.json"
    if not source_manifest.is_file():
        continue
    live_manifest = read(source_manifest)
    if live_manifest["matched_orders"] != list(range(1, 6)):
        continue
    current_reports.append(destination)
    SOURCES.add(source_manifest)
    (OUT / destination).mkdir(parents=True, exist_ok=True)
    for source_name, filename in selected:
        folder, name = source_name.split("/")
        details = next(f for f in live_manifest["figures"] if f["folder"] == folder and f["name"] == name)
        source = VISUALS / directory / (source_name + ".png")
        target = OUT / destination / filename
        SOURCES.add(source)
        shutil.copy2(source, target)
        RECORDS.append({"file": target.relative_to(OUT).as_posix(), "caption": details["caption"],
                        "recommended_use": purpose, "source": source.relative_to(ROOT).as_posix(),
                        "method": "Copied from the matched live evaluation."})

for record in RECORDS:
    path = OUT / record["file"]
    with Image.open(path) as im:
        im.verify()
    with Image.open(path) as im:
        record["pixels"] = list(im.size)
    record["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()

manifest = {
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "figures": RECORDS,
    "sources": [{"path": path.relative_to(ROOT).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                for path in sorted(SOURCES)],
    "scope": "Current live routing, earlier routing pilot, and saved predictor training/evaluation metrics.",
}
(OUT / "source_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
lines = [
    "PRESENTATION / REPORT FIGURE SELECTION", "",
    "Difficulty predictor: numbered figures 01-04. Earlier routing pilot: numbered figures 05-12.",
    *(["Current live routing: " + ", ".join(current_reports) + ".",
       "The live routing folders use the revised reward and matched question orders 1-5."] if current_reports else []), "",
    "SCOPE AND INTERPRETATION",
    "Predictor: frozen MPNet + three MLP heads, main all-RouterBench checkpoint; separate RAG model omitted.",
    "Training curves show recorded validation error during training, since training loss was not saved.",
    "Earlier routing pilot: two blended runs with cost weight 0.2.",
    "The LinUCB pool excludes predictor fitting but includes predictor validation questions; it is not the official GSM8K test set.",
    "These are exploratory results. Reward = correctness - cost_weight * cost / budget.",
    "The pilot tracks answering costs. Live captions state when the LLM scoring cost is included.",
    "Historical predictor pools differ from the three current Azure answering models.",
    "Routing and reward curves are descriptive online results; they do not establish causality or regret bounds.", "",
    "FIGURES", "",
]
for record in RECORDS:
    lines.extend([record["file"], record["recommended_use"], record["caption"], ""])
lines.extend(["REPRODUCE", "See ../README.md for environment setup and input descriptions.",
              "From the repository root, with the plotting environment activated:",
              "python -m BAMAS.research.plot_results --live-ablation --warm-start both",
              "python -m BAMAS.research.plot_results",
              "python results/visuals/build_presentation_collection.py", "",
              "Source paths, hashes and image dimensions are recorded in source_manifest.json."])
(OUT / "README.txt").write_text("\n".join(lines), encoding="utf-8")
print(f"Created and verified {len(RECORDS)} PNG figures in {OUT}")
for record in RECORDS:
    print(record["file"], record["pixels"])
