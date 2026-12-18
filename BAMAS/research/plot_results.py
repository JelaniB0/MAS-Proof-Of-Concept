"""Export reproducible GSM8K comparisons and LinUCB diagnostics as PNG/SVG figures."""

import argparse
from datetime import datetime, timezone
import hashlib
import html
from io import BytesIO
import json
from pathlib import Path
import textwrap
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from .evaluate_baselines import MODELS, replace_file, save_json


ROOT = Path(__file__).resolve().parents[2]
RUNS = {
    "weak": (f"All weak ({MODELS['weak']['deployment']})", "gsm8k_baseline_all_weak.csv", "#0f766e"),
    "intermediate": (f"All intermediate ({MODELS['intermediate']['deployment']})", "gsm8k_baseline_all_intermediate.csv", "#2563eb"),
    "strong": (f"All strong ({MODELS['strong']['deployment']})", "gsm8k_baseline_all_strong.csv", "#d97706"),
    "linucb_earlier": ("LinUCB: earlier run", "gsm8k_conditionB_full.csv", "#7c3aed"),
    "linucb_warm_start": ("LinUCB: 30 warm-start questions", "gsm8k_conditionB_finalres.csv", "#db2777"),
}
POOL_NAMES = ["Weak", "Intermediate", "Strong"]
MODEL_LABELS = [f"{tier.capitalize()} ({MODELS[tier]['deployment']})"
                for tier in ("weak", "intermediate", "strong")]
MODEL_TICKS = [label.replace(" (", "\n(", 1) for label in MODEL_LABELS]
POOL_COLORS = [RUNS[m][2] for m in ("weak", "intermediate", "strong")]
DIFFICULTY = ["difficulty_weak", "difficulty_intermediate", "difficulty_strong"]
PRICES = np.array([[.05, .40], [.40, 1.60], [1.375, 11.]])
REQUIRED = ["question_id", "selected_arm", *DIFFICULTY, "input_tokens", "output_tokens",
            "correctness", "cost", "latency", "reward", "budget", "cost_weight"]


def configure_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 14,
        "axes.titleweight": "bold", "axes.labelcolor": "#334155",
        "text.color": "#0f172a", "xtick.color": "#475569", "ytick.color": "#475569",
        "axes.edgecolor": "#cbd5e1", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": .3, "grid.color": "#cbd5e1",
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "legend.frameon": False, "lines.linewidth": 2,
        "svg.fonttype": "none",
    })


def validate_frame(frame, name):
    missing = set(REQUIRED) - set(frame.columns)
    if missing:
        raise ValueError(f"{name}: missing columns {sorted(missing)}")
    if frame.empty or frame.question_id.duplicated().any():
        raise ValueError(f"{name}: empty file or duplicate question IDs")
    if not np.isfinite(frame[REQUIRED].to_numpy(dtype=float)).all():
        raise ValueError(f"{name}: nonfinite metric")
    if not frame.question_id.isin(range(1, 2217)).all():
        raise ValueError(f"{name}: invalid question ID")
    if not frame.correctness.isin([0, 1]).all() or not frame.selected_arm.isin([0, 1, 2]).all():
        raise ValueError(f"{name}: invalid correctness or model arm")
    if (frame[["input_tokens", "output_tokens", "cost", "latency"]] < 0).any().any():
        raise ValueError(f"{name}: negative usage, cost or latency")
    rates = PRICES[frame.selected_arm.to_numpy(dtype=int)]
    expected = (frame.input_tokens.to_numpy() * rates[:, 0]
                + frame.output_tokens.to_numpy() * rates[:, 1]) / 1e6
    if not np.allclose(frame.cost, expected, atol=1e-12, rtol=1e-8):
        raise ValueError(f"{name}: recorded costs differ from the experiment prices")
    reward = frame.correctness - frame.cost_weight * frame.cost / frame.budget
    if not np.allclose(frame.reward, reward, atol=1e-10):
        raise ValueError(f"{name}: recorded reward is inconsistent")
    frame = frame.sort_values("question_id").set_index("question_id", drop=False)
    frame["total_tokens"] = frame.input_tokens + frame.output_tokens
    return frame


def common_frames(frames):
    ids = sorted(set.intersection(*(set(frame.index) for frame in frames.values())))
    if not ids:
        raise ValueError("The runs have no common question IDs yet")
    return {name: frame.loc[ids].copy() for name, frame in frames.items()}, ids


def metrics(frame):
    return {
        "questions": len(frame), "correct": int(frame.correctness.sum()),
        "accuracy": float(frame.correctness.mean()),
        "mean_latency_seconds": float(frame.latency.mean()),
        "median_latency_seconds": float(frame.latency.median()),
        "p95_latency_seconds": float(frame.latency.quantile(.95)),
        "total_cost_usd": float(frame.cost.sum()),
        "mean_cost_usd": float(frame.cost.mean()),
        "mean_input_tokens": float(frame.input_tokens.mean()),
        "mean_output_tokens": float(frame.output_tokens.mean()),
        "mean_total_tokens": float(frame.total_tokens.mean()),
        "mean_reward": float(frame.reward.mean()),
        "cost_per_correct_usd": float(frame.cost.sum() / frame.correctness.sum()) if frame.correctness.sum() else None,
    }


class Gallery:
    def __init__(self, output, common_n, window, figure_tag=None):
        self.output, self.common_n, self.window = output, common_n, window
        self.figure_tag = figure_tag
        self.figures = []

    def save(self, fig, folder, name, title, caption, layout=None):
        destination = self.output / folder
        destination.mkdir(parents=True, exist_ok=True)
        plot_axes = [ax for ax in fig.axes if ax.get_label() != "<colorbar>"]
        if len(plot_axes) != 1:
            raise ValueError("Each exported figure must contain exactly one graph")
        for ax in plot_axes:
            ax.set_title(textwrap.fill(ax.get_title(), 56), pad=18)
        wrapped = "\n".join(textwrap.fill(part, 110, break_long_words=False)
                            for part in caption.splitlines())
        footer_height = (.32 + .16 * len(wrapped.splitlines())) / fig.get_figheight()
        if self.figure_tag:
            fig.text(.04, .975, self.figure_tag, fontsize=10, weight="bold", color="#334155", va="top")
        fig.tight_layout(rect=(0, footer_height, 1, .94 if self.figure_tag else .99), pad=1.8)
        fig.text(.04, .025, wrapped, fontsize=8.5, color="#64748b", va="bottom")
        for extension in ("png", "svg"):
            target = destination / f"{name}.{extension}"
            temporary = target.with_suffix(".tmp." + extension)
            fig.savefig(temporary, dpi=180, format=extension, bbox_inches="tight")
            replace_file(temporary, target)
        plt.close(fig)
        self.figures.append({"folder": folder, "name": name, "title": title,
                             "caption": caption, "plot_panels": 1})

    def note(self):
        return (f"Matched question IDs across all five runs: n={self.common_n:,} / 2,216. "
                f"Rolling window: {self.window} questions. Partial baseline snapshot." if self.common_n < 2216 else
                f"All five runs: the same 2,216 question IDs. Rolling window: {self.window} questions.")


def rolling(series, window):
    return series.rolling(window, min_periods=min(20, window, len(series))).mean()


def correlation(first, second):
    # A model never selected after warm start has a constant selection indicator.
    # Its correlation is undefined, rather than zero.
    if first.nunique() < 2 or second.nunique() < 2:
        return np.nan
    return first.corr(second)


def line(ax, frame, series, name):
    label, _, color = RUNS[name]
    ax.plot(frame.question_id, series, color=color, label=label,
            linestyle="--" if name == "linucb_warm_start" else "-")


def finish_axis(ax, ylabel, percentage=False):
    ax.set_xlabel("Dataset question ID")
    ax.set_ylabel(ylabel)
    if percentage:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylim(0, 1.02)


def chart():
    return plt.subplots(figsize=(11, 7.2))


def outside_legend(ax):
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0, fontsize=9)


def baseline_tick(name):
    return RUNS[name][0].replace(" (", "\n(", 1)


def pareto_frontier(points):
    """Return runs not dominated by a run with lower cost and higher accuracy."""
    frontier = []
    for name, point in points.items():
        dominated = any(
            other["mean_cost_usd"] <= point["mean_cost_usd"]
            and other["accuracy"] >= point["accuracy"]
            and (other["mean_cost_usd"] < point["mean_cost_usd"] or other["accuracy"] > point["accuracy"])
            for other_name, other in points.items() if other_name != name)
        if not dominated:
            frontier.append(name)
    return sorted(frontier, key=lambda name: points[name]["mean_cost_usd"])


def cost_accuracy_tradeoffs(frames):
    rows = []
    for router in ("linucb_earlier", "linucb_warm_start"):
        a = metrics(frames[router])
        for baseline in ("weak", "intermediate", "strong"):
            b = metrics(frames[baseline])
            rows.append({"router": router, "baseline": baseline, "questions": len(frames[router]),
                         "router_accuracy": a["accuracy"], "baseline_accuracy": b["accuracy"],
                         "accuracy_change_pp": (a["accuracy"] - b["accuracy"]) * 100,
                         "router_total_cost_usd": a["total_cost_usd"],
                         "baseline_total_cost_usd": b["total_cost_usd"],
                         "cost_savings_usd": b["total_cost_usd"] - a["total_cost_usd"],
                         "cost_savings_percent": (1 - a["mean_cost_usd"] / b["mean_cost_usd"]) * 100,
                         "router_cost_per_correct_usd": a["cost_per_correct_usd"],
                         "baseline_cost_per_correct_usd": b["cost_per_correct_usd"]})
    return pd.DataFrame(rows)


def comparison_plots(gallery, frames):
    window = gallery.window
    for mode in ("cumulative", "rolling"):
        fig, ax = chart()
        for name, frame in frames.items():
            values = frame.correctness.expanding().mean() if mode == "cumulative" else rolling(frame.correctness, window)
            line(ax, frame, values, name)
        title = f"{mode.capitalize()} accuracy"
        ax.set_title(title); finish_axis(ax, "Accuracy", True); outside_legend(ax)
        gallery.save(fig, "comparisons", f"01_accuracy_{mode}", title, gallery.note())

    for number, column, title, ylabel, scale in (
        (2, "latency", "Recorded answering response time", "Mean latency (seconds)", 1),
        (3, "cost", "Answering cost per question", "Mean cost (USD cents)", 100),
        (5, "reward", "Observed correctness-cost reward", "Mean reward", 1),
    ):
        for mode in ("cumulative", "rolling"):
            fig, ax = chart()
            for name, frame in frames.items():
                values = frame[column].expanding().mean() if mode == "cumulative" else rolling(frame[column], window)
                line(ax, frame, values * scale, name)
            subtitle = f"{title}: {mode} mean"
            ax.set_title(subtitle); finish_axis(ax, ylabel); outside_legend(ax)
            extra = ("Latency excludes routing; provider timestamps with wall-time fallback."
                     if column == "latency" else "Reward = correctness - 0.2 * cost / $0.001."
                     if column == "reward" else "Fixed experiment prices; answering tokens only.")
            gallery.save(fig, "comparisons", f"{number:02d}_{column}_{mode}", subtitle, gallery.note() + "\n" + extra)

    for column, title in zip(("input_tokens", "output_tokens", "total_tokens"),
                             ("Input tokens", "Output tokens", "Total tokens")):
        fig, ax = chart()
        for name, frame in frames.items():
            line(ax, frame, rolling(frame[column], window), name)
        ax.set_title(title + " per question"); finish_axis(ax, f"Mean tokens ({window}-question window)"); outside_legend(ax)
        gallery.save(fig, "comparisons", "04_" + column, title + " per question", gallery.note())

    for column, title, ylabel in zip(("cost", "total_tokens", "correctness"),
                                    ("Cumulative answering cost", "Cumulative token usage", "Cumulative correct answers"),
                                    ("USD", "Input + output tokens", "Number of correct answers")):
        fig, ax = chart()
        for name, frame in frames.items():
            line(ax, frame, frame[column].cumsum(), name)
        ax.set_title(title); finish_axis(ax, ylabel); outside_legend(ax)
        gallery.save(fig, "comparisons", "06_cumulative_" + column, title, gallery.note())

    points = {name: metrics(frame) for name, frame in frames.items()}
    frontier = pareto_frontier(points)
    fig, ax = chart()
    for name, point in points.items():
        label, _, color = RUNS[name]
        ax.scatter(point["mean_cost_usd"] * 1000, point["accuracy"], s=150,
                   color=color, label=label, zorder=3, edgecolors="white", linewidths=1.2)
    ax.plot([points[name]["mean_cost_usd"] * 1000 for name in frontier],
            [points[name]["accuracy"] for name in frontier], color="#64748b", linestyle="--",
            linewidth=1.5, label="Observed Pareto frontier", zorder=1)
    ax.set(xlabel="Estimated answering cost per 1,000 questions (USD)", ylabel="Accuracy",
           title="Cost vs accuracy: lower cost and higher accuracy are better")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    accuracies = [p["accuracy"] for p in points.values()]
    ax.set_ylim(max(0, min(accuracies) - .04), min(1, max(accuracies) + .06))
    outside_legend(ax)
    gallery.save(fig, "comparisons", "07_cost_accuracy", "Cost vs accuracy and the Pareto frontier",
                 gallery.note() + "\nThe frontier contains runs not beaten on both cost and accuracy by another run in this snapshot. "
                 "Its connecting line is a guide, not an interpolated routing policy.")
    pd.DataFrame([{"run": name, **point, "pareto_efficient": name in frontier}
                  for name, point in points.items()]).to_csv(gallery.output / "data/cost_accuracy_frontier.csv", index=False)

    fig, ax = chart()
    for name, frame in frames.items():
        values = np.sort(frame.latency.to_numpy())
        ax.plot(values, np.arange(1, len(values) + 1) / len(values), label=RUNS[name][0], color=RUNS[name][2])
    ax.set(xlabel="Recorded answering latency (seconds)", ylabel="Fraction of responses", title="Answering latency distribution (ECDF)")
    ax.yaxis.set_major_formatter(PercentFormatter(1)); outside_legend(ax)
    gallery.save(fig, "comparisons", "07_latency_distribution", "Answering latency distribution", gallery.note())

    keys = list(frames)
    difference = np.array([[(frames[a].correctness - frames[b].correctness).mean() * 100
                            for b in keys] for a in keys])
    fig, ax = chart()
    limit = max(1, abs(difference).max())
    im = ax.imshow(difference, cmap="RdBu", vmin=-limit, vmax=limit)
    labels = [baseline_tick(name) for name in ("weak", "intermediate", "strong")] + ["LinUCB earlier", "LinUCB warm-start"]
    ax.set_xticks(range(5), labels, rotation=25, ha="right"); ax.set_yticks(range(5), labels)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{difference[i,j]:+.1f} pp", ha="center", va="center",
                    color="white" if abs(difference[i,j]) > limit * .6 else "#0f172a")
    ax.set_title("Paired accuracy difference: row minus column"); ax.grid(False)
    fig.colorbar(im, ax=ax, label="Percentage points")
    gallery.save(fig, "comparisons", "08_paired_accuracy", "Paired accuracy differences",
                 gallery.note() + "\nDescriptive paired differences, not independent trials or significance tests.")

    tradeoffs = cost_accuracy_tradeoffs(frames)
    tradeoffs.to_csv(gallery.output / "data/cost_accuracy_tradeoffs.csv", index=False)
    for column, title, ylabel, filename in (
        ("cost_savings_percent", "LinUCB cost savings against each baseline", "Cost savings (%)", "10_linucb_cost_savings"),
        ("accuracy_change_pp", "LinUCB accuracy change against each baseline", "Accuracy change (percentage points)", "11_linucb_accuracy_change"),
    ):
        fig, ax = chart()
        x = np.arange(3)
        for offset, name, short in ((-.18, "linucb_earlier", "Earlier LinUCB"), (.18, "linucb_warm_start", "Warm-start LinUCB")):
            subset = tradeoffs.loc[tradeoffs.router == name]
            bars = ax.bar(x + offset, subset[column], .34, color=RUNS[name][2], label=short)
            for bar, value in zip(bars, subset[column]):
                ax.annotate(f"{value:+.1f}", (bar.get_x() + bar.get_width()/2, value), ha="center",
                            va="bottom" if value >= 0 else "top", xytext=(0, 5 if value >= 0 else -5), textcoords="offset points", fontsize=9)
        ax.axhline(0, color="#64748b", linewidth=1)
        ax.set_xticks(x, [baseline_tick(name) for name in ("weak", "intermediate", "strong")])
        ax.set(title=title, xlabel="Reference baseline", ylabel=ylabel)
        ax.margins(y=.2); outside_legend(ax)
        gallery.save(fig, "comparisons", filename, title,
                     gallery.note() + "\nPositive values favor LinUCB. Cost savings = (1 - router cost / baseline cost) * 100; "
                     "accuracy changes are percentage points. Read both charts together.")


def completeness_plot(gallery, input_dir, ids):
    rows = []
    for name in ("weak", "intermediate", "strong"):
        path = input_dir / f"gsm8k_baseline_all_{name}.responses.jsonl"
        if not path.exists():
            continue
        records = {}
        with path.open(encoding="utf-8") as stream:
            for text in stream:
                if text.endswith("\n"):
                    result = json.loads(text)["result"]
                    if result["question_id"] in ids:
                        records[result["question_id"]] = result
        if len(records) != len(ids):
            continue
        data = list(records.values())
        rows.append({"baseline": name, "questions": len(data),
                     "incomplete_fraction": np.mean([r["response_status"] == "incomplete" for r in data]),
                     "empty_fraction": np.mean([not r["model_answer"].strip() for r in data]),
                     "mean_reasoning_tokens": np.mean([r["reasoning_tokens"] or 0 for r in data])})
    if not rows:
        return
    table = pd.DataFrame(rows)
    table.to_csv(gallery.output / "data/answer_completeness.csv", index=False)
    x = np.arange(len(table))
    fig, ax = chart()
    for delta, column, label, color in ((-.18, "incomplete_fraction", "Incomplete response", "#d97706"),
                                      (.18, "empty_fraction", "Empty answer text", "#dc2626")):
        ax.bar(x + delta, table[column], .34, label=label, color=color)
    ax.yaxis.set_major_formatter(PercentFormatter(1)); outside_legend(ax)
    ax.set(title="Answer completeness under the 500-token cap", ylabel="Fraction of matched responses")
    ax.set_xticks(x, [baseline_tick(n) for n in table.baseline])
    gallery.save(fig, "comparisons", "09_answer_completeness", "Truncated and empty answers",
                 gallery.note() + "\nIncomplete and empty may overlap. Router response statuses were not logged; no router values are inferred.")
    fig, ax = chart()
    ax.bar(x, table.mean_reasoning_tokens, color=[RUNS[n][2] for n in table.baseline])
    ax.set(title="Reasoning tokens within reported output usage", ylabel="Mean reasoning tokens")
    ax.set_xticks(x, [baseline_tick(n) for n in table.baseline])
    gallery.save(fig, "comparisons", "09_reasoning_tokens", "Reasoning-token usage",
                 gallery.note() + "\nReasoning tokens are part of output-token usage, not an additional charge on top of it.")


def average_difficulty_by_called_model(frame):
    """Condition all three difficulty means on the answering model actually called."""
    rows = []
    for arm, model in enumerate(MODEL_LABELS):
        group = frame.loc[frame.selected_arm == arm]
        rows.append({"selected_arm": arm, "called_model": model, "calls": len(group),
                     **{"mean_" + column: group[column].mean() for column in DIFFICULTY}})
    return pd.DataFrame(rows)


def difficulty_means_plot(gallery, name, frame, post_warm_start=False):
    label = RUNS[name][0]
    suffix = "_post_warm_start" if post_warm_start else ""
    table = average_difficulty_by_called_model(frame)
    table.to_csv(gallery.output / "data" / f"{name}_average_difficulty_by_called_model{suffix}.csv", index=False)
    fig, ax = chart()
    x = np.arange(3)
    width = .24
    for offset, column, pool, color in zip((-width, 0, width), DIFFICULTY, POOL_NAMES, POOL_COLORS):
        means = table["mean_" + column]
        bars = ax.bar(x + offset, means, width, label=pool + "-pool difficulty", color=color)
        for bar, value in zip(bars, means):
            if pd.notna(value):
                ax.annotate(f"{value:.3f}", (bar.get_x() + bar.get_width() / 2, value),
                            ha="center", va="bottom", xytext=(0, 5), textcoords="offset points", fontsize=9)
    for arm, count in enumerate(table.calls):
        if count == 0:
            ax.text(arm, .035, "No calls", color="#64748b", ha="center", fontsize=10)
    ax.set_xticks(x, [f"{tick}\n(n={count:,})" for tick, count in zip(MODEL_TICKS, table.calls)])
    title = "Average pool difficulty by model called"
    if post_warm_start:
        title += ": after warm start"
    ax.set(title=title, xlabel="Answering model actually called", ylabel="Mean predicted pool difficulty",
           ylim=(0, 1), xlim=(-.6, 2.6))
    outside_legend(ax)
    scope = ("Excludes the 30 logged warm-start questions; remaining adaptive-selection calls only."
             if post_warm_start else "All recorded calls, including forced initialization where present.")
    caption = (f"{label}: {len(frame):,} questions. {scope}\n"
               "Each group averages all three pool estimates over the same questions assigned to that called model. "
               "Counts are shown; very small groups are descriptive only. Historical difficulty scores are not calibrated failure probabilities.")
    gallery.save(fig, name, "07_average_difficulty_by_called_model" + suffix, title, caption)


def linucb_plots(gallery, name, frame):
    label, _, color = RUNS[name]
    window = gallery.window
    counts = frame.selected_arm.value_counts().reindex(range(3), fill_value=0)
    note = f"{label}: all {len(frame):,} questions. " + "; ".join(f"{model}: n={counts[arm]:,}" for arm, model in enumerate(MODEL_LABELS)) + "."
    has_warm = "selection_phase" in frame and (frame.selection_phase == "warm_start").any()
    routing_note = note + (" Shaded region: 30 logged warm-start questions." if has_warm else " Initialization phase was not logged.")
    def shade(ax):
        if has_warm:
            ax.axvspan(.5, frame.loc[frame.selection_phase == "warm_start", "question_id"].max() + .5, color="#94a3b8", alpha=.18)
    for mode in ("difficulty", "called_model", "selection_share"):
        fig, ax = chart()
        if mode == "difficulty":
            for arm, pool in enumerate(POOL_NAMES):
                ax.plot(frame.question_id, rolling(frame[DIFFICULTY[arm]], window), label=pool + " pool", color=POOL_COLORS[arm])
            ax.set(title="Pool difficulty context over questions", ylabel=f"Mean difficulty ({window} questions)")
            outside_legend(ax)
        elif mode == "called_model":
            for arm, pool in enumerate(POOL_NAMES):
                chosen = frame.loc[frame.selected_arm == arm]
                ax.scatter(chosen.question_id, chosen.selected_arm, s=12, color=POOL_COLORS[arm], alpha=.65)
            ax.set(title="Model actually called over questions", ylabel="Selected model")
            ax.set_yticks(range(3), MODEL_LABELS)
        else:
            shares = [rolling((frame.selected_arm == arm).astype(float), window) for arm in range(3)]
            ax.stackplot(frame.question_id, *shares, labels=MODEL_LABELS, colors=POOL_COLORS, alpha=.9)
            ax.set(title="Rolling model-selection share", ylabel="Share of calls", ylim=(0, 1))
            ax.yaxis.set_major_formatter(PercentFormatter(1)); outside_legend(ax)
        ax.set_xlabel("Dataset question ID"); shade(ax)
        gallery.save(fig, name, "01_routing_" + mode, ax.get_title(), routing_note)

    for column, pool in zip(DIFFICULTY, POOL_NAMES):
        fig, ax = chart()
        bins = pd.qcut(frame[column], 5, duplicates="drop")
        counts_table = pd.crosstab(bins, frame.selected_arm, dropna=False).reindex(columns=range(3), fill_value=0)
        fractions = counts_table.div(counts_table.sum(axis=1), axis=0)
        im = ax.imshow(fractions, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.grid(False); ax.set_xticks(range(3), MODEL_TICKS)
        ax.set_yticks(range(len(fractions)), [f"{interval.left:.2f} - {interval.right:.2f} (n={int(n)})"
                                             for interval,n in zip(fractions.index, counts_table.sum(axis=1))])
        for i in range(len(fractions)):
            for j in range(3):
                value = fractions.iloc[i,j]
                ax.text(j,i,f"{value:.1%}\n(n={counts_table.iloc[i,j]})",ha="center",va="center",color="white" if value>.55 else "#0f172a")
        ax.set(title=pool + "-pool difficulty vs called model", xlabel="Called model", ylabel="Difficulty quintile (low to high)")
        fig.colorbar(im, ax=ax, label="Share of calls within difficulty bin", format=PercentFormatter(1))
        counts_table.rename(columns=dict(enumerate(MODEL_LABELS))).to_csv(
            gallery.output / "data" / f"{name}_{column}_selection_counts.csv")
        gallery.save(fig, name, "02_" + column + "_selection", ax.get_title(),
                     note + "\nRows are equal-frequency difficulty bins; each row sums to 100%. Association is not causation.")

    analysis = frame.loc[frame.selection_phase != "warm_start"] if "selection_phase" in frame else frame
    correlations = np.array([[correlation(analysis[column], (analysis.selected_arm == arm).astype(float)) for arm in range(3)] for column in DIFFICULTY])
    fig, ax = chart()
    im = ax.imshow(np.ma.masked_invalid(correlations), cmap="RdBu", vmin=-1, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(3), [f"Called {tick}\n(n={(analysis.selected_arm == arm).sum():,})" for arm,tick in enumerate(MODEL_TICKS)])
    ax.set_yticks(range(3), [pool + " difficulty" for pool in POOL_NAMES])
    for i in range(3):
        for j in range(3):
            value=correlations[i,j]
            ax.text(j,i,f"{value:+.3f}" if np.isfinite(value) else "N/A",ha="center",va="center")
    ax.set_title("Difficulty / called-model correlation")
    fig.colorbar(im, ax=ax, label="Pearson correlation with selection indicator")
    corr_note = "Logged warm-start rows excluded." if "selection_phase" in frame else "All rows included; initialization was not logged."
    gallery.save(fig,name,"03_difficulty_correlations","Difficulty-to-selection correlations",corr_note + "\nAssociation only; rare selections produce unstable correlations. N/A means no variation.")
    pd.DataFrame(correlations,index=DIFFICULTY,columns=MODEL_LABELS).to_csv(gallery.output/"data"/f"{name}_difficulty_correlations.csv")

    arm_rows=[]
    for arm,pool in enumerate(POOL_NAMES):
        group=frame.loc[frame.selected_arm==arm]
        arm_rows.append({"arm":arm,"model":MODEL_LABELS[arm],"calls":len(group),"accuracy":group.correctness.mean(),
                         "mean_cost_cents":group.cost.mean()*100,"mean_reward":group.reward.mean(),"mean_latency":group.latency.mean()})
    table=pd.DataFrame(arm_rows)
    table.to_csv(gallery.output/"data"/f"{name}_selected_model_metrics.csv",index=False)
    for column,title in (("calls","Calls by selected model"),("accuracy","Correctness on selected questions"),
                         ("mean_cost_cents","Mean answering cost by selected model (USD cents)"),("mean_reward","Mean reward by selected model")):
        fig,ax=chart()
        bars=ax.bar(MODEL_TICKS,table[column],color=POOL_COLORS)
        ax.set_title(title); ax.set_xlabel("Selected model")
        ax.set_ylabel({"calls":"Number of calls","accuracy":"Accuracy","mean_cost_cents":"USD cents","mean_reward":"Mean reward"}[column])
        if column=="accuracy":
            ax.set_ylim(0,1.15);ax.yaxis.set_major_formatter(PercentFormatter(1))
        else:
            ax.margins(y=.15)
        for bar,value in zip(bars,table[column]):
            if pd.notna(value):
                text=f"{value:.1%}" if column=="accuracy" else f"{value:,.0f}" if column=="calls" else f"{value:.3f}"
                ax.annotate(text,(bar.get_x()+bar.get_width()/2,value),ha="center",va="bottom" if value>=0 else "top",
                            xytext=(0,5 if value>=0 else -5),textcoords="offset points")
        gallery.save(fig,name,"04_selected_model_"+column,title,note + "\nModels receive different questions; these outcomes do not replace the fixed-model baseline comparisons.")

    scores=frame[["ucb_nano","ucb_mini","ucb_strong"]].to_numpy()
    selected=scores[np.arange(len(frame)),frame.selected_arm.to_numpy(dtype=int)]
    margin=np.sort(scores,axis=1)[:,-1]-np.sort(scores,axis=1)[:,-2]
    nonmax=selected<scores.max(axis=1)-1e-9
    fig,ax=chart()
    for arm,pool in enumerate(POOL_NAMES):
        ax.plot(frame.question_id,rolling(pd.Series(scores[:,arm],index=frame.index),window),label=MODEL_LABELS[arm],color=POOL_COLORS[arm])
    ax.set(title="Pre-decision UCB scores over questions",ylabel="Rolling mean UCB score",xlabel="Dataset question ID");outside_legend(ax)
    gallery.save(fig,name,"05_ucb_scores","UCB score trajectories",note)
    fig,ax=chart()
    ax.plot(frame.question_id,margin,color=color,alpha=.65,linewidth=1,label="Highest minus second-highest UCB")
    ax.scatter(frame.question_id[nonmax],margin[nonmax],color="#dc2626",s=25,label=f"Called model below max UCB (n={nonmax.sum()})",zorder=3)
    ax.set(title="UCB decision margin and non-max selections",ylabel="UCB score margin",xlabel="Dataset question ID");outside_legend(ax)
    gallery.save(fig,name,"05_ucb_decision_margin","UCB decision margins",note + "\nInitialization may force non-max choices. Score gaps are not calibrated confidence or measured regret.")

    for column,title,ylabel,mode in (("correctness","Cumulative accuracy","Accuracy","expanding"),
                                     ("reward","Rolling observed reward","Mean reward","rolling"),
                                     ("cost","Cumulative answering cost","USD","sum")):
        fig,ax=chart()
        series=frame[column].expanding().mean() if mode=="expanding" else rolling(frame[column],window) if mode=="rolling" else frame[column].cumsum()
        ax.plot(frame.question_id,series,color=color);ax.set_title(title);finish_axis(ax,ylabel,column=="correctness")
        if column=="reward": ax.axhline(0,color="#94a3b8",linestyle=":")
        gallery.save(fig,name,"06_learning_"+column,title,note)
    fig,ax=chart()
    chosen_difficulty=frame[DIFFICULTY].to_numpy()[np.arange(len(frame)),frame.selected_arm.to_numpy(dtype=int)]
    for correct,shade_color,outcome in ((0,"#dc2626","Incorrect"),(1,"#0f766e","Correct")):
        mask=frame.correctness==correct
        ax.scatter(chosen_difficulty[mask],frame.reward[mask],color=shade_color,s=16,alpha=.35,label=outcome)
    ax.set(title="Selected-pool difficulty vs observed reward",xlabel="Historical pool difficulty score",ylabel="Recorded reward");outside_legend(ax)
    gallery.save(fig,name,"06_difficulty_reward","Selected-pool difficulty vs reward",note + "\nHistorical difficulty is a quality deficit, not a calibrated failure probability for today's deployments.")
    difficulty_means_plot(gallery, name, frame)
    if "selection_phase" in frame and (frame.selection_phase == "warm_start").any():
        difficulty_means_plot(gallery, name, frame.loc[frame.selection_phase != "warm_start"], post_warm_start=True)


def write_index(gallery, frames, matched, metadata):
    groups = (("comparisons", "Five-run comparisons"),
              ("linucb_earlier", "Earlier LinUCB run"),
              ("linucb_warm_start", "LinUCB with 30 warm-start questions"))
    cards = []
    for name, frame in frames.items():
        record = metrics(matched[name])
        cards.append(f"<tr><td>{html.escape(RUNS[name][0])}</td><td>{len(frame):,} / 2,216</td>"
                     f"<td>{record['accuracy']:.2%}</td><td>${record['mean_cost_usd']:.6f}</td>"
                     f"<td>{record['mean_latency_seconds']:.2f} s</td><td>{record['mean_reward']:.3f}</td></tr>")
    sections = []
    for folder, label in groups:
        figures = []
        for figure in gallery.figures:
            if figure["folder"] != folder:
                continue
            prefix = f"{folder}/{figure['name']}"
            title = html.escape(figure["title"])
            anchor = ' id="cost-accuracy"' if figure["name"] == "07_cost_accuracy" else ""
            figures.append(f'<article{anchor}><h3>{title}</h3><a href="{prefix}.png"><img loading="lazy" src="{prefix}.png" alt="{title}"></a>'
                           f'<p>{html.escape(figure["caption"])}</p><a href="{prefix}.png">PNG</a> · '
                           f'<a href="{prefix}.svg">SVG (editable vector)</a></article>')
        sections.append(f'<section id="{folder}"><h2>{label}</h2>{"".join(figures)}</section>')
    current_reports = (
        ("live_ablation_3warm", "Live results with 3 warm-up questions"),
        ("live_ablation", "Live results with 30 warm-up questions"),
        ("live_warm_start_comparison", "Live comparison of both warm-up lengths"),
    )
    live_links = "".join(f'<li><a href="{folder}/index.html">{label}</a></li>'
                         for folder, label in current_reports if (gallery.output / folder / "index.html").is_file())
    page = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>GSM8K evaluation visuals</title>
<style>body{font:16px/1.6 system-ui,sans-serif;color:#172033;background:#f1f5f9;margin:0}main{max-width:1280px;margin:auto;padding:36px 22px}h1{font-size:38px;margin-bottom:8px}h2{margin-top:50px}h3{margin-top:0}a{color:#1d4ed8}nav{display:flex;gap:20px;flex-wrap:wrap}.note{background:#fff7ed;border-left:5px solid #ea580c;padding:18px 24px;margin:24px 0}article,.panel{background:white;padding:24px;border-radius:12px;margin:22px 0;box-shadow:0 2px 8px #0f172a0a}img{width:100%;height:auto}article p,.muted{color:#64748b;font-size:14px}table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;border-bottom:1px solid #e2e8f0;padding:12px 8px}.scroll{overflow:auto}code{background:#e2e8f0;padding:2px 5px;border-radius:3px}</style></head><body><main>
<h1>GSM8K evaluation visuals</h1>
"""
    if live_links:
        page += f'<section class="panel"><h2 style="margin-top:0">Completed live evaluation</h2><ul>{live_links}</ul></section>'
    page += ('<h2>Earlier routing pilot</h2><p>Three fixed-model baselines and two blended LinUCB runs. '
             'The pilot used a cost weight of 0.2.</p>'
             '<nav><a href="#comparisons">Pilot comparisons</a><a href="#linucb_earlier">Earlier LinUCB</a>'
             '<a href="#linucb_warm_start">Warm-start LinUCB</a><a href="manifest.json">Pilot snapshot manifest</a></nav>')
    partial = gallery.common_n < 2216
    page += (f'<div class="note"><strong>{"Partial baseline snapshot" if partial else "All runs complete"}</strong><br>'
             f'Comparison graphs use the same {gallery.common_n:,} question IDs in every run. '
             'LinUCB diagnostic figures use all 2,216 questions per run. '
             f'Snapshot: {html.escape(metadata["generated_at_utc"])}. Refresh the page for updated figures.</div>')
    page += ('<div class="panel scroll"><h2 style="margin-top:0">Comparison on matched questions</h2><table><thead><tr>'
             '<th>Run</th><th>Available rows</th><th>Matched accuracy</th><th>Mean answering cost</th>'
             '<th>Mean recorded latency</th><th>Mean reward</th></tr></thead><tbody>' + "".join(cards) +
             '</tbody></table><p><a href="data/summary_matched_questions.csv">Matched summary CSV</a> · '
             '<a href="data/summary_all_available.csv">Available-row summary CSV</a> · '
             '<a href="data/paired_outcomes.csv">Paired outcome counts</a></p></div>')
    tradeoff_rows = []
    for row in cost_accuracy_tradeoffs(matched).to_dict("records"):
        tradeoff_rows.append(
            f'<tr><td>{html.escape(RUNS[row["router"]][0])}</td>'
            f'<td>{html.escape(RUNS[row["baseline"]][0])}</td>'
            f'<td>{row["cost_savings_percent"]:+.1f}%</td>'
            f'<td>{row["accuracy_change_pp"]:+.2f} pp</td></tr>')
    page += ('<div class="panel scroll"><h2 style="margin-top:0">Does LinUCB balance cost and accuracy?</h2>'
             '<p><a href="#cost-accuracy">See the cost vs accuracy graph and observed Pareto frontier</a>. '
             'Positive cost savings mean the router is cheaper; positive accuracy changes mean it is more accurate. '
             'A saving with a negative accuracy change exposes the tradeoff directly.</p>'
             '<table><thead><tr><th>Router</th><th>Compared with</th><th>Cost savings</th><th>Accuracy change</th></tr>'
             '</thead><tbody>' + ''.join(tradeoff_rows) + '</tbody></table>'
             '<p><a href="data/cost_accuracy_tradeoffs.csv">Download the tradeoff table</a> · '
             '<a href="data/cost_accuracy_frontier.csv">Frontier and cost per correct answer</a></p>'
             '<p class="muted">All values use matched question IDs. The frontier compares these five observed runs; '
             'it does not establish statistical superiority or an optimal routing policy.</p></div>')
    page += ('<div class="panel"><h2 style="margin-top:0">How to read these figures</h2><ul>'
             '<li>The pool contains 2,216 GSM8K official-training questions excluded from predictor fitting, '
             'including predictor-validation questions. It is separate from the official 1,319-question test set.</li>'
             '<li>Costs are estimates using the experiment’s fixed input/output token prices. They exclude routing, retrieval and embeddings, '
             'and apply no cached-input discount. Reward = correctness − 0.2 × cost / $0.001.</li>'
             '<li>Latency is recorded answering-call latency, using provider timestamps where available and wall time otherwise. '
             'Some timestamps are rounded to whole seconds. These are different runs/resources and concurrency settings; '
             'the plots are not a controlled end-to-end speed benchmark.</li>'
             '<li>Historical difficulty scores describe quality deficits of historical model pools. They are not calibrated failure '
             'probabilities for the current deployments. Correlations are descriptive and may be unstable for rarely selected models.</li>'
             '<li>The same 500-output-token cap applies to all answering models. Empty/truncated outputs are graded with the original '
             'grader, and reasoning tokens consume output usage. See the completeness graph before interpreting weak-model accuracy.</li>'
             '<li>Both router files are Condition B runs. The newer file logs 30 warm-start questions; the earlier CSV does not log '
             'its initialization phase. These figures do not compare neural-only against blended difficulty.</li>'
             '<li>Rolling curves average the last 100 evaluated questions by default; cumulative curves average or sum from the first '
             'question. Cumulative summed response latencies would not measure elapsed runtime, so they are not plotted.</li>'
             '</ul><p class="muted">PNG files are rendered at 180 dpi; SVGs retain editable vector text and graphics. '
             'Exact source CSV snapshots and their hashes are saved with each export. These are exploratory descriptive results.</p></div>')
    page += "".join(sections) + "</main></body></html>"
    temporary = gallery.output / "index.html.tmp"
    temporary.write_text(page, encoding="utf-8")
    replace_file(temporary, gallery.output / "index.html")


def build_visuals(input_dir, output_dir, window=100):
    configure_style()
    previous_manifest = output_dir / "manifest.json"
    previous_figures = (json.loads(previous_manifest.read_text(encoding="utf-8")).get("figures", [])
                        if previous_manifest.exists() else [])
    for folder in ("data", "snapshots"):
        (output_dir / folder).mkdir(parents=True, exist_ok=True)
    frames, sources = {}, {}
    for name, (_, filename, _) in RUNS.items():
        path = input_dir / filename
        raw = path.read_bytes()
        frame = validate_frame(pd.read_csv(BytesIO(raw)), name)
        if name in ("weak", "intermediate", "strong"):
            expected_arm = ("weak", "intermediate", "strong").index(name)
            if not (frame.selected_arm == expected_arm).all():
                raise ValueError(f"{name}: baseline changed model")
        frames[name] = frame
        (output_dir / "snapshots" / filename).write_bytes(raw)
        sources[name] = {"filename": filename, "sha256": hashlib.sha256(raw).hexdigest(),
                         "rows": len(frame), "complete": len(frame) == 2216}
    matched, ids = common_frames(frames)
    for name, frame in matched.items():
        if not np.allclose(frame[DIFFICULTY], matched["linucb_earlier"][DIFFICULTY], atol=1e-12):
            raise ValueError(f"{name}: difficulty context differs on matched question IDs")
    for label, data in (("matched_questions", matched), ("all_available", frames)):
        pd.DataFrame([{"run": name, "label": RUNS[name][0], **metrics(frame)}
                      for name, frame in data.items()]).to_csv(output_dir / "data" / f"summary_{label}.csv", index=False)
    paired = []
    for router in ("linucb_earlier", "linucb_warm_start"):
        for baseline in ("weak", "intermediate", "strong"):
            a, b = matched[router].correctness, matched[baseline].correctness
            paired.append({"router": router, "baseline": baseline, "questions": len(ids),
                           "both_correct": int(((a == 1) & (b == 1)).sum()),
                           "router_only_correct": int(((a == 1) & (b == 0)).sum()),
                           "baseline_only_correct": int(((a == 0) & (b == 1)).sum()),
                           "both_incorrect": int(((a == 0) & (b == 0)).sum()),
                           "accuracy_difference_pp": float((a - b).mean() * 100)})
    pd.DataFrame(paired).to_csv(output_dir / "data/paired_outcomes.csv", index=False)
    metadata = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "sources": sources,
                "matched_questions": len(ids), "matched_question_ids": ids,
                "window": window, "expected_questions": 2216,
                "all_complete": all(source["complete"] for source in sources.values())}
    gallery = Gallery(output_dir, len(ids), window)
    comparison_plots(gallery, matched)
    completeness_plot(gallery, input_dir, set(ids))
    for name in ("linucb_earlier", "linucb_warm_start"):
        linucb_plots(gallery, name, frames[name])
    gallery.figures.sort(key=lambda figure: (figure["folder"], figure["name"]))
    metadata["figures"] = gallery.figures
    save_json(output_dir / "manifest.json", metadata)
    write_index(gallery, frames, matched, metadata)
    current = {(figure["folder"], figure["name"]) for figure in gallery.figures}
    obsolete = [figure for figure in previous_figures if (figure["folder"], figure["name"]) not in current]
    if obsolete:
        archive = output_dir / "archive/previous_layout" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        root = output_dir.resolve()
        for figure in obsolete:
            for extension in ("png", "svg"):
                source = (output_dir / figure["folder"] / (figure["name"] + "." + extension)).resolve()
                destination = (archive / figure["folder"] / source.name).resolve()
                if not source.is_relative_to(root) or not destination.is_relative_to(root):
                    raise ValueError("Figure archive path must stay within the visuals directory")
                if source.exists():
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    replace_file(source, destination)
    print(f"Exported {len(gallery.figures)} figures as PNG + SVG; "
          f"{len(ids)}/2216 matched questions; gallery: {output_dir / 'index.html'}", flush=True)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--live-ablation", action="store_true", help="Plot the live difficulty-context comparison.")
    parser.add_argument("--warm-start", choices=("3", "30", "both"), help="Warm-up length for --live-ablation (default: 30).")
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--watch", action="store_true", help="Refresh while baseline CSVs are growing; stop once all are complete")
    parser.add_argument("--refresh-seconds", type=int, default=120)
    args = parser.parse_args()
    if args.window < 1 or args.refresh_seconds < 10:
        parser.error("window must be positive and refresh-seconds must be at least 10")
    if args.live_ablation:
        if args.watch:
            parser.error("--live-ablation requires completed result files")
        from .plot_live_ablation import build_live_visuals, live_gallery_name

        study = args.input_dir or ROOT / "results/updated_reward_results"
        visuals = ROOT / "results/visuals"
        if args.warm_start == "both":
            from .plot_live_warm_start import build_warm_start_comparison

            visuals = args.output_dir or visuals
            for warm_start in (3, 30):
                build_live_visuals(study, visuals / live_gallery_name(warm_start), args.window, warm_start, linked_galleries=True)
            build_warm_start_comparison(visuals, study)
        else:
            warm_start = int(args.warm_start or 30)
            build_live_visuals(study, args.output_dir or visuals / live_gallery_name(warm_start),
                               args.window, warm_start)
        return
    if args.warm_start is not None:
        parser.error("--warm-start requires --live-ablation")
    args.input_dir = args.input_dir or ROOT / "results"
    args.output_dir = args.output_dir or ROOT / "results/visuals"
    while True:
        signature = tuple((args.input_dir / run[1]).stat().st_mtime_ns for run in RUNS.values())
        metadata = build_visuals(args.input_dir, args.output_dir, args.window)
        if not args.watch or metadata["all_complete"]:
            return
        started_waiting = time.monotonic()
        while True:
            time.sleep(min(30, args.refresh_seconds))
            elapsed = time.monotonic() - started_waiting
            if elapsed < args.refresh_seconds:
                continue
            latest = tuple((args.input_dir / run[1]).stat().st_mtime_ns for run in RUNS.values())
            if latest != signature:
                break
            if elapsed >= 600:
                print("No new baseline CSV updates for 10 minutes; watcher stopped. Re-run to refresh.", flush=True)
                return


if __name__ == "__main__":
    main()
