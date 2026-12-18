"""Compare live three- and thirty-question warm-ups on the shared orders."""

import json

from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from .evaluate_baselines import save_json, sha256
from .plot_ablation_reports import load_fixed_baselines
from .plot_live_ablation import (
    ARMS, CONDITIONS, ORDER_SCOPE, ORIGINAL_SCOPE, QUESTIONS, figure_cards, live_gallery_name, report_header,
    load_runs, save_order_curves,
)
from .plot_results import Gallery, POOL_COLORS, chart, configure_style


WARM_COLORS = {3: "#b45309", 30: "#2563eb"}
FIXED_MODELS = tuple(f"Always {arm}" for arm in ARMS)
FIXED_STYLES = tuple(zip(FIXED_MODELS, ("#64748b", "#7c3aed", "#be185d")))
ACCURACY = "Accuracy (%)"
TRACKED_COST = "Tracked cost per run (USD)"
METRICS = (
    ("accuracy_pct", "accuracy", "Accuracy by warm-up length", "Accuracy (%)"),
    ("mean_reward", "reward", "Reward by warm-up length", "Mean reward per question"),
    ("total_tracked_cost_usd", "tracked_cost", "Tracked cost by warm-up length", "Tracked cost per run (USD)"),
    ("mean_answering_seconds", "answering_time", "Answering time by warm-up length", "Mean answering time (seconds)"),
)


def save_paired_figure(gallery, paired, field, name, title, xlabel):
    fig, ax = chart()
    for y, mode in enumerate(CONDITIONS):
        values = paired.loc[mode]
        order_positions = y + np.linspace(-.16, .16, len(values))
        ax.hlines(order_positions, values[3], values[30], color="#94a3b8", linewidth=1, zorder=1)
        for warm, position in ((3, y - .29), (30, y + .29)):
            color = WARM_COLORS[warm]
            ax.scatter(values[warm], order_positions, color=color, s=23, zorder=2)
            ax.errorbar(values[warm].mean(), position, xerr=values[warm].std(), color=color,
                        marker="D", markersize=6, capsize=4, zorder=3)
    labels = [name for name, _ in CONDITIONS.values()]
    ax.set(title=title, xlabel=xlabel, yticks=range(len(labels)), ylim=(len(labels) - .5, -.5))
    ax.set_yticklabels(labels)
    ax.grid(axis="y", visible=False)
    if field == "accuracy_pct":
        ax.xaxis.set_major_formatter(PercentFormatter(100))
    handles = [Line2D([], [], color=color, marker="o", linestyle="none", label=f"{warm} warm-up questions")
               for warm, color in WARM_COLORS.items()]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.17), ncol=2)
    note = ("Each line connects results for the same order. Diamonds and whiskers show the mean ± sample SD across orders. "
            "Both lengths use fresh answering calls.")
    if name in ("tracked_cost", "reward"):
        note += " LLM scoring is included. The blended condition records answering cost only."
    elif name == "answering_time":
        note += " This timing covers the answering call; historical and newer runs can use different clocks."
    gallery.save(fig, "figures", name, title, note)


def save_policy_tradeoff(gallery, means):
    fig, ax = chart()
    warm_markers = {3: "o", 30: "D"}
    baseline_color = "#475569"
    for policy in FIXED_MODELS:
        row = means[30].loc[policy]
        position = (row[TRACKED_COST], row[ACCURACY])
        ax.scatter(*position, marker="s", s=50, color=baseline_color, edgecolor="white", linewidth=.7, zorder=4)
        if policy == "Always GPT-4.1 Mini":
            ax.annotate(policy, position, xytext=(32, 32), textcoords="offset points",
                        arrowprops={"arrowstyle": "-", "color": baseline_color, "shrinkB": 5},
                        color=baseline_color, fontsize=9)
        else:
            ax.annotate(policy, position, xytext=(0, 10), textcoords="offset points",
                        ha="center", color=baseline_color, fontsize=9)

    for policy, color in CONDITIONS.values():
        rows = pd.DataFrame({warm: table.loc[policy] for warm, table in means.items()}).T
        ax.plot(rows[TRACKED_COST], rows[ACCURACY], color=color, alpha=.65, linewidth=1.2)
        for warm, marker in warm_markers.items():
            row = rows.loc[warm]
            ax.errorbar(row[TRACKED_COST], row[ACCURACY], xerr=row[f"{TRACKED_COST} SD"],
                        yerr=row[f"{ACCURACY} SD"], fmt=marker, markersize=8, markeredgecolor="white",
                        color=color, capsize=3, elinewidth=1.1, zorder=3)

    title = "Accuracy versus tracked cost for all six policies"
    ax.set(title=title, xlabel="Tracked cost for 2,216 questions (USD, log scale)", ylabel="Answer accuracy",
           xscale="log")
    ticks = [.35, .5, .7, 1., 1.5, 2., 3.]
    ax.set_xticks(ticks, [f"${value:.2f}" for value in ticks])
    ax.minorticks_off()
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.margins(x=.13, y=.16)
    handles = [Line2D([], [], color=color, label=policy) for policy, color in CONDITIONS.values()]
    handles.extend(Line2D([], [], color=baseline_color, marker=marker, linestyle="none", label=f"{warm}-question warm-up")
                   for warm, marker in warm_markers.items())
    handles.append(Line2D([], [], color=baseline_color, marker="s", linestyle="none", label="Fixed model"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.14), ncol=3)
    gallery.save(fig, "figures", "all_policy_cost_accuracy", title,
                 "Points show full-run means for Orders 1–5. Whiskers show ±1 sample SD in cost and accuracy. "
                 "Each fixed model appears once because both warm-up reports reuse its recorded answers. "
                 "LLM scoring charges are included. " + ORIGINAL_SCOPE)


def save_order_diagnostics(gallery, study, orders, sources):
    curves, accuracy, selections = {}, [], {}
    lower, upper = 0., 0.
    for warm in WARM_COLORS:
        frames, raw_sources = load_runs(study, warm)
        selections[warm] = {mode: np.column_stack([frames[mode, order].selected_arm for order in orders])
                            for mode in CONDITIONS}
        fixed = load_fixed_baselines(study, {order: frames["none", order] for order in orders}, raw_sources)
        sources[f"{warm}_question_logs"] = raw_sources
        groups = {style: [frames[mode, order] for order in orders] for mode, style in CONDITIONS.items()}
        groups.update({style: [fixed[arm, order] for order in orders] for arm, style in enumerate(FIXED_STYLES)})
        reference = [fixed[1, order] for order in orders]
        curves[warm] = {
            style: [(run.reward - mini.reward).cumsum() for run, mini in zip(runs, reference)]
            for style, runs in groups.items()
        }
        accuracy.append([[100 * run.correctness.mean() for run in runs] for runs in groups.values()])
        for runs in curves[warm].values():
            values = pd.concat(runs, axis=1)
            center, spread = values.mean(axis=1), values.std(axis=1)
            lower = min(lower, (center - spread).min())
            upper = max(upper, (center + spread).max())

    pad = .05 * (upper - lower)
    for warm, series in curves.items():
        title = f"Reward gap vs Mini ({warm}-question warm-up)"
        note = ("At each question, we subtract the reward from always using GPT-4.1 Mini and add the difference to the running total. "
                "Positive values favor the policy. Lines average Orders 1–5, with bands showing ±1 sample SD. "
                f"Gray marks warm-up. LLM scoring charges are included. {ORIGINAL_SCOPE}")
        save_order_curves(gallery, "figures", f"cumulative_reward_gap_{warm}warm", title, "Total reward difference so far",
                          series, warm, note, dashed_labels=FIXED_MODELS, shade_fixed=True, ylim=(lower - pad, upper + pad))

    fig, ax = chart()
    values = np.concatenate(accuracy, axis=1)
    mini_row = len(CONDITIONS) + 1
    delta = values - values[mini_row]
    norm = TwoSlopeNorm(vmin=delta.min(), vcenter=0, vmax=delta.max())
    image = ax.imshow(delta, cmap="RdBu", norm=norm, aspect="auto")
    for row, col in np.ndindex(values.shape):
        color = "white" if abs(norm(delta[row, col]) - .5) > .33 else "#0f172a"
        ax.text(col, row, f"{values[row, col]:.1f}%", ha="center", va="center", color=color, fontsize=9)
    labels = [policy for policy, _ in CONDITIONS.values()] + list(FIXED_MODELS)
    ax.set(xticks=range(values.shape[1]), xticklabels=[f"Order {order}" for _ in WARM_COLORS for order in orders],
           yticks=range(len(labels)), yticklabels=labels)
    ax.axvline(len(orders) - .5, color="white", linewidth=3)
    for column, warm in enumerate(WARM_COLORS):
        ax.text((column + .5) / len(WARM_COLORS), -.065, f"{warm}-question warm-up", transform=ax.transAxes,
                ha="center", va="top", fontsize=10, weight="bold")
    title = "Accuracy by policy and question order"
    ax.set_title(title)
    ax.grid(False)
    fig.colorbar(image, ax=ax, label="Accuracy difference vs GPT-4.1 Mini (pp)")
    gallery.save(fig, "figures", "accuracy_by_policy_and_order", title,
                 "Cells show full-run accuracy. Color shows the percentage-point difference versus always using GPT-4.1 Mini. "
                 "The fixed baselines reuse the same answers across orders. Router cells use each run’s observed answers.")
    save_model_shares(gallery, selections)


def save_model_shares(gallery, selections):
    positions = np.arange(1, QUESTIONS + 1)
    for mode, (policy, _) in CONDITIONS.items():
        for warm, by_policy in selections.items():
            choices = by_policy[mode]
            shares = [np.cumsum(choices == arm, axis=0).mean(axis=1) / positions for arm in range(len(ARMS))]
            labels = [f"{model} ({values[-1]:.2%})" for model, values in zip(ARMS, shares)]
            fig, ax = chart()
            ax.stackplot(positions, *shares, labels=labels, colors=POOL_COLORS, alpha=.94)
            ax.axvline(warm + .5, color="#1e293b", linestyle="--", linewidth=1, alpha=.8)
            title = f"{policy} · {warm}-question warm-up"
            ax.set(title=title, xlabel="Position in the assigned question order", ylabel="Share of calls so far",
                   xlim=(1, QUESTIONS), ylim=(0, 1), xticks=[1, 500, 1000, 1500, 2000],
                   yticks=np.linspace(0, 1, 6))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncol=3)
            gallery.save(fig, "model_selection", f"{mode}_{warm}warm", title,
                         "Each band shows a model’s share of answering calls through that question, averaged across Orders 1–5. "
                         "The dashed line marks the end of warm-up. Legend percentages show the final shares.")


def build_warm_start_comparison(visuals, study):
    sources, tables, means = {}, [], {}
    expected = list(range(1, 6))
    expected_policies = {*FIXED_MODELS, *(policy for policy, _ in CONDITIONS.values())}
    for warm in (3, 30):
        source = visuals / live_gallery_name(warm)
        manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
        if manifest["warm_start"] != warm or manifest["matched_orders"] != expected:
            raise ValueError(f"Live warm-up comparison requires all five orders: {source}")
        path = source / "data/per_run.csv"
        table = pd.read_csv(path)
        keys = {(mode, order) for mode in CONDITIONS for order in expected}
        if (not table.warm_start.eq(warm).all() or not table.questions.eq(QUESTIONS).all()
                or len(table) != len(keys) or set(zip(table.condition, table.order)) != keys):
            raise ValueError(f"Unexpected run coverage: {path}")
        sources[str(warm)] = {"path": path.relative_to(visuals).as_posix(), "sha256": sha256(path)}
        tables.append(table)
        path = source / "all_policies_matched/means.csv"
        table = pd.read_csv(path, index_col="Policy")
        if not table.Orders.eq(len(expected)).all() or len(table) != len(expected_policies) or set(table.index) != expected_policies:
            raise ValueError(f"Unexpected policy coverage: {path}")
        sources[f"{warm}_policy_means"] = {"path": path.relative_to(visuals).as_posix(), "sha256": sha256(path)}
        means[warm] = table

    baseline_metrics = [ACCURACY, TRACKED_COST, f"{ACCURACY} SD", f"{TRACKED_COST} SD"]
    if not np.allclose(means[3].loc[list(FIXED_MODELS), baseline_metrics],
                       means[30].loc[list(FIXED_MODELS), baseline_metrics], rtol=0, atol=1e-12):
        raise ValueError("The fixed-model metrics differ between warm-up reports")

    output = visuals / "live_warm_start_comparison"
    configure_style()
    gallery = Gallery(output, QUESTIONS, window=None, figure_tag="Live routing | Warm-up comparison")
    save_order_diagnostics(gallery, study, expected, sources)
    save_policy_tradeoff(gallery, means)
    episodes = pd.concat(tables, ignore_index=True)
    changes, summaries = [], []
    for field, name, title, xlabel in METRICS:
        paired = episodes.pivot(index=["condition", "order"], columns="warm_start", values=field)
        save_paired_figure(gallery, paired, field, name, title, xlabel)
        delta = paired.rename(columns={3: "3warm", 30: "30warm"}).reset_index()
        delta["metric"], delta["30warm_minus_3warm"] = field, delta["30warm"] - delta["3warm"]
        changes.append(delta)
        for mode, (label, _) in CONDITIONS.items():
            for warm in WARM_COLORS:
                values = paired.loc[mode, warm]
                summaries.append({"Policy": label, "Warm-up questions": warm, "Metric": xlabel,
                                  "Mean": values.mean(), "Sample SD": values.std()})

    pd.concat(changes, ignore_index=True).to_csv(output / "paired_orders.csv", index=False)
    table = pd.DataFrame(summaries)
    table.to_csv(output / "summary.csv", index=False)
    display = table.assign(Statistics=[f"{mean:.3f} ± {sd:.3f}" for mean, sd in zip(table["Mean"], table["Sample SD"])])
    display = display.pivot(index=["Policy", "Metric"], columns="Warm-up questions", values="Statistics")
    links = " · ".join(f'<a href="../{live_gallery_name(warm)}/index.html">{warm}-question gallery</a>' for warm in WARM_COLORS)
    intro = (f"{ORDER_SCOPE} The cumulative reward-gap charts, accuracy heatmap, and cost–accuracy scatter include all six policies. "
             "The paired charts compare the three adaptive routers across both live warm-up lengths. " + links
             + ' · <a href="#model-selection">Cumulative model selection</a>')
    share_grid = ('<style>.share-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}'
                  '.share-grid section{padding:12px;margin:0}.share-grid h2{font-size:1rem}'
                  '@media(max-width:680px){.share-grid{grid-template-columns:1fr}}</style>'
                  '<h2 id="model-selection">Cumulative model-selection share</h2>'
                  '<p>Charts count answering calls, including warm-up. The GPT-4.1 Mini scoring call in the LLM '
                  'condition is separate. Each fixed baseline always selects the same model.</p>'
                  '<div class="share-grid">' + figure_cards(gallery, "model_selection", "model_selection/") + '</div>')
    page = (report_header("3 vs 30 warm-up questions") + f"<p>{intro}</p>"
            '<div class="panel scroll">' + display.to_html() + '<p><a href="summary.csv">Summary statistics</a> · '
            '<a href="paired_orders.csv">Paired results by order</a></p></div>'
            + share_grid + figure_cards(gallery, "figures", "figures/") + "</main></html>")
    (output / "index.html").write_text(page, encoding="utf-8")
    save_json(output / "manifest.json", {"matched_orders": list(range(1, 6)), "sources": sources, "figures": gallery.figures})
    print(f"Exported {len(gallery.figures)} warm-up comparison figures to {output}")
