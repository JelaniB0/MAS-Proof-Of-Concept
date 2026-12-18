"""Fixed-baseline reports and matched replay warm-up figures."""

import json
from pathlib import Path

from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from .evaluate_baselines import sha256
from .plot_live_ablation import (
    ARMS, CONDITIONS, ORIGINAL_FILES, ORIGINAL_SCOPE, QUESTIONS,
    cumulative, figure_cards, live_results_dir, load_runs, report_header, save_order_curves,
)
from .plot_results import POOL_COLORS, POOL_NAMES, chart, rolling, validate_frame


POLICY_METRICS = (
    ("reward", "reward", "Mean reward", "Reward per question", ".3f", 1, "", ""),
    ("correctness", "accuracy", "Answer accuracy", "Accuracy (%)", ".2f", 100, "%", " pp"),
    ("total_tracked_cost_usd", "cost", "Tracked cost", "Cost per question (USD cents)", ".4f", 100, "¢", "¢"),
    ("answering_seconds", "response_time", "Answering response time", "Answering time (seconds)", ".2f", 1, " s", " s"),
)
CUMULATIVE_LABELS = {
    "reward": ("Cumulative mean reward", "Mean reward per question so far"),
    "accuracy": ("Cumulative accuracy", "Accuracy so far (%)"),
    "cost": ("Cumulative tracked cost", "Total tracked cost so far (USD)"),
    "response_time": ("Cumulative mean answering time", "Mean answering time so far (seconds)"),
}


def policy_curve(values, metric, scale, window, view):
    if view == "rolling":
        return scale * rolling(values, window)
    return (1 if metric == "total_tracked_cost_usd" else scale) * cumulative(values, metric)


def write_report(gallery, folder, title, introduction, table, csv_labels):
    links = " · ".join(f'<a href="{filename}">{label}</a>' for filename, label in csv_labels.items())
    content = (report_header(title) + '<p><a href="../index.html">Live comparison gallery</a></p>'
               + f'<p>{introduction}</p><div class="panel scroll">{table}<p>{links}</p></div>'
               + figure_cards(gallery, folder) + '</main></html>')
    (gallery.output / folder / "index.html").write_text(content, encoding="utf-8")


def load_fixed_baselines(study, live, sources):
    baselines = {}
    for order, expected in live.items():
        folder = study / "randomized_runs" / Path(ORIGINAL_FILES[order]).parent
        for arm, pool in enumerate(POOL_NAMES):
            suffix = pool.lower()
            name = f"gsm8k_baseline_all_{suffix}_updatedReward.csv" if order == 1 else f"run_{order}_baseline_{suffix}.csv"
            path = folder / name
            frame = pd.read_csv(path)
            validate_frame(frame, path.name)
            if (not frame.question_id.equals(expected.question_id) or not frame.selected_arm.eq(arm).all()
                    or not frame.budget.eq(.001).all() or not frame.cost_weight.eq(1).all()):
                raise ValueError(f"Baseline does not match question order, model or reward settings: {path}")
            baselines[arm, order] = frame.rename(columns={"cost": "total_tracked_cost_usd", "latency": "answering_seconds"})
            sources[f"baseline/{suffix}/{order}"] = {"path": path.relative_to(study).as_posix(), "sha256": sha256(path)}
    return baselines


def save_baseline_reports(gallery, study, frames, sources, warm_start):
    orders = sorted(order for mode, order in frames if mode == "none")
    baselines = load_fixed_baselines(study, {order: frames["none", order] for order in orders}, sources)
    for mode in ("none", "llm"):
        folder = f"{mode}_baselines"
        name = CONDITIONS[mode][0]
        router = [frames[mode, order] for order in orders]
        group = {(name, "#7c3aed"): router}
        for arm, (model, baseline_color) in enumerate(zip(ARMS, POOL_COLORS)):
            group[f"Always {model}", baseline_color] = [baselines[arm, order] for order in orders]
        note = (f"Five matched question orders. The router used fresh answers and a {warm_start}-question warm-up; "
                "the fixed models use saved live answers on the same IDs. Bands show one sample SD across orders. "
                "Gray marks the router’s warm-up.")
        for metric, chart_title, ylabel in (
            ("reward", "Correctness–cost reward over the run", "Cumulative mean reward"),
            ("total_tracked_cost_usd", "Tracked cost over the run", "Cumulative tracked cost (USD)"),
            ("correctness", "Answer accuracy over the run", "Cumulative accuracy"),
            ("answering_seconds", "Answering time over the run", "Cumulative mean answering time (seconds)"),
        ):
            data = {label: [cumulative(frame[metric], metric) for frame in runs] for label, runs in group.items()}
            caption = note
            if metric == "answering_seconds":
                caption += " Timing covers answering calls. Historical and newer runs can use different timing methods."
            save_order_curves(gallery, folder, f"cumulative_{metric}", chart_title, ylabel, data, warm_start, caption,
                              percentage=metric == "correctness")

        for view, period in (("cumulative", "all questions answered so far"),
                             ("rolling", f"the last {gallery.window} questions")):
            fig, ax = chart()
            shares = [pd.concat([policy_curve(frame.selected_arm.eq(arm), "selection", 1,
                                             gallery.window, view) for frame in router], axis=1).mean(axis=1)
                      for arm in range(len(ARMS))]
            ax.stackplot(np.arange(1, QUESTIONS + 1), *shares, labels=ARMS, colors=POOL_COLORS)
            ax.axvspan(.5, warm_start + .5, color="#94a3b8", alpha=.22)
            ax.set(title=f"{view.capitalize()} model-selection share", xlabel="Position in the assigned question order",
                   ylabel="Share of calls", ylim=(0, 1))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncol=3)
            gallery.save(fig, folder, f"{view}_model_share", ax.get_title(),
                         f"The router’s selection share over {period}, averaged across five orders. "
                         f"Gray marks its {warm_start} warm-up questions.")

        rows = []
        for (label, _), runs in group.items():
            for order, frame in zip(orders, runs):
                rows.append({"Policy": label, "Order": order, "Accuracy (%)": 100 * frame.correctness.mean(),
                             "Tracked cost (USD)": frame.total_tracked_cost_usd.sum(), "Mean reward": frame.reward.mean()})
        per_run = pd.DataFrame(rows)
        per_run.to_csv(gallery.output / folder / "per_order.csv", index=False)
        mean = per_run.drop(columns="Order").groupby("Policy", sort=False).mean()
        introduction = (f"The router uses a {warm_start}-question warm-up. "
                        "The router and fixed models use the same 2,216 questions in each of five orders. "
                        "The table averages complete runs. Reward subtracts tracked cost divided by $0.001 from correctness. "
                        "Tracked cost includes LLM scoring where used.")
        write_report(gallery, folder, f"{name} vs fixed-model baselines", introduction,
                     mean.to_html(float_format=lambda v: f"{v:.4f}"), {"per_order.csv": "Per-order results"})
    return baselines


def save_routing_diagnostics(gallery, frames, baselines, matched, warm_start):
    gains = {style: [(frames[mode, order].correctness - baselines[1, order].correctness).cumsum()
                     for order in matched] for mode, style in CONDITIONS.items()}
    shared = ", ".join(map(str, matched))
    save_order_curves(gallery, "figures", "paired_correct_answers_vs_mini", "Correct answers gained or lost versus always using Mini",
                      "Cumulative additional correct answers", gains, warm_start,
                      f"Both policies are scored on the same question at each position. Curves average shared orders {shared}. "
                      "Bands show one sample SD across orders. The fixed GPT-4.1 Mini answers come from the saved baseline. "
                      "Gray marks the routers’ warm-up.", zero_line=True)

    orders = sorted(order for mode, order in frames if mode == "llm")
    reward_columns = {("LLM scorer with scoring cost", CONDITIONS["llm"][1]): "reward",
                      ("LLM scorer with answering cost only", CONDITIONS["original"][1]): "answering_only_reward"}
    gaps = {style: [(frames["llm", order][column] - frames["none", order].reward)
                    .expanding(min_periods=20).mean() for order in orders] for style, column in reward_columns.items()}
    save_order_curves(gallery, "figures", "paired_reward_gap_over_time", "When did the LLM scorer lose reward?",
                      "Cumulative mean reward difference versus no predictor", gaps, warm_start,
                      "Curves average the paired reward difference across five live orders. Bands show one sample SD. "
                      "Both lines use the same LLM routing decisions and answers. Their separation is the scoring cost penalty. "
                      f"Curves start after 20 observations, and gray marks the {warm_start} warm-up questions.", zero_line=True)

    nano_calls = {key: frame.selected_arm.iloc[warm_start:].eq(0).cumsum().to_numpy() for key, frame in frames.items()}
    original_peak = max(matched, key=lambda order: nano_calls["original", order][-1])
    llm_peak = max(orders, key=lambda order: nano_calls["llm", order][-1])
    selected = (("original", original_peak), ("llm", llm_peak), ("none", llm_peak))
    fig, ax = chart()
    positions = np.arange(warm_start + 1, QUESTIONS + 1)
    for key, counts in nano_calls.items():
        if key not in selected:
            ax.step(positions, counts, where="post", color="#cbd5e1", linewidth=1.1)
    for mode, order in selected:
        label, color = CONDITIONS[mode]
        counts = nano_calls[mode, order]
        ax.step(positions, counts, where="post", color=color, label=f"{label}, order {order} ({counts[-1]:,})")
    ax.plot([], [], color="#cbd5e1", linewidth=1.1, label="Other runs")
    title = "When the router started choosing GPT-5 Nano"
    ax.set(title=title, xlabel="Position in the assigned question order", ylabel="Cumulative GPT-5 Nano calls after warm-up")
    ax.legend(loc="upper left")
    gallery.save(fig, "figures", "cumulative_nano_calls", title,
                 "The highlighted original and LLM runs had the most Nano calls in their respective conditions. "
                 f"The no-predictor line uses the same order as the highlighted LLM run. The {warm_start} forced choices are excluded.")


def shared_policy_limits(study, frames, baselines, window, warm_start):
    other_warm = 30 if warm_start == 3 else 3
    other_dir = live_results_dir(study, other_warm)
    alternate = other_dir / f"all_orders_{other_warm}warm_live_comparison.csv"
    sets = [frames]
    if alternate.is_file():
        other_frames, _ = load_runs(study, other_warm)
        sets.append(other_frames)

    limits = {}
    for view in ("cumulative", "rolling"):
        for metric, name, _, _, _, scale, _, _ in POLICY_METRICS:
            lower, upper = [], []
            for group in [baselines, *sets]:
                for condition in dict.fromkeys(key[0] for key in group):
                    curves = pd.concat([policy_curve(frame[metric], metric, scale, window, view)
                                        for (key, _), frame in group.items() if key == condition], axis=1)
                    center = curves.mean(axis=1)
                    spread = 0 if view == "rolling" and group is baselines else curves.std(axis=1).fillna(0)
                    lower.append((center - spread).min())
                    upper.append((center + spread).max())
            low, high = min(lower), max(upper)
            pad = max((high - low) * .05, 1e-6)
            limits[view, name] = (low - pad if name == "reward" else max(0, low - pad),
                                  min(100, high + pad) if name == "accuracy" else high + pad)
    return limits


def save_all_policy_report(gallery, frames, baselines, matched, warm_start, limits):
    orders = sorted(order for mode, order in frames if mode == "none")
    available = ", ".join(map(str, orders))
    original = ", ".join(map(str, matched))
    scope = f"Uses orders {available} where recorded. The original blended predictor uses its saved orders ({original})."
    save_all_policy_view(gallery, "all_policies", frames, baselines, orders, warm_start, limits, scope,
                         '<a href="../all_policies_matched/index.html">Compare on the shared orders only</a>')
    save_all_policy_view(gallery, "all_policies_matched", frames, baselines, matched, warm_start, limits,
                         f"Every policy uses the same shared orders ({original}).",
                         '<a href="../all_policies/index.html">View all available orders</a>')


def save_all_policy_view(gallery, folder, frames, baselines, orders, warm_start, limits, scope, other_view):
    routers = {style: [frames[mode, order] for order in orders if (mode, order) in frames]
               for mode, style in CONDITIONS.items()}
    fixed_colors = ("#64748b", "#7c3aed", "#be185d")
    fixed = {(f"Always {model}", color): [baselines[arm, order] for order in orders]
             for arm, (model, color) in enumerate(zip(ARMS, fixed_colors))}
    groups = {**routers, **fixed}
    stats = {label: {"Orders": len(runs)} for (label, _), runs in groups.items()}
    warmup = f"Gray marks the routers’ {warm_start} warm-up questions."
    for metric, name, heading, unit, fmt, scale, mean_unit, sd_unit in POLICY_METRICS:
        for (label, color), runs in groups.items():
            run_means = [scale * run[metric].mean() for run in runs]
            mean, sd = np.mean(run_means), np.std(run_means, ddof=1)
            stats[label][unit] = mean
            stats[label][f"{unit} SD"] = sd

    for view in ("cumulative", "rolling"):
        for metric, name, heading, unit, fmt, scale, mean_unit, sd_unit in POLICY_METRICS:
            curves, dashed = {}, []
            for (label, color), runs in groups.items():
                mean, sd = stats[label][unit], stats[label][f"{unit} SD"]
                if view == "cumulative" and name == "cost":
                    line_label = f"{label} (${mean * QUESTIONS / 100:.3f} ± ${sd * QUESTIONS / 100:.3f})"
                else:
                    line_label = f"{label} ({mean:{fmt}}{mean_unit} ± {sd:{fmt}}{sd_unit})"
                curves[line_label, color] = [policy_curve(run[metric], metric, scale, gallery.window, view) for run in runs]
                if (label, color) in fixed:
                    dashed.append(line_label)
            shaded = "across orders" if view == "cumulative" else "across orders for routers"
            caption = (f"{scope} Legends show full-run means or totals with sample SD. "
                       f"Shading shows ±1 SD {shaded}. Dashed lines show fixed models. {warmup}")
            if name in ("cost", "reward"):
                caption += " LLM scoring charges are included. " + ORIGINAL_SCOPE
            if name == "response_time":
                caption += (" Timing covers the answering call. The two live ablations use client wall time. "
                            "Historical logs use provider timestamps when available and client wall time otherwise.")
            title, ylabel = (CUMULATIVE_LABELS[name] if view == "cumulative"
                             else (heading, f"{unit}, rolling {gallery.window} questions"))
            save_order_curves(gallery, folder, f"{view}_{name}", title, ylabel, curves, warm_start, caption,
                              dashed_labels=dashed, ylim=limits[view, name], shade_fixed=view == "cumulative")

    table = pd.DataFrame.from_dict(stats, orient="index").rename_axis("Policy")
    for suffix in ("", " SD"):
        table[f"Tracked cost per run (USD){suffix}"] = table[f"Cost per question (USD cents){suffix}"] * QUESTIONS / 100
    table.to_csv(gallery.output / folder / "means.csv")
    display = table[["Orders"]].copy()
    for unit, fmt, mean_unit, sd_unit in (("Accuracy (%)", ".2f", "%", " pp"),
                                         ("Reward per question", ".3f", "", ""),
                                         ("Tracked cost per run (USD)", ".3f", "", ""),
                                         ("Answering time (seconds)", ".2f", "", "")):
        display[unit] = [f"{mean:{fmt}}{mean_unit} ± {sd:{fmt}}{sd_unit}"
                         for mean, sd in zip(table[unit], table[f"{unit} SD"])]
    intro = (f"The routers use a {warm_start}-question warm-up. {scope} "
             "The fixed models use saved live answers for the same question IDs. The table and legends show "
             f"full-run mean ± sample SD across orders. {ORIGINAL_SCOPE} The LLM scorer’s tracked cost includes answering and scoring. "
             "Cumulative plots show running averages for accuracy, reward, and answering time and the running total for cost. "
             "The response-time chart covers the answering call. Timing methods are described under the chart. "
             f"{other_view}")
    write_report(gallery, folder, "Three routers and three fixed-model baselines", intro,
                 display.to_html(), {"means.csv": "Full-run means and standard deviations CSV"})


def save_warm_start_report(gallery, study, sources):
    replay_root = study / "context_ablations/warm_start_comparison"
    if not replay_root.is_dir():
        return False
    folder = "warm_start"
    sizes = (3, 30)
    paths = [replay_root / f"all_orders_{size}warm_all_comparison.csv" for size in sizes]
    tables = [pd.read_csv(path).replace({"context": {"blended": "original"}}) for path in paths]
    orders = sorted(tables[0].order.unique())
    if not orders:
        raise ValueError("No saved warm-up replay orders")
    order_label = ", ".join(map(str, orders))
    expected = {(order, mode) for order in orders for mode in CONDITIONS}
    for size, path, table in zip(sizes, paths, tables):
        if (len(table) != len(expected) or set(zip(table.order, table.context)) != expected
                or not table.questions.eq(QUESTIONS).all() or not table.warm_start.eq(size).all()
                or not table.new_api_cost_usd.eq(0).all()):
            raise ValueError(f"Incomplete, mismatched, or billed warm-up replay: {path}")
        sources[f"replay/{size}/summary"] = {"path": path.relative_to(study).as_posix(), "sha256": sha256(path)}
        lines = {style: [] for style in CONDITIONS.values()}
        totals = {style: [] for style in CONDITIONS.values()}
        for mode, style in CONDITIONS.items():
            context = "blended" if mode == "original" else mode
            ending = "replay_cached" if mode == "llm" else "replay"
            for order in orders:
                row = table.loc[table.order.eq(order) & table.context.eq(mode)].iloc[0]
                path = replay_root / f"run{order}_{size}warm_{context}_{ending}/results.csv"
                frame = pd.read_csv(path)
                protocol = json.loads(path.with_name("protocol.json").read_text(encoding="utf-8"))
                if (len(frame) != QUESTIONS or not frame.answer_source.eq("replay").all()
                        or len(protocol["warm_start_arms"]) != size or not frame.new_api_cost_usd.eq(0).all()
                        or not np.isclose(frame.total_tracked_cost_usd.sum(), row.total_tracked_cost_usd)):
                    raise ValueError(f"Replay data differ from the reported warm-up or cost: {path}")
                lines[style].append(100 * rolling(frame.total_tracked_cost_usd, gallery.window))
                totals[style].append(frame.total_tracked_cost_usd.cumsum())
                sources[f"replay/{size}/{mode}/{order}"] = {"path": path.relative_to(study).as_posix(), "sha256": sha256(path)}
        note = (f"Offline replay on shared orders {order_label}. Bands show one sample SD across orders. Gray marks the warm-up. "
                "The LLM line includes the recorded scorer cost. " + ORIGINAL_SCOPE)
        save_order_curves(gallery, folder, f"cumulative_cost_{size}warm", f"Cumulative cost with {size} warm-up questions",
                          "Total tracked cost so far (USD)", totals, size, note)
        save_order_curves(gallery, folder, f"rolling_cost_{size}warm", f"Tracked cost with {size} warm-up questions (replay)",
                          f"Mean cost in USD cents ({gallery.window}-question window)", lines, size, note)

    per_run = pd.concat(tables, ignore_index=True)
    per_run.to_csv(gallery.output / folder / "per_order.csv", index=False)
    costs = ["total_answering_cost_usd", "total_predictor_cost_usd", "total_tracked_cost_usd"]
    mean = per_run.groupby(["context", "warm_start"], sort=False)[[*costs, "accuracy", "mean_reward"]].mean()
    fig, ax = chart()
    x = np.arange(len(CONDITIONS))
    for offset, size in zip((-.16, .16), sizes):
        data = mean.xs(size, level="warm_start").reindex(CONDITIONS)
        answering, scoring, total = (data[column] for column in costs)
        ax.bar(x + offset, answering, width=.29, color="#3b82f6", label="Answering" if size == 3 else "_nolegend_")
        ax.bar(x + offset, scoring, bottom=answering, width=.29, color="#b45309",
               label="LLM scoring" if size == 3 else "_nolegend_")
        for index, (xpos, value) in enumerate(zip(x + offset, total)):
            offset_px = -8 if size == 3 else 8
            ax.annotate(f"{size} warm\n${value:.3f}", (xpos, value), xytext=(offset_px, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=9, color=CONDITIONS[data.index[index]][1])
    title = "Tracked cost with 3 vs 30 warm-up questions"
    ax.set(title=title, ylabel="Mean tracked cost per run (USD)")
    ax.set_xticks(x, [label for label, _ in CONDITIONS.values()])
    ax.margins(y=.19)
    ax.legend(loc="upper left")
    gallery.save(fig, folder, "total_cost_by_warm_up", title,
                 f"Offline replay averages across orders {order_label}. Every policy reuses the same saved answer for each question and model. "
                 "The LLM bars include recorded scoring charges. " + ORIGINAL_SCOPE)

    table = mean.rename(columns={**dict(zip(costs, ("Answering (USD)", "LLM scoring (USD)", "Tracked total (USD)"))),
                                 "accuracy": "Accuracy (%)", "mean_reward": "Mean reward"}).reset_index()
    table["Accuracy (%)"] *= 100
    table.loc[table.context.eq("original"), "LLM scoring (USD)"] = np.nan
    table["context"] = table.context.map({mode: label for mode, (label, _) in CONDITIONS.items()})
    table = table.rename(columns={"context": "Condition", "warm_start": "Warm-up questions"})
    intro = (f"All six configurations use offline replay on shared orders {order_label}. Each uses the same saved answer outcomes per model "
             "and question, plus its predictor’s saved scores. The LLM scorer incurs its recorded token cost in the replay reward. "
             "The live ablations are reported in their own galleries.")
    write_report(gallery, folder, "Cost by warm-up length", intro,
                 table.to_html(index=False, na_rep="Unrecorded", float_format=lambda v: f"{v:.4f}"),
                 {"per_order.csv": "Per-order replay results"})
    return True
