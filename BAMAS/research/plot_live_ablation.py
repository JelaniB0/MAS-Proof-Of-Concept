"""Compare the live LinUCB ablations across saved question orders."""

import html
import json

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from .evaluate_baselines import save_json, sha256
from .plot_results import DIFFICULTY, POOL_COLORS, PRICES, Gallery, chart, configure_style, rolling, validate_frame


CONDITIONS = {
    "original": ("Original blended predictor", "#2563eb"),
    "llm": ("LLM difficulty scorer", "#b45309"),
    "none": ("No predictor", "#0f766e"),
}
ORIGINAL_FILES = {
    1: "run1_original_order/gsm8k_conditionB_updatedReward_{warm_start}warmstart.csv",
    2: "run2_random_order_2/run_2_linucb_{warm_start}warm.csv",
    3: "run3_random_order_3/run_3_linucb_{warm_start}warm.csv",
    4: "run_4_random_order_4/run_4_linucb_{warm_start}warm.csv",
    5: "run5_random_order_5/run_5_linucb_{warm_start}warm.csv",
}
ARMS = ("GPT-5 Nano", "GPT-4.1 Mini", "GPT-5.1")
QUESTIONS = 2216
ORIGINAL_SCOPE = "The original logs include answering cost only. Original predictor cost, tokens, and timing were unrecorded."
ORDER_SCOPE = "Each order reuses the same 2,216 GSM8K questions. Sample SD describes variation across order runs."
GALLERY_STYLE = (
    'body{font:16px/1.55 system-ui;color:#0f172a;background:#f1f5f9;margin:0}main{max-width:1000px;margin:auto;padding:24px}'
    'section,.panel{background:white;padding:18px 24px;margin:18px 0;border:1px solid #dbe4ee;border-radius:10px}'
    'table{border-collapse:collapse;width:100%}th,td{padding:7px 12px;text-align:left;border-bottom:1px solid #dbe4ee}'
    'img{width:100%;display:block}a{color:#1d4ed8}.scroll{overflow-x:auto}'
)


def live_gallery_name(warm_start):
    return "live_ablation_3warm" if warm_start == 3 else "live_ablation"


def live_results_dir(study, warm_start):
    return study / "remote_live" / ("results-live-3warm" if warm_start == 3 else "results-live")


def live_frame(path, condition, order, warm_start):
    frame = pd.read_csv(path)
    summary = json.loads(path.with_name("summary.json").read_text(encoding="utf-8"))
    if (not summary["complete"] or summary["completed"] != QUESTIONS or summary["warm_start"] != warm_start
            or summary["question_order"] != f"Run {order}" or summary["context"] != condition
            or set(frame.answer_source) != {"live"} or set(frame.context) != {condition}
            or not np.array_equal(frame.position, np.arange(1, QUESTIONS + 1))):
        raise ValueError(f"Incomplete or mismatched live results: {path}")
    if not frame.selected_arm.isin(range(3)).all():
        raise ValueError(f"Invalid model arm: {path}")
    if not np.isfinite(frame.answering_seconds).all() or frame.answering_seconds.lt(0).any():
        raise ValueError(f"Invalid answering time: {path}")
    rates = PRICES[frame.selected_arm.to_numpy(dtype=int)]
    usage = frame[["answering_input_tokens", "answering_output_tokens"]].to_numpy()
    if (not np.allclose(frame.answering_cost_usd, (usage * rates).sum(axis=1) / 1e6, atol=1e-12)
            or not np.allclose(frame.total_tracked_cost_usd, frame.answering_cost_usd + frame.predictor_cost_usd)
            or not np.allclose(frame.total_tracked_cost_usd.sum(), summary["total_tracked_cost_usd"])
            or not np.isclose(frame.correctness.mean(), summary["accuracy"])
            or not np.isclose(frame.reward.mean(), summary["mean_reward"])):
        raise ValueError(f"Live CSV does not reconcile with the usage or summary: {path}")
    frame["answering_tokens"] = usage.sum(axis=1)
    frame["predictor_tokens"] = frame.predictor_input_tokens + frame.predictor_output_tokens
    if condition == "none" and (frame.predictor_tokens.ne(0).any() or frame.predictor_cost_usd.ne(0).any()):
        raise ValueError(f"Unexpected predictor usage in the control: {path}")
    if condition == "llm" and not frame[DIFFICULTY].dropna().apply(lambda x: x.between(0, 1).all()).all():
        raise ValueError(f"Invalid difficulty scores: {path}")
    return frame


def original_frame(path):
    frame = pd.read_csv(path)
    validate_frame(frame, path.name)
    frame = frame.rename(columns={"cost": "answering_cost_usd", "latency": "answering_seconds"})
    frame["answering_tokens"] = frame.input_tokens + frame.output_tokens
    frame["total_tracked_cost_usd"] = frame.answering_cost_usd
    for metric in ("predictor_cost_usd", "predictor_tokens", "predictor_seconds", "combined_seconds", "loop_wall_seconds"):
        frame[metric] = np.nan
    return frame


def load_runs(study, warm_start=30):
    frames, sources = {}, {}
    live = live_results_dir(study, warm_start)
    expected_warm_counts = dict.fromkeys(range(len(ARMS)), warm_start // len(ARMS))
    for order, original in ORIGINAL_FILES.items():
        ids = (np.arange(1, QUESTIONS + 1) if order == 1 else
               pd.read_csv(study / f"randomized_orders/question_order_run_{order}.csv").question_id.to_numpy())
        if not np.array_equal(np.sort(ids), np.arange(1, QUESTIONS + 1)):
            raise ValueError(f"Invalid IDs for order {order}")
        files = {"original": study / "randomized_runs" / original.format(warm_start=warm_start),
                 **{mode: live / f"run{order}_{warm_start}warm_{mode}_live/results.csv" for mode in ("llm", "none")}}
        for mode, path in files.items():
            if mode == "original" and order == 5 and not path.is_file():
                continue
            frame = original_frame(path) if mode == "original" else live_frame(path, mode, order, warm_start)
            if (not np.array_equal(frame.question_id, ids) or not frame.correctness.isin([0, 1]).all()
                    or not frame.budget.eq(.001).all() or not frame.cost_weight.eq(1).all()
                    or not np.array_equal(frame.selection_phase.eq("warm_start"), np.arange(QUESTIONS) < warm_start)
                    or frame.selected_arm.iloc[:warm_start].value_counts().to_dict() != expected_warm_counts):
                raise ValueError(f"Question order, warm start or reward settings differ: {path}")
            expected = frame.correctness - frame.total_tracked_cost_usd / frame.budget
            if not np.allclose(frame.reward, expected, atol=1e-10):
                raise ValueError(f"Unreconciled reward: {path}")
            frames[mode, order] = frame
            sources[f"{mode}/{order}"] = {"path": path.relative_to(study).as_posix(), "sha256": sha256(path)}
        warm_schedules = {tuple(frames[mode, order].selected_arm.iloc[:warm_start])
                          for mode in files if (mode, order) in frames}
        if len(warm_schedules) != 1:
            raise ValueError(f"Mismatched warm-start assignments for order {order}")
    return frames, sources


def summarize(frames, warm_start):
    rows, paired = [], []
    costs = ("answering_cost_usd", "predictor_cost_usd", "total_tracked_cost_usd")
    timings = ("answering_seconds", "predictor_seconds", "combined_seconds", "loop_wall_seconds")
    for (mode, order), frame in frames.items():
        adaptive = frame.iloc[warm_start:]
        rows.append({"condition": mode, "order": order, "warm_start": warm_start, "questions": len(frame),
                     "accuracy_pct": 100 * frame.correctness.mean(), "mean_reward": frame.reward.mean(),
                     "mean_answering_only_reward": (frame.correctness - frame.answering_cost_usd / frame.budget).mean(),
                     **{f"total_{field}": frame[field].sum(min_count=1) for field in costs[:2]},
                     "total_tracked_cost_usd": frame[costs[2]].sum(),
                     **{f"total_{field}": frame[field].sum(min_count=1) for field in ("answering_tokens", "predictor_tokens")},
                     "total_tracked_tokens": (frame.answering_tokens + frame.predictor_tokens.fillna(0)).sum(),
                     **{f"mean_{field}": frame[field].mean() for field in timings},
                     **{f"adaptive_arm_{arm}_pct": 100 * adaptive.selected_arm.eq(arm).mean() for arm in range(3)}})
        if mode == "none":
            continue
        control = frames["none", order]
        changed = frame.selected_arm.ne(control.selected_arm)
        for label, mask in (("same answering model", ~changed), ("different answering model", changed)):
            a, b = frame.loc[mask, "correctness"], control.loc[mask, "correctness"]
            paired.append({"condition": mode, "order": order, "assignment": label, "questions": len(a),
                           "both_correct": int((a & b).sum()), "condition_only_correct": int(((a == 1) & (b == 0)).sum()),
                           "control_only_correct": int(((b == 1) & (a == 0)).sum()), "both_wrong": int(((a == 0) & (b == 0)).sum())})
    return pd.DataFrame(rows), pd.DataFrame(paired)


def order_statistics(per_run, matched):
    stats = []
    scopes = {"available_orders": per_run, "matched_orders": per_run.loc[per_run.order.isin(matched)]}
    for scope, table in scopes.items():
        for mode, runs in table.groupby("condition", sort=False):
            for metric in table.columns.difference(["condition", "order", "warm_start", "questions"], sort=False):
                values = runs[metric].dropna()
                stats.append({"scope": scope, "condition": mode, "metric": metric, "n_orders": len(values),
                              "mean": values.mean(), "sample_variance": values.var(), "sample_std": values.std()})
    return pd.DataFrame(stats)


def cumulative(values, metric):
    if metric == "total_tracked_cost_usd":
        return values.cumsum()
    return values.expanding().mean()


def save_order_curves(gallery, folder, name, title, ylabel, series, warm_start, caption, percentage=False,
                      zero_line=False, dashed_labels=(), ylim=None, shade_fixed=False):
    fig, ax = chart()
    if zero_line:
        ax.axhline(0, color="#64748b", linestyle=":", linewidth=1.2)
    for (label, color), curves in series.items():
        values = pd.concat(curves, axis=1)
        positions = np.arange(1, len(values) + 1)
        center = values.mean(axis=1)
        linestyle = "--" if label in dashed_labels else "-"
        ax.plot(positions, center, color=color, label=label, linestyle=linestyle)
        if label not in dashed_labels or shade_fixed:
            spread = values.std(axis=1)
            ax.fill_between(positions, center - spread, center + spread, color=color,
                            alpha=.05 if label in dashed_labels else .12)
    ax.axvspan(.5, warm_start + .5, color="#94a3b8", alpha=.22)
    ax.set(title=title, xlabel="Position in the assigned question order", ylabel=ylabel)
    ax.set_xlim(1, len(values))
    if percentage:
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    if ylim is not None:
        ax.set_ylim(ylim)
    if len(series) > 4:
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.14), ncol=2)
    else:
        ax.legend()
    gallery.save(fig, folder, name, title, caption)


def save_figures(gallery, per_run, frames, matched, warm_start):
    matched_label = ", ".join(map(str, matched))
    adaptive_calls = QUESTIONS - warm_start
    by_order = per_run.set_index(["condition", "order"])
    for metric, title, ylabel in (("accuracy_pct", "Accuracy across question orders", "Accuracy"),
                                  ("mean_reward", "Mean reward across question orders", "Mean reward per question")):
        fig, ax = chart()
        order_values = per_run.pivot(index="order", columns="condition", values=metric).reindex(columns=CONDITIONS)
        for _, values in order_values.iterrows():
            ax.plot(range(len(CONDITIONS)), values, color="#94a3b8", linewidth=1.2, alpha=.65)
        for x, (mode, (_, color)) in enumerate(CONDITIONS.items()):
            relevant = order_values.loc[matched, mode]
            ax.scatter(np.full(len(relevant), x), relevant, color=color, s=36, zorder=3)
            extra = order_values.loc[~order_values.index.isin(matched), mode].dropna()
            ax.scatter(np.full(len(extra), x), extra, facecolors="white", edgecolors=color, s=45, zorder=3)
            ax.errorbar(x + .13, relevant.mean(), yerr=relevant.std(), color=color, marker="D", capsize=5, zorder=4)
        ax.set(title=title, ylabel=ylabel, xlim=(-.35, 2.43))
        ax.set_xticks(range(len(CONDITIONS)), [label for label, _ in CONDITIONS.values()])
        if metric == "accuracy_pct":
            ax.yaxis.set_major_formatter(PercentFormatter(100))
        metric_note = " The recorded original reward charges answering cost only." if metric == "mean_reward" else ""
        gallery.save(fig, "figures", metric, title,
                     f"Lines connect the same order. Diamonds show mean ± one sample SD for shared orders {matched_label}. "
                     f"Open circles mark additional live orders.{metric_note}\n{ORDER_SCOPE}")

    fig, ax = chart()
    for mode, (label, color) in CONDITIONS.items():
        group = per_run.loc[per_run.condition.eq(mode)]
        ax.scatter(group.total_tracked_cost_usd, group.accuracy_pct, color=color, label=label, s=70)
        if mode in ("original", "llm"):
            low = group.loc[group.accuracy_pct.idxmin()]
            ax.annotate(f"Order {low.order}", (low.total_tracked_cost_usd, low.accuracy_pct), xytext=(9, 0),
                        textcoords="offset points", va="center", color=color)
    title = "Accuracy versus tracked cost"
    ax.set(title=title, xlabel="Tracked cost per run (USD)", ylabel="Accuracy")
    ax.margins(x=.16, y=.15)
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.legend()
    gallery.save(fig, "figures", "cost_accuracy", title,
                 "Every dot is one complete order. Live LLM costs include answering and scoring. " + ORIGINAL_SCOPE)

    fig, ax = chart()
    orders = sorted(per_run.order.unique())
    control = by_order.loc["none"].loc[orders]
    llm = by_order.loc["llm"].loc[orders]
    answering_delta = llm.mean_answering_only_reward - control.mean_reward
    scorer_delta = llm.mean_reward - llm.mean_answering_only_reward
    ax.bar(np.array(orders) - .17, answering_delta, width=.34, label="Answering outcomes and cost", color="#64748b")
    ax.bar(np.array(orders) + .17, scorer_delta, width=.34, label="Scorer cost penalty", color="#b45309")
    ax.scatter(orders, llm.mean_reward - control.mean_reward, color="#0f172a", marker="D", label="Total reward difference", zorder=4)
    ax.axhline(0, color="#64748b", linewidth=1)
    ax.set(xticks=orders, xlabel="Question order", ylabel="Mean reward difference (LLM − control)",
           title="What drove the LLM scorer’s reward gap?")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncol=3)
    gallery.save(fig, "figures", "reward_gap", ax.get_title(),
                 "For each order, the two bars add to the diamond. Answering outcomes include correctness and answering cost. "
                 "The scorer penalty is the additional API cost divided by the reward budget.")

    fig, ax = chart()
    for x, (mode, (label, _)) in enumerate(CONDITIONS.items()):
        group = by_order.loc[mode].loc[matched]
        bottom = 0
        for arm, (model, color) in enumerate(zip(ARMS, POOL_COLORS)):
            share = group[f"adaptive_arm_{arm}_pct"].mean()
            ax.bar(x, share, bottom=bottom, color=color, width=.55, label=model if x == 0 else "_nolegend_")
            if share >= 8:
                ax.text(x, bottom + share / 2, f"{share:.1f}%", color="white", ha="center", va="center", weight="bold")
            bottom += share
    title = "Which model did LinUCB pick after warm-up?"
    ax.set(title=title, ylabel="Adaptive calls", ylim=(0, 100))
    ax.set_xticks(range(len(CONDITIONS)), [label for label, _ in CONDITIONS.values()])
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncol=3)
    gallery.save(fig, "figures", "adaptive_model_share", title,
                 f"Mean selection share on shared orders {matched_label}, with {adaptive_calls:,} adaptive choices per condition and order. "
                 f"The {warm_start} forced warm-up choices are excluded.")

    fig, ax = chart()
    nano = (per_run.pivot(index="condition", columns="order", values="adaptive_arm_0_pct")
            .reindex(index=CONDITIONS, columns=orders))
    heatmap = ax.imshow(nano.to_numpy(), cmap="Blues", aspect="auto", vmin=0)
    for y, (_, values) in enumerate(nano.iterrows()):
        for x, share in enumerate(values):
            text = "Unavailable"
            if pd.notna(share):
                calls = round(share * adaptive_calls / 100)
                text = f"{share:.2f}%\n{calls:,} {'call' if calls == 1 else 'calls'}"
            ink = "white" if share > heatmap.norm.vmax * .6 else "#0f172a"
            ax.text(x, y, text, ha="center", va="center", color=ink)
    ax.grid(False)
    ax.set_xticks(range(len(orders)), [f"Order {order}" for order in orders])
    ax.set_yticks(range(len(CONDITIONS)), [label for label, _ in CONDITIONS.values()])
    ax.set_title("GPT-5 Nano selections by question order")
    fig.colorbar(heatmap, ax=ax, format=PercentFormatter(100), label="Share of adaptive calls")
    gallery.save(fig, "figures", "nano_routing_by_order", ax.get_title(),
                 f"Each cell shows the fraction and count of {adaptive_calls:,} adaptive calls assigned to GPT-5 Nano. "
                 f"The {warm_start} forced warm-up choices are excluded.")

    note = (f"Curves average shared orders {matched_label}. Bands show one sample SD across orders. "
            f"Gray marks the warm-up. {ORIGINAL_SCOPE}")
    reward = {label: [rolling(frames[mode, order].reward, gallery.window) for order in matched]
              for mode, label in CONDITIONS.items()}
    save_order_curves(gallery, "figures", "rolling_reward", "How reward evolved during routing",
                      f"Mean reward ({gallery.window}-question window)", reward, warm_start, note)
    accuracy = {style: [100 * rolling(frames[mode, order].correctness, gallery.window) for order in matched]
                for mode, style in CONDITIONS.items()}
    save_order_curves(gallery, "figures", "rolling_accuracy", "How accuracy evolved during routing",
                      f"Accuracy (%) over the last {gallery.window} questions", accuracy, warm_start,
                      f"Curves average recent answer correctness on shared orders {matched_label}. "
                      f"Bands show one sample SD across orders. Gray marks the {warm_start} warm-up questions.")
    for metric, name, title, ylabel, scale in (
        ("correctness", "accuracy", "Cumulative answer accuracy", "Accuracy so far (%)", 100),
        ("reward", "reward", "Cumulative mean reward", "Mean reward per question so far", 1),
        ("total_tracked_cost_usd", "cost", "Cumulative tracked cost", "Total tracked cost so far (USD)", 1),
        ("answering_seconds", "response_time", "Cumulative mean answering time", "Mean answering time so far (s)", 1),
    ):
        series = {label: [scale * cumulative(frames[mode, order][metric], metric) for order in matched]
                  for mode, label in CONDITIONS.items()}
        caption = note if name in ("cost", "reward") else (
            f"Curves average shared orders {matched_label}. Bands show one sample SD across orders. "
            "Gray marks the warm-up.")
        if name == "response_time":
            caption += " Timing covers answering calls. Historical logs and recent live runs use different timing methods."
        save_order_curves(gallery, "figures", f"cumulative_{name}", title, ylabel,
                          series, warm_start, caption, ylim=(0, 100) if name == "accuracy" else None)
    costs = {label: [100 * rolling(frames[mode, order].total_tracked_cost_usd, gallery.window) for order in matched]
             for mode, label in CONDITIONS.items()}
    save_order_curves(gallery, "figures", "rolling_cost", "How tracked cost evolved during routing",
                      f"Mean cost in USD cents ({gallery.window}-question window)", costs, warm_start, note)


def figure_cards(gallery, folder, relative_prefix=""):
    cards = []
    for item in gallery.figures:
        if item["folder"] != folder:
            continue
        figure = f"{relative_prefix}{item['name']}"
        title, caption = html.escape(item["title"]), html.escape(item["caption"])
        cards.append(f'<section><h2>{title}</h2><a href="{figure}.png"><img src="{figure}.png" '
                     f'alt="{title}" loading="lazy"></a><p>{caption}</p><a href="{figure}.svg">Editable SVG</a></section>')
    return "".join(cards)


def report_header(title):
    heading = html.escape(title)
    return ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            f'<title>{heading}</title><style>{GALLERY_STYLE}</style><main><h1>{heading}</h1>')


def write_index(gallery, stats, matched, replays, warm_start, linked_galleries=False):
    metrics = {"accuracy_pct": "Accuracy (%)", "mean_reward": "Reward per question",
               "total_tracked_cost_usd": "Tracked cost per run (USD)", "mean_combined_seconds": "Mean answering + predictor time (s)"}
    rows = []
    available = stats.loc[stats.scope.eq("available_orders")].set_index(["condition", "metric"])
    for mode, (label, _) in CONDITIONS.items():
        for metric, name in metrics.items():
            item = available.loc[mode, metric]
            if item.n_orders:
                rows.append(f"<tr><td>{label}</td><td>{name}</td><td>{item.n_orders}</td><td>{item['mean']:.4f}</td>"
                            f"<td>{item.sample_variance:.6g}</td><td>{item.sample_std:.4f}</td></tr>")
    report_links = ('<a href="all_policies/index.html">Cumulative comparisons of all six policies</a> · '
                    '<a href="none_baselines/index.html">No predictor vs fixed baselines</a> · '
                    '<a href="llm_baselines/index.html">LLM scorer vs fixed baselines</a>')
    sibling = live_gallery_name(30 if warm_start == 3 else 3)
    if linked_galleries or (gallery.output.parent / sibling / "index.html").is_file():
        report_links += f' · <a href="../{sibling}/index.html">Other warm-up length</a>'
    comparison = "live_warm_start_comparison"
    if linked_galleries or (gallery.output.parent / comparison / "index.html").is_file():
        report_links += f' · <a href="../{comparison}/index.html">Live warm-up comparison</a>'
    if replays:
        report_links += ' · <a href="warm_start/index.html">3 vs 30 warm-up cost comparison (replay)</a>'
    page = (report_header(f"Live LinUCB difficulty ablation with {warm_start} warm-up questions") + f'<p>{report_links}</p>'
            f'<p>{ORDER_SCOPE} All routers use the same reward weight and {warm_start}-question warm-up. '
            f'The three-way comparison uses shared orders {", ".join(map(str, matched))}.</p><p>{ORIGINAL_SCOPE}</p>'
            '<div class="panel scroll"><h2>Statistics across available orders</h2>'
            '<table><thead><tr><th>Condition</th><th>Metric</th><th>Orders</th><th>Mean</th><th>Sample variance</th>'
            '<th>Sample SD</th></tr></thead><tbody>' + "".join(rows) + '</tbody></table>'
            '<p><a href="data/per_run.csv">Per-run metrics</a> · <a href="data/order_statistics.csv">All statistics and matched-order statistics</a> · '
            '<a href="data/paired_outcomes.csv">Paired outcomes by model agreement</a> · <a href="manifest.json">Source hashes</a></p></div>'
            + figure_cards(gallery, "figures", "figures/") + '</main></html>')
    (gallery.output / "index.html").write_text(page, encoding="utf-8")


def build_live_visuals(study, output, window, warm_start=30, linked_galleries=False):
    from .plot_ablation_reports import (
        save_all_policy_report, save_baseline_reports, save_routing_diagnostics, save_warm_start_report,
        shared_policy_limits,
    )

    configure_style()
    frames, sources = load_runs(study, warm_start)
    matched = sorted(order for mode, order in frames if mode == "original")
    per_run, paired = summarize(frames, warm_start)
    stats = order_statistics(per_run, matched)
    data = output / "data"
    data.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(data / "per_run.csv", index=False)
    paired.to_csv(data / "paired_outcomes.csv", index=False)
    stats.to_csv(data / "order_statistics.csv", index=False)
    gallery = Gallery(output, QUESTIONS, window, figure_tag=f"Live routing | {warm_start}-question warm-up")
    save_figures(gallery, per_run, frames, matched, warm_start)
    baselines = save_baseline_reports(gallery, study, frames, sources, warm_start)
    limits = shared_policy_limits(study, frames, baselines, window, warm_start)
    save_all_policy_report(gallery, frames, baselines, matched, warm_start, limits)
    save_routing_diagnostics(gallery, frames, baselines, matched, warm_start)
    replay_gallery = Gallery(output, QUESTIONS, window, figure_tag="Offline replay | Saved responses")
    replays = warm_start == 30 and save_warm_start_report(replay_gallery, study, sources)
    gallery.figures.extend(replay_gallery.figures)
    write_index(gallery, stats, matched, replays, warm_start, linked_galleries)
    save_json(output / "manifest.json", {"questions_per_order": QUESTIONS, "warm_start": warm_start,
              "matched_orders": matched, "rolling_window": window, "sources": sources, "figures": gallery.figures})
    print(f"Exported {len(gallery.figures)} figures for {len(frames)} completed runs to {output}")
