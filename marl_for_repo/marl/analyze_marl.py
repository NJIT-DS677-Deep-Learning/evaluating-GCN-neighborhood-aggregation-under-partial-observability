#!/usr/bin/env python3
"""Summarise the DS 677 MARL runs (VMAS Navigation, 3 agents, IPPO): tables, tests and figures.

    python analyze_marl.py <results dir> <output dir>

<results dir> holds one folder per run, <model>_r<radius>_s<seed>/results.json, as written by run_comm.py.
Every number is a mean over training seeds of a per-seed value; ± is the standard error across seeds.
Per-seed values come from 1,000 evaluation episodes with deterministic actions and the same start states.
"""
import glob
import json
import os
import sys

import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MODELS = ["mlp", "nbr_mlp", "gcn", "gcn_plain"]
LABEL = {"mlp": "MLP, own observation only", "nbr_mlp": "Neighbourhood MLP",
         "gcn": "GCN (residual)", "gcn_plain": "GCN (plain K&W)"}
SHORT = {"mlp": "MLP, no comm.", "nbr_mlp": "Neighbourhood MLP", "gcn": "GCN (residual)", "gcn_plain": "GCN (plain)"}
COLOR = {"gcn": "#257de0", "nbr_mlp": "#f47230", "mlp": "#00b894", "gcn_plain": "#f2a600"}  # palette slots 1-4
MARKER = {"gcn": "o", "nbr_mlp": "s", "mlp": "^", "gcn_plain": "D"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def load(root):
    runs = {m: {} for m in MODELS}
    for f in sorted(glob.glob(os.path.join(root, "*", "results.json"))):
        d = json.load(open(f))
        runs[d["args"]["model"]][d["args"]["seed"]] = d
    return {m: r for m, r in runs.items() if r}


def ms(x):
    x = np.asarray(x, dtype=float)
    return x.mean(), (x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan"))


def fmt(x, nd=3):
    m, s = ms(x)
    return f"{m:.{nd}f} ± {s:.{nd}f}"


def sweep_vals(run, key):
    return {s["drop_prob"]: s[key] for s in run["sweep"]}


def per_seed(runs, model, p, key):
    return [sweep_vals(r, key)[p] for r in runs[model].values()]


def welch(a, b):
    t, pv = stats.ttest_ind(a, b, equal_var=False)
    return t, pv


def tables(runs):
    out = []
    out.append("Table 1. Final policies with every link intact (p = 0)")
    out.append("| Actor | Seeds | Actor params | Return | Success (%) | Steps to finish | Collision steps per agent |")
    out.append("|---|---|---|---|---|---|---|")
    for m in runs:
        r0 = next(iter(runs[m].values()))
        succ = [100 * v for v in per_seed(runs, m, 0.0, "success_rate")]
        out.append(f"| {LABEL[m]} | {len(runs[m])} | {r0['actor_params']:,} | {fmt(per_seed(runs, m, 0.0, 'return_mean'))} "
                   f"| {fmt(succ, 1)} | {fmt(per_seed(runs, m, 0.0, 'episode_steps_mean'), 1)} "
                   f"| {fmt(per_seed(runs, m, 0.0, 'collision_steps_per_agent'))} |")
    out.append("")
    out.append("Table 2. Links dropped at test time with probability p (same policies, same start states)")
    out.append("| Actor | p | Return | Change vs p = 0 | Success (%) | Collision steps per agent |")
    out.append("|---|---|---|---|---|---|")
    for m in [m for m in ("nbr_mlp", "gcn", "gcn_plain") if m in runs]:
        for p in sorted(sweep_vals(next(iter(runs[m].values())), "return_mean")):
            succ = [100 * v for v in per_seed(runs, m, p, "success_rate")]
            out.append(f"| {SHORT[m]} | {p:g} | {fmt(per_seed(runs, m, p, 'return_mean'))} "
                       f"| {fmt(per_seed(runs, m, p, 'return_delta_vs_p0'))} | {fmt(succ, 1)} "
                       f"| {fmt(per_seed(runs, m, p, 'collision_steps_per_agent'))} |")
    out.append("")
    out.append("Table 3. Welch t-tests across training seeds (two-sided)")
    out.append("| Comparison | Difference | t | p-value |")
    out.append("|---|---|---|---|")
    comps = [("nbr_mlp", "mlp", 0.0, "return_mean", "Return at p = 0"),
             ("gcn", "mlp", 0.0, "return_mean", "Return at p = 0"),
             ("gcn", "nbr_mlp", 0.0, "return_mean", "Return at p = 0"),
             ("nbr_mlp", "mlp", 0.0, "collision_steps_per_agent", "Collisions at p = 0"),
             ("gcn", "mlp", 0.0, "collision_steps_per_agent", "Collisions at p = 0"),
             ("gcn", "nbr_mlp", 1.0, "return_delta_vs_p0", "Return change from p = 0 to p = 1"),
             ("gcn", "mlp", 1.0, "return_mean", "Return, GCN at p = 1 vs MLP"),
             ("nbr_mlp", "mlp", 1.0, "return_mean", "Return, neighbourhood MLP at p = 1 vs MLP")]
    for a, b, p, key, name in comps:
        if a not in runs or b not in runs:
            continue
        xa = per_seed(runs, a, p, key)
        xb = per_seed(runs, b, 0.0 if b == "mlp" else p, key)
        t, pv = welch(xa, xb)
        out.append(f"| {name}: {SHORT[a]} − {SHORT[b]} | {np.mean(xa) - np.mean(xb):+.3f} | {t:.1f} | {pv:.1g} |")
    return "\n".join(out)


def curve_matrix(runs, m):
    curves = [np.array(r["eval_curve_frames_return"], dtype=float) for r in runs[m].values()]
    frames = curves[0][:, 0]
    assert all(np.array_equal(c[:, 0], frames) for c in curves), "eval frames differ across seeds"
    return frames, np.stack([c[:, 1] for c in curves])


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
        ax.spines[s].set_linewidth(1)
    ax.tick_params(colors=TEXT2, labelsize=8, length=0, pad=4)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)


def fig_learning(runs, path):
    fig, ax = plt.subplots(figsize=(6.5, 3.1))
    style(ax)
    for m in runs:
        frames, y = curve_matrix(runs, m)
        mean = y.mean(0)
        se = y.std(0, ddof=1) / np.sqrt(len(y))
        x = frames / 1e6
        ax.fill_between(x, mean - se, mean + se, color=COLOR[m], alpha=0.18, linewidth=0)
        ax.plot(x, mean, color=COLOR[m], linewidth=1.6, label=f"{LABEL[m]} ({len(y)} seeds)",
                marker=MARKER[m], markevery=10, markersize=5, markeredgecolor="white", markeredgewidth=1)
    ax.set_xlim(0, 10.2)
    ax.set_xlabel("Training frames (millions)", fontsize=9)
    ax.set_ylabel("Evaluation return per agent", fontsize=9)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=8, frameon=False,
               labelcolor=TEXT, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(path + ".png", dpi=220)
    fig.savefig(path + ".pdf")
    plt.close(fig)


def fig_sweep(runs, path):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9))
    panels = [("return_mean", "Return per agent"), ("collision_steps_per_agent", "Collision steps per agent")]
    for ax, (key, ylabel), tag in zip(axes, panels, ("(a)", "(b)")):
        style(ax)
        ax.set_title(tag, loc="left", fontsize=9, color=TEXT)
        if "mlp" in runs:
            mm, ss = ms(per_seed(runs, "mlp", 0.0, key))
            ax.axhspan(mm - ss, mm + ss, color=COLOR["mlp"], alpha=0.18, linewidth=0)
            ax.axhline(mm, color=COLOR["mlp"], linewidth=1.6, label=SHORT["mlp"])
        for m in ("nbr_mlp", "gcn"):
            if m not in runs:
                continue
            ps = sorted(sweep_vals(next(iter(runs[m].values())), key))
            stats_ = [ms(per_seed(runs, m, p, key)) for p in ps]
            mean = np.array([s[0] for s in stats_])
            se = np.array([s[1] for s in stats_])
            ax.errorbar(ps, mean, yerr=se, color=COLOR[m], linewidth=1.6, marker=MARKER[m], markersize=6,
                        markeredgecolor="white", markeredgewidth=1, capsize=0, label=SHORT[m])
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
        ax.set_xlim(-0.05, 1.05)
        ax.set_xlabel("Probability each link is dropped (test time)", fontsize=8.5)
        ax.set_ylabel(ylabel, fontsize=9)
    axes[0].legend(loc="lower left", fontsize=8, frameon=False, labelcolor=TEXT)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(path + ".png", dpi=220)
    fig.savefig(path + ".pdf")
    plt.close(fig)


def main():
    root, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    runs = load(root)
    text = tables(runs)
    lines = ["Learning curves: mean evaluation return over the last 2M frames vs the 2M frames before (plateau check)"]
    for m in runs:
        frames, y = curve_matrix(runs, m)
        last = y[:, frames > 8e6].mean(1)
        prev = y[:, (frames > 6e6) & (frames <= 8e6)].mean(1)
        lines.append(f"  {SHORT[m]:18s} 6-8M: {fmt(prev)}   8-10M: {fmt(last)}")
    text += "\n\n" + "\n".join(lines)
    with open(os.path.join(out, "marl_tables.md"), "w") as f:
        f.write(text + "\n")
    print(text)
    fig_learning(runs, os.path.join(out, "fig_marl_learning_curves"))
    fig_sweep(runs, os.path.join(out, "fig_marl_link_drop"))
    print("figures written to", out)


if __name__ == "__main__":
    main()
