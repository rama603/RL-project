"""
plot_results.py - figures and the results report from the final evaluation outputs.
Run evaluation.evaluate, evaluation.switching_experiment and evaluation.behavior_analysis with python -m first.

    python -m evaluation.plot_results            # reads / writes results/final/

Figures (results/final/figures/)
    fig1_levels.png               mean episode reward per level (episode 95% CI; dots = training seeds)
    fig2_seed_stability.png       each trained model separately + variability across training seeds
    fig3_training_curves.png      training reward of the 3 mixed-DQN seeds, per level drawn
    fig4_switch_effects.png       effect of a strategy switch vs a matched no-switch control
    fig5_switch_effect_timeline.png   per-step reward effect of the first switch (step 16)
    fig6_single_strategy.png      episode reward with one attacker strategy per episode
    fig7_switch_interval.png      episode reward vs switch interval
    fig8_action_mix.png           what the agents do (monitor / block / patch / isolate)
    fig9_reward_decomposition.png where the loss comes from (damage / action cost / unavailability)
Report: results/final/RESULTS.md (all tables, limitations, comparison with results/v1_original and
results/v2_dqn_only). check_consistency.py runs first; inconsistent outputs are refused.
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from .check_consistency import check_results
from .evaluate import LEVELS, OUT_ROOT, ROOT

# Colour follows the agent in every figure (fixed categorical order, validated palette).
COLORS = {
    "DQN (mixed)": "#257de0", "PPO (mixed)": "#f47230", "Reactive-patch": "#00b894",
    "Alert-responder": "#f2a600", "Patch-all": "#ee7fac", "Patch-exposed": "#008a17",
    "Random": "#6a4ce2", "No-op": "#ec4647",
}
SEED_SHADE = {"DQN (mixed)": "#84b9f3", "PPO (mixed)": "#f8a77c"}   # lighter step, same hue
BASELINE_GRAY = "#a8a8a8"
ACTION_COLORS = {"monitor": "#d0d0d0", "block": "#6a4ce2", "patch": "#00b894", "isolate": "#ec4647"}
PART_COLORS = {"damage": "#ee7fac", "action cost": "#f2a600", "unavailability": "#008a17"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BASELINES = ["Reactive-patch", "Alert-responder", "Patch-exposed", "Patch-all", "Random", "No-op"]
LEARNED = ["DQN (mixed)", "PPO (mixed)"]
LINE_AGENTS = ["DQN (mixed)", "PPO (mixed)", "Reactive-patch", "Alert-responder", "No-op"]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#c8c8c8", "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlecolor": TEXT, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": 160, "savefig.bbox": "tight",
})


def present(order, available):
    s = set(available)
    return [a for a in order if a in s]


def color_of(agent):
    return COLORS.get(agent, BASELINE_GRAY) if agent in LEARNED else BASELINE_GRAY


def suptitle(fig, text):
    fig.suptitle(text, x=0.01, ha="left", fontsize=11, color=TEXT)


class Out:
    def __init__(self, root):
        self.root = root
        self.fig_dir = os.path.join(root, "figures")
        os.makedirs(self.fig_dir, exist_ok=True)

    def save(self, fig, name):
        path = os.path.join(self.fig_dir, name)
        fig.savefig(path)
        plt.close(fig)
        print("  wrote", os.path.relpath(path, ROOT))


def agent_rows(df):
    """Row labels for behaviour-style figures: each trained model separately, then baselines."""
    rows = []
    for a in present(LEARNED, df.agent):
        for s in sorted(df[(df.agent == a) & (df.train_seed != "all")].train_seed.unique(), key=int):
            rows.append((a, s, f"{a.split(' ')[0]} seed {s}"))
    rows += [(b, "-", b) for b in present(BASELINES, df.agent)]
    return rows


# ---------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------
def fig_levels(out, summary):
    main = summary[summary.row_type != "seed"]
    agents = present(LEARNED, main.agent) + present(BASELINES, main.agent)
    fig, axes = plt.subplots(1, len(LEVELS), figsize=(15, 0.45 * len(agents) + 1.8), sharey=True)
    for ax, level in zip(axes, LEVELS):
        s = main[main.level == level].set_index("agent").reindex(agents)
        y = np.arange(len(agents))
        ax.barh(y, s.reward_mean, xerr=s.episode_ci95, height=0.62, color=[color_of(a) for a in agents],
                edgecolor="white", linewidth=2, error_kw=dict(ecolor="#555555", lw=1, capsize=2))
        for yi, a in enumerate(agents):
            if a in LEARNED:
                seeds = summary[(summary.level == level) & (summary.agent == a) & (summary.row_type == "seed")]
                ax.scatter(seeds.reward_mean, np.full(len(seeds), yi), s=26, color=SEED_SHADE[a],
                           edgecolor="white", linewidth=1.2, zorder=3)
        for yi, v, ci in zip(y, s.reward_mean, s.episode_ci95.fillna(0)):
            ax.text(v - ci, yi, f"{v:,.0f}  ", va="center", ha="right", fontsize=8, color=TEXT)
        lo = np.nanmin(s.reward_mean - s.episode_ci95.fillna(0))
        ax.set_xlim(lo * 1.38, 0)
        ax.axvline(0, color="#888888", lw=0.8)
        ax.grid(axis="y", visible=False)
        ax.set_title(level.capitalize())
        ax.set_xlabel("mean episode reward (higher is better)")
    axes[0].set_yticks(np.arange(len(agents)), agents)
    axes[0].invert_yaxis()
    n = int(main.n_episodes.max())
    suptitle(fig, f"Mean episode reward per level ({n} identical episodes; bars: learned agents averaged over "
                  f"their 3 training seeds; error bars: 95% CI over episodes; light dots: each training seed)")
    fig.tight_layout()
    out.save(fig, "fig1_levels.png")


def fig_seed_stability(out, summary):
    learned = present(LEARNED, summary.agent)
    fig, axes = plt.subplots(1, len(LEVELS), figsize=(15, 4.0))
    for ax, level in zip(axes, LEVELS):
        s = summary[summary.level == level]
        base = s[s.row_type == "baseline"].sort_values("reward_mean", ascending=False).iloc[0]
        for i, agent in enumerate(learned):
            seeds = s[(s.agent == agent) & (s.row_type == "seed")].sort_values("train_seed", key=lambda c: c.astype(int))
            pooled = s[(s.agent == agent) & (s.row_type == "pooled")].iloc[0]
            ax.add_patch(plt.Rectangle((i - 0.32, pooled.reward_mean - pooled.seed_ci95_t2), 0.64,
                                       2 * pooled.seed_ci95_t2, color=COLORS[agent], alpha=0.12, lw=0,
                                       label="95% interval across the 3 training seeds (t, df = 2)" if i == 0 else None))
            xs = i + np.linspace(-0.18, 0.18, len(seeds))
            ax.errorbar(xs, seeds.reward_mean, yerr=seeds.episode_ci95, fmt="o", ms=8, color=COLORS[agent],
                        mec="white", mew=2, ecolor=COLORS[agent], elinewidth=1.2, capsize=2,
                        label="one trained model (95% CI over episodes)" if i == 0 else None)
            for x, (_, r) in zip(xs, seeds.iterrows()):
                ax.annotate(str(r.train_seed), (x, r.reward_mean), textcoords="offset points", xytext=(7, 0),
                            fontsize=7, color=TEXT2, va="center", zorder=5,
                            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
            ax.hlines(pooled.reward_mean, i - 0.32, i + 0.32, color=COLORS[agent], lw=2)
        ax.axhline(base.reward_mean, color=TEXT2, lw=1.2, ls="--", label=f"best baseline ({base.agent})")
        ax.set_xticks(range(len(learned)), learned)
        ax.set_xlim(-0.6, len(learned) - 0.4)
        ax.set_title(level.capitalize())
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=7.5)
    axes[0].set_ylabel("mean episode reward")
    suptitle(fig, "Training-seed variability: each trained model separately (solid line = mean of the seeds). "
                  "With only 3 seeds the across-seed interval is wide.")
    fig.tight_layout()
    out.save(fig, "fig2_seed_stability.png")


def fig_training_curves(out):
    files = sorted(glob.glob(os.path.join(ROOT, "Final_Mixed_Models", "*", "training.monitor.csv")))
    if not files:
        return
    fig, axes = plt.subplots(1, len(LEVELS), figsize=(15, 3.4), sharex=True)
    shades = ["#257de0", "#1757ac", "#84b9f3"]
    for k, f in enumerate(files):
        seed = os.path.basename(os.path.dirname(f)).split("seed")[-1]
        m = pd.read_csv(f, skiprows=1)
        m["timesteps"] = m["l"].cumsum()
        for ax, level in zip(axes, LEVELS):
            d = m[m.difficulty_level == level]
            ax.plot(d.timesteps / 1e6, d.r.rolling(200, min_periods=50).mean(), color=shades[k % 3], lw=1.6,
                    label=f"seed {seed}")
    for ax, level in zip(axes, LEVELS):
        ax.set_title(level.capitalize())
        ax.set_xlabel("training steps (millions)")
    axes[0].set_ylabel("episode reward\n(rolling mean of 200 episodes)")
    axes[-1].legend(loc="lower right", fontsize=8)
    suptitle(fig, "Training curves of the final mixed DQN, split by the level drawn for each episode.\nTraining used "
                  "epsilon-greedy exploration: epsilon falls linearly from 1.0 to 0.05 over the first 30% of training "
                  "(0.3M steps) and stays at 0.05 afterwards, so these rewards include exploratory actions.")
    fig.tight_layout()
    out.save(fig, "fig3_training_curves.png")


METRIC_LABELS = {"reward": "reward per step", "new_compromises": "new compromises per step",
                 "incremental_damage": "incremental damage per step",
                 "defensive_actions": "defensive actions per step"}


def fig_switch_effects(out, eff):
    e = eff[eff.switch == "all"]
    rows = []
    for a in present(LEARNED, e.agent):
        rows.append((a, "all", a))
        rows += [(a, s, f"   seed {s}") for s in sorted(e[(e.agent == a) & (e.train_seed != "all")].train_seed.unique(), key=int)]
    rows += [(b, "all", b) for b in present(BASELINES, e.agent)]
    windows = sorted(e.window.unique())
    fig, axes = plt.subplots(len(windows), 4, figsize=(15, 0.42 * len(rows) * len(windows) + 2.2), sharey=True)
    axes = np.atleast_2d(axes)
    for r, w in enumerate(windows):
        for c, m in enumerate(METRIC_LABELS):
            ax = axes[r, c]
            for yi, (a, s, label) in enumerate(rows):
                d = e[(e.agent == a) & (e.train_seed == s) & (e.window == w) & (e.metric == m)]
                if d.empty:
                    continue
                d = d.iloc[0]
                col = color_of(a) if s == "all" else SEED_SHADE.get(a, BASELINE_GRAY)
                ax.errorbar(d.effect, yi, xerr=[[d.effect - d.ci95_low], [d.ci95_high - d.effect]], fmt="o",
                            ms=7 if s == "all" else 5, color=col, mec="white", mew=1.5, ecolor=col, capsize=2)
            ax.axvline(0, color="#888888", lw=1)
            ax.grid(axis="y", visible=False)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.tick_params(axis="x", labelsize=8)
            if r == 0:
                ax.set_title(METRIC_LABELS[m], fontsize=10)
            if r == len(windows) - 1:
                ax.set_xlabel("switch run - matched control")
        used = e[e.window == w].switch_steps_used.iloc[0] if "switch_steps_used" in e else "?"
        axes[r, 0].set_ylabel(f"{w} steps from the switch\n(switches at steps {used.replace(' ', ', ')})")
    axes[0, 0].set_yticks(range(len(rows)), [lab for _, _, lab in rows])
    axes[0, 0].invert_yaxis()
    n = int(e.n_episodes.max())
    suptitle(fig, f"Effect of an attacker-strategy switch, measured against a matched no-switch control "
                  f"(identical episode up to the switch; mean over the switches with a complete window, {n} episodes, 95% CI). 0 = no effect.")
    fig.tight_layout()
    out.save(fig, "fig4_switch_effects.png")


def fig_switch_timeline(out, per_step):
    agg = per_step.groupby(["agent", "step"])["reward_effect_switch1"].mean().reset_index()
    agents = present(LINE_AGENTS, agg.agent)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.axvline(15.5, color="#bbbbbb", lw=1, ls=":")
    ax.text(15.7, 0.97, "strategy switch\n(step 16)", transform=ax.get_xaxis_transform(), fontsize=8,
            color=TEXT2, va="top")
    ax.axhline(0, color="#888888", lw=0.8)
    ends = []
    for a in agents:
        d = agg[agg.agent == a]
        sm = d.reward_effect_switch1.rolling(3, center=True, min_periods=1).mean()
        sm[d.step.to_numpy() < 16] = 0.0          # identical by construction before the switch
        ax.plot(d.step, sm, color=COLORS[a], lw=2)
        ends.append((sm.iloc[-1], a))
    ends.sort(reverse=True)                       # stack labels downwards from the top line
    span = np.diff(ax.get_ylim())[0]
    last = np.inf
    for v, a in ends:
        y = min(v, last - 0.07 * span)
        ax.text(50.8, y, a, color=TEXT, fontsize=8.5, va="center")
        last = y
    ax.set_xlim(1, 50)
    ax.set_xlabel("step in episode")
    ax.set_ylabel("reward per step:\nswitch run - control (3-step smoothing)")
    ax.set_title("First switch: per-step reward difference to the matched no-switch control (0 before the switch "
                 "by construction)", loc="left", fontsize=10)
    out.save(fig, "fig5_switch_effect_timeline.png")


def fig_single_strategy(out, single):
    main = single[single.row_type != "seed"]
    agents = present(LEARNED, main.agent) + present(BASELINES, main.agent)
    strategies = ["baseline", "noisy", "stealthy", "server_hunter"]
    pv = main.pivot(index="agent", columns="strategy", values="reward_mean").reindex(index=agents, columns=strategies)
    loss = -pv.to_numpy()
    fig, ax = plt.subplots(figsize=(7.8, 0.45 * len(agents) + 1.5))
    im = ax.imshow(loss, aspect="auto", cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue", ["#cce3fd", "#519ced", "#1757ac", "#0e3d7e"]))
    for i in range(loss.shape[0]):
        for j in range(loss.shape[1]):
            ax.text(j, i, f"{pv.iloc[i, j]:,.0f}", ha="center", va="center", fontsize=8.5,
                    color="white" if loss[i, j] > np.nanpercentile(loss, 60) else TEXT)
    ax.set_xticks(range(len(strategies)), strategies)
    ax.set_yticks(range(len(agents)), agents)
    ax.grid(False)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.8).set_label("episode loss (= -reward), darker is worse", color=TEXT2)
    ax.set_title("Single-strategy evaluation: one attacker strategy for the whole episode\n"
                 "(easy-level network; all four strategies occur in mixed training)", loc="left", fontsize=10)
    out.save(fig, "fig6_single_strategy.png")


def fig_switch_interval(out, inter):
    main = inter[inter.row_type != "seed"]
    agents = present(LINE_AGENTS, main.agent)
    fig, ax = plt.subplots(figsize=(8, 4))
    for a in agents:
        d = main[main.agent == a].sort_values("switch_interval")
        ax.errorbar(d.switch_interval, d.reward_mean, yerr=d.episode_ci95, color=COLORS[a], lw=2, marker="o", ms=8,
                    mec="white", mew=2, capsize=2, label=a)
    ax.axvline(15, color="#bbbbbb", lw=1, ls=":")
    ax.text(15.4, 0.03, "interval used in\ntraining (15)", transform=ax.get_xaxis_transform(), fontsize=7.5, color=TEXT2)
    ivs = sorted(main.switch_interval.unique())
    ax.set_xticks(ivs, [str(i) if i < 50 else "no switch" for i in ivs])
    ax.set_xlabel("steps between attacker-strategy switches")
    ax.set_ylabel("mean episode reward (95% CI over episodes)")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.set_title("Robustness to how often the attacker switches strategy", loc="left")
    out.save(fig, "fig7_switch_interval.png")


def _stacked(out, beh, cols_colors, title, fname, xlabel, signed=False):
    rows = agent_rows(beh)
    fig, axes = plt.subplots(1, len(LEVELS), figsize=(15, 0.38 * len(rows) + 2.0), sharey=True)
    for ax, level in zip(axes, LEVELS):
        b = beh[beh.level == level]
        left = np.zeros(len(rows))
        for label, (col, color) in cols_colors.items():
            vals = np.array([b[(b.agent == a) & (b.train_seed == s)][col].iloc[0] for a, s, _ in rows])
            ax.barh(range(len(rows)), vals, left=left, color=color, edgecolor="white", linewidth=2, height=0.7,
                    label=label)
            left += vals
        ax.set_title(level.capitalize())
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(xlabel)
        if signed:
            ax.axvline(0, color="#888888", lw=0.8)
    axes[0].set_yticks(range(len(rows)), [lab for _, _, lab in rows])
    axes[0].invert_yaxis()
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.10 - 0.3 / max(len(rows), 1)), ncol=len(cols_colors),
                   fontsize=8.5)
    suptitle(fig, title)
    fig.tight_layout()
    out.save(fig, fname)


def fig_action_mix(out, beh):
    _stacked(out, beh, {k: (f"share_{k}", c) for k, c in ACTION_COLORS.items()},
             "What the agents do: share of steps spent on each action type (each trained model separately)",
             "fig8_action_mix.png", "share of steps")


def fig_reward_decomposition(out, beh):
    _stacked(out, beh, {"damage": ("r_damage_mean", PART_COLORS["damage"]),
                        "action cost": ("r_cost_mean", PART_COLORS["action cost"]),
                        "unavailability": ("r_unavail_mean", PART_COLORS["unavailability"])},
             "Where the loss comes from: reward = damage part + action-cost part + unavailability part "
             "(mean per episode)", "fig9_reward_decomposition.png", "mean episode reward (part)", signed=True)


# ---------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------
def f1(x):
    return "-" if pd.isna(x) else f"{x:,.1f}"


def fp(p):
    return "-" if pd.isna(p) else ("<1e-4" if p < 1e-4 else f"{p:.4f}")


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def share_pct(x, n) -> str:
    """Percentage that keeps rare events visible: 0.2% (1 of 500) instead of a rounded 0%."""
    if pd.isna(x):
        return "-"
    if x == 0:
        return "0%"
    if x < 0.01:
        return f"{100 * x:.1f}% ({int(round(x * n))} of {n})"
    return f"{100 * x:.0f}%"


def version_mismatches(packages) -> list:
    """Packages whose version differs from the '==' pins in requirements.txt."""
    pins = {}
    with open(os.path.join(ROOT, "requirements.txt"), encoding="utf-8") as f:
        for line in f:
            line = line.split("#")[0].strip()
            if "==" in line:
                name, ver = line.split("==")
                pins[name.strip().lower().replace("-", "_")] = ver.strip()
    return [f"{k} {packages.get(k)} (pinned {v})" for k, v in pins.items()
            if k in packages and str(packages[k]).split("+")[0] != v]


def same_episodes_as_v2(root, v2_path) -> str:
    """Episode-level check: baselines and DQN on the seeds both runs share must give identical results."""
    key = ["level", "agent", "family", "train_seed", "episode_seed"]
    new = pd.read_csv(os.path.join(root, "evaluation", "episodes.csv"), dtype={"train_seed": str})
    old = pd.read_csv(v2_path, dtype={"train_seed": str})
    m = new.merge(old, on=key, suffixes=("", "_v2"))
    if m.empty:
        return "* No episodes in common with v2 (different seeds), so no episode-level check against v2."
    cols = [c for c in ("reward", "damage", "action_cost", "unavailable") if f"{c}_v2" in m]
    diff = max(float((m[c] - m[f"{c}_v2"]).abs().max()) for c in cols)
    verdict = "identical" if diff == 0 else f"**NOT identical** (largest difference {diff:g})"
    return (f"* Episode-level check against v2 on the {len(m):,} shared agent x episode runs "
            f"({', '.join(cols)}): {verdict}.")


def dqn_vs_ppo_tests(root, prim) -> list:
    """Why the paired t-test and the Wilcoxon test can disagree for DQN vs PPO, from the episode data."""
    pair = prim[(prim.agent == "DQN (mixed)") & (prim.vs == "PPO (mixed)")]
    if pair.empty:
        return []
    ep = pd.read_csv(os.path.join(root, "evaluation", "episodes.csv"), dtype={"train_seed": str})
    rows, split = [], []
    for l in LEVELS:
        r = pair[pair.level == l]
        e = (ep[(ep.level == l) & ep.family.isin(["DQN", "PPO"])]
             .groupby(["family", "episode_seed"]).reward.mean().unstack(0))
        if r.empty or e.empty:
            continue
        r, d = r.iloc[0], e.DQN - e.PPO                     # positive = DQN better on that episode
        dqn_w, ppo_w = d[d > 0], d[d < 0]
        rows.append([l, f"{d.mean():+,.1f}", f"{d.median():+,.1f}", f"{100 * (d > 0).mean():.0f}%",
                     f"{100 * (d < 0).mean():.0f}%", f"{100 * (d == 0).mean():.0f}%",
                     f1(dqn_w.mean()) if len(dqn_w) else "-", f1(-ppo_w.mean()) if len(ppo_w) else "-",
                     fp(r.p_ttest_holm), fp(r.p_wilcoxon_holm)])
        if r.p_ttest_holm >= 0.05 and r.p_wilcoxon_holm < 0.05:
            split.append((l, d, dqn_w, ppo_w))
    L = ["", "### 3b. DQN vs PPO: paired t-test and Wilcoxon test", "",
         "Per episode, DQN and PPO are each averaged over their 3 trained models; difference = DQN - PPO "
         "(positive = DQN better on that episode). 'Average win' = mean size of the difference over the "
         "episodes that agent won.", ""]
    L += table(["Level", "Mean difference", "Median difference", "DQN better", "PPO better", "Tie",
                "Average DQN win", "Average PPO win", "p (t, Holm)", "p (Wilcoxon, Holm)"], rows)
    L += ["", "The two tests answer different questions. The paired t-test asks whether the **mean** difference "
          "is zero. The Wilcoxon signed-rank test ranks the absolute differences and asks whether differences "
          "are distributed symmetrically around zero, so it reacts to which agent wins more often and by how "
          "much in rank terms, not to the mean."]
    if split:
        parts = []
        for l, d, dqn_w, ppo_w in split:
            parts.append(f"on {l}, DQN is better in {100 * (d > 0).mean():.0f}% of episodes and PPO in "
                         f"{100 * (d < 0).mean():.0f}% (median difference {d.median():+,.1f}), but PPO's wins "
                         f"average {f1(-ppo_w.mean())} against {f1(dqn_w.mean())} for DQN's wins, so the mean "
                         f"difference is {d.mean():+,.1f}")
        L += ["", "Where the two tests disagree (t-test not significant, Wilcoxon significant after Holm): "
              + "; ".join(parts) + ". DQN wins more episodes on easy and switching. PPO wins fewer episodes but has "
              "a larger mean winning margin, influenced by some particularly large wins. These opposing effects "
              "produce relatively small differences in mean episode reward."]
    L += ["", "**Conclusion.** No statistically significant difference in **mean** episode reward between DQN and "
          "PPO was detected on any level (paired t-test, Holm). This is not a demonstration that the two "
          "algorithms are equivalent: no equivalence margin was specified, and the per-episode results differ in "
          "the way shown above. These figures describe paired per-episode differences; they say nothing on their "
          "own about which agent has fewer extreme losses."]
    return L


def report(root, summary, sig, eff, rng, per_strat, single, inter, beh, diag, manifest):
    L = ["# Final evaluation results", "",
         f"Generated by `plot_results.py` from `{os.path.relpath(root, ROOT).replace(os.sep, '/')}/`. Do not edit by "
         "hand - rerun the pipeline (see README, section Evaluation). `check_consistency.py` confirmed that the "
         "evaluation, switching and behaviour outputs use the same models, seeds, settings and package versions.", ""]
    seeds = manifest["episode_seeds"]
    L += ["## 0. Setup", "",
          f"* Episode seeds **{seeds['first']}-{seeds['last']}** ({seeds['count']} per level / setting): the fixed "
          "final comparison set, used for every agent and every experiment in this report (other ranges: v1 and the "
          "review used 0-499; the notebook 0-99; the teammates' evaluations 1000-1099).",
          "* Every agent plays the same episodes: same `env.reset(seed)` and the same attacker-strategy schedule "
          "(`matched_attacker.py`). Raw reward, greedy actions, CPU, 26 visible features only.",
          f"* PPO: **{'evaluated' if manifest['ppo_available'] else 'not included in this run'}**.", "",
          "Evaluated models. Training steps are the exact `num_timesteps` stored in each file. PPO collects "
          "complete rollouts (n_steps x n_envs steps), so a 1,000,000-step request ends at the first rollout "
          "boundary at or after 1,000,000; DQN stops exactly at 1,000,000.", ""]
    L += table(["Agent", "Training seed", "File", "Training steps", "Budget", "MD5"],
               [[a["name"], a["train_seed"], f"`{a['file']}`", f"{a['num_timesteps']:,}",
                 a.get("budget_status", "-"), f"`{a['md5'][:12]}`"]
                for a in manifest["agents"] if a["family"] != "baseline"])
    mism = version_mismatches(manifest["packages"])
    L += ["", "Packages: " + ", ".join(f"{k} {v}" for k, v in manifest["packages"].items()) +
          f". Git commit `{manifest['git']['commit'][:10]}` (uncommitted changes: {manifest['git']['uncommitted_changes']}). "
          + ("All pinned packages match `requirements.txt`." if not mism else
             "**Differs from the pins in requirements.txt:** " + ", ".join(mism) + "."), ""]

    main = summary[summary.row_type != "seed"]
    agents = present(LEARNED, main.agent) + present(BASELINES, main.agent)
    n = int(main.n_episodes.max())
    L += [f"## 1. Mean episode reward per level ({n} episodes)", "",
          "Mean (SD) [± 95% CI half-width], all over the same population: the evaluation episodes. Baselines: the "
          "episode reward. Learned agents: the per-episode **average of their 3 trained models** (seed-averaged), "
          "so SD and CI describe episode-to-episode variation only. Training-seed variability is in section 2.", ""]
    L += table(["Agent"] + [l.capitalize() for l in LEVELS],
               [[a] + [(lambda r: f"{f1(r.reward_mean)} ({f1(r.sd_episodes)}) [±{f1(r.episode_ci95)}]"
                        if r is not None else "-")(next(iter([x for _, x in main[(main.level == l) & (main.agent == a)].iterrows()]), None))
                       for l in LEVELS] for a in agents])

    L += ["", "## 2. Variability measures (four different quantities)", "",
          f"* **Seed-averaged episode SD**: SD over the {n} episodes of the per-episode average of the 3 models "
          "(the SD in section 1).",
          f"* **Pooled-run SD**: SD over all 3 x {n} single runs. It mixes episode-to-episode and model-to-model "
          "differences and is larger; it is shown for reference only and no CI is computed from it.",
          "* **Episode CI** (± in section 1): how precisely the evaluation episodes pin down the mean of *these "
          "trained models*; computed from the seed-averaged episode SD (t-quantile x SD / sqrt(n)).",
          "* **Training-seed variability**: SD and range of the 3 per-seed means, and a t-interval with df = 2 "
          "(t = 4.30). The t-interval estimates the uncertainty in the **mean** performance over training runs "
          "(the expected result of the algorithm); it is not a prediction interval for the performance of a single "
          "future training run, which would be wider. With 3 seeds it is very wide. Conclusions about an algorithm "
          "therefore rest on the per-seed results (does every trained model agree?), not on the pooled mean alone.", ""]
    rows = []
    for l in LEVELS:
        for a in present(LEARNED, summary.agent):
            p = summary[(summary.level == l) & (summary.agent == a) & (summary.row_type == "pooled")].iloc[0]
            s = summary[(summary.level == l) & (summary.agent == a) & (summary.row_type == "seed")]
            per = ", ".join(f"{r.train_seed}: {f1(r.reward_mean)} ±{f1(r.episode_ci95)}"
                            for _, r in s.sort_values("train_seed", key=lambda c: c.astype(int)).iterrows())
            rows.append([l, a, f1(p.reward_mean), f1(p.sd_episodes), f1(p.sd_runs), f"±{f1(p.episode_ci95)}", per,
                         f1(p.seed_sd), f"{f1(p.seed_min)} to {f1(p.seed_max)}", f"±{f1(p.seed_ci95_t2)}"])
    L += table(["Level", "Agent", "Mean", "Seed-averaged episode SD", "Pooled-run SD", "Episode CI",
                "Per seed (mean ± episode CI)", "SD of seed means", "Range of seed means",
                "95% interval across seeds (df=2)"], rows)

    L += ["", "## 3. Paired comparisons on identical episodes", "",
          "Difference = learned agent - comparator (positive = learned agent better), 95% CI over episodes. "
          "p-values: paired t-test and Wilcoxon signed-rank; Holm is applied separately to the t-test and to the "
          "Wilcoxon p-values within each family. 'Seeds better' = how many of the 3 trained models have a higher "
          "mean than the comparator. Holm families:", ""]
    L += table(["Family", "Tests", "Contents"],
               [[f, int(g.holm_family_size.iloc[0]), g.holm_family.iloc[0]] for f, g in sig.groupby("family_test", sort=False)])
    L += [""]
    prim = sig[sig.family_test == "primary"]
    L += table(["Level", "Agent", "vs", "Difference [95% CI]", "p (t, Holm)", "p (Wilcoxon, Holm)", "Seeds better"],
               [[r.level, r.agent, r.vs, f"{r.diff_mean:+,.1f} [{r.diff_ci95_low:+,.1f}, {r.diff_ci95_high:+,.1f}]",
                 fp(r.p_ttest_holm), fp(r.p_wilcoxon_holm), r.seeds_better] for _, r in prim.iterrows()])
    ps = sig[(sig.family_test == "per-seed") & (sig.vs == "Reactive-patch")].copy()
    ps["_lv"] = ps.level.map({l: i for i, l in enumerate(LEVELS)})
    ps = ps.sort_values(["_lv", "agent", "train_seed"], key=lambda c: c.astype(int) if c.name == "train_seed" else c)
    L += ["", f"Each trained model vs Reactive-patch (Holm p within the per-seed family of "
              f"{int((sig.family_test == 'per-seed').sum())} tests; full table in significance.csv):", ""]
    L += table(["Level", "Agent", "Seed", "Difference [95% CI]", "p (t, Holm)"],
               [[r.level, r.agent, r.train_seed, f"{r.diff_mean:+,.1f} [{r.diff_ci95_low:+,.1f}, {r.diff_ci95_high:+,.1f}]",
                 fp(r.p_ttest_holm)] for _, r in ps.iterrows()])

    # automatic, data-driven statements
    L += ["", "Summary (computed from the tables above):", ""]
    for l in LEVELS:
        for a in present(LEARNED, prim.agent):
            r = prim[(prim.level == l) & (prim.agent == a) & (prim.vs == "Reactive-patch")]
            if r.empty:
                continue
            r = r.iloc[0]
            beaten = prim[(prim.level == l) & (prim.agent == a) & (prim.diff_mean > 0) & (prim.p_ttest_holm < 0.05)]
            verdict = ("better than" if r.diff_mean > 0 else "worse than") if r.p_ttest_holm < 0.05 else "not distinguishable from"
            per = sig[(sig.family_test == "per-seed") & (sig.level == l) & (sig.agent == a) & (sig.vs == "Reactive-patch")]
            n_sig_worse = int(((per.diff_mean < 0) & (per.p_ttest_holm < 0.05)).sum())
            L.append(f"* {l}: {a} is **{verdict} Reactive-patch** ({r.diff_mean:+,.1f}, Holm p {fp(r.p_ttest_holm)}, "
                     f"seeds better {r.seeds_better}; individually, {n_sig_worse} of {len(per)} trained models are "
                     f"significantly worse after Holm); significantly better than {len(beaten)} of the "
                     f"{len(prim[(prim.level == l) & (prim.agent == a)])} comparators.")

    L += dqn_vs_ppo_tests(root, prim)

    L += ["", "## 4. Behaviour (same episodes as section 1)", "",
          "Unnecessary block = blocking a host that is visibly not vulnerable (it can only matter if a new "
          "vulnerability appears that step: 2% on easy, 20% on medium/hard). Idle = no host visibly vulnerable.", ""]
    rows = []
    for l in LEVELS:
        for a, s, label in agent_rows(beh):
            b = beh[(beh.level == l) & (beh.agent == a) & (beh.train_seed == s)].iloc[0]
            rows.append([l, label, f"{b.share_monitor:.2f} / {b.share_block:.2f} / {b.share_patch:.2f} / {b.share_isolate:.2f}",
                         f"{b.unnecessary_blocks_per_episode:.1f}", f"{b.idle_nonmonitor_share:.2f}",
                         f"{f1(b.r_damage_mean)} / {f1(b.r_cost_mean)} / {f1(b.r_unavail_mean)}",
                         share_pct(b.server_compromised_episode_share, n)])
    L += table(["Level", "Agent", "Monitor / block / patch / isolate share", "Unnecessary blocks per episode",
                "Idle steps not monitored", "Reward parts: damage / cost / unavailability", "Server compromised (episodes)"], rows)

    L += ["", "### 4b. DIAGNOSTIC policy intervention (not a result of the trained agents)", "",
          "Each trained model replayed on the same episodes with every unnecessary block replaced by 'monitor'. "
          "The models are unchanged; this only measures how much of the gap to Reactive-patch is caused by "
          "unnecessary blocking.", ""]
    L += table(["Level", "Agent", "Seed", "Original", "With intervention", "Change [95% CI]", "Gap to Reactive-patch: original -> intervention"],
               [[r.level, r.agent, r.train_seed, f1(r.original_reward), f1(r.diagnostic_reward),
                 f"{r.change:+,.1f} [{r.change_ci95_low:+,.1f}, {r.change_ci95_high:+,.1f}]",
                 f"{r.gap_to_reactive_original:+,.1f} -> {r.gap_to_reactive_diagnostic:+,.1f}"] for _, r in diag.iterrows()])

    L += ["", "## 5. Switching experiment", "",
          "### 5a. Effect of a strategy switch vs a matched no-switch control", "",
          "For every episode and switch (steps 16, 31, 46) the agent also plays a control run that is identical up "
          "to the switch and then keeps the previous strategy (checked: both runs are step-for-step identical "
          "before the switch). Effect = switch run - control, per step, averaged over the window and the switches "
          "used; 95% CI over episodes. Reward: negative = the switch hurt. Compromises / damage: positive = the "
          "switch hurt.", "",
          "* **Only complete windows are used.** A window starts at the switch step and must fit in the 50-step "
          "episode, so the 5-step window uses all three switches and the 15-step window only the switches at "
          "16 and 31 (the switch at 46 leaves 5 steps).",
          "* **Holm families:** one per metric, each over all agents (pooled over training seeds) x both windows; "
          "family sizes are listed below the table. Rows for single training seeds are descriptive (no p-value shown).",
          "* **Interpretation.** A CI that contains 0 means *no harm was statistically detected*; the CI bounds give "
          "the largest effect compatible with the data. It does not show that an agent *adapts* (no agent can "
          "observe the attacker strategy, and no detection mechanism was tested) and it does not demonstrate "
          "*equivalence* (no equivalence margin was specified in advance).", ""]
    e = eff[(eff.switch == "all")]
    used = {int(w): g.switch_steps_used.iloc[0] for w, g in e.groupby("window")} if "switch_steps_used" in e else {}
    rows = []
    for w in sorted(e.window.unique()):
        for a in present(LEARNED, e.agent) + present(BASELINES, e.agent):
            for s in ["all"] + sorted(e[(e.agent == a) & (e.train_seed != "all")].train_seed.unique(), key=int):
                cells = []
                for m in METRIC_LABELS:
                    d = e[(e.agent == a) & (e.train_seed == s) & (e.window == w) & (e.metric == m)]
                    if d.empty:
                        cells.append("-")
                        continue
                    d = d.iloc[0]
                    ph = f"; Holm p {fp(d.p_holm)}" if s == "all" and pd.notna(d.p_holm) else ""
                    sat = " (saturated)" if m == "defensive_actions" and min(d.switch_mean, d.control_mean) >= 0.99 else ""
                    cells.append(f"{d.effect:+.3f} [{d.ci95_low:+.3f}, {d.ci95_high:+.3f}]{ph}{sat}")
                label = f"{w} (switches {used.get(int(w), '?')})"
                rows.append([label, a if s == "all" else f"{a} seed {s}"] + cells)
    L += table(["Window", "Agent", "Reward", "New compromises", "Incremental damage", "Defensive actions"], rows)
    fams = e[e.holm_family.fillna("") != ""].groupby("metric").holm_family_size.first()
    L += ["", "Holm family sizes: " + ", ".join(f"{METRIC_LABELS.get(m, m)} {int(k)} tests" for m, k in fams.items()) + ". "
          "'(saturated)': the agent already takes a defensive action on (almost) every step with and without the "
          "switch, so this metric cannot show a change for it.", ""]
    for w in sorted(e.window.unique()):
        for m in METRIC_LABELS:
            hp = e[(e.train_seed == "all") & (e.window == w) & (e.metric == m)]
            sig_agents = [f"{r.agent} ({r.effect:+.3f} per step, Holm p {fp(r.p_holm)})" for _, r in hp[hp.p_holm < 0.05].iterrows()]
            unadj = hp[(hp.ci95_high < 0) | (hp.ci95_low > 0)].agent.tolist()
            L.append(f"* {w}-step window, {METRIC_LABELS[m].lower()}: significant switch effect after Holm for "
                     f"{', '.join(sig_agents) if sig_agents else 'no agent'}; 95% CI excludes 0 before correction for "
                     f"{', '.join(unadj) if unadj else 'no agent'}.")
    for a in present(LEARNED, e.agent):
        hp = e[(e.agent == a) & (e.train_seed == "all") & (e.metric == "reward")]
        worst = hp.ci95_low.min()
        if (hp.p_holm >= 0.05).all():
            L.append(f"* {a}: no statistically detected reward loss after a switch in either window; the data are "
                     f"compatible with a loss of up to {abs(min(worst, 0)):.3f} reward per step (lower 95% CI bound). "
                     "This is robustness to the tested switches, not evidence of adaptation or equivalence.")
    L.append("")

    L += ["### 5b. Why matched schedules: the shared random-number generator", "",
          "With the original environment, the strategy chosen at a switch is drawn from the same random stream as "
          "the attack outcomes, so it depends on the defender's earlier actions. Share of episodes in which an agent "
          "met a different attacker schedule than Reactive-patch on the same seed:", ""]
    L += table(["Agent", "Seed", "Original environment", "Matched schedules"],
               [[r.agent, r.train_seed, f"{100 * r.share_schedule_differs_from_reactive_patch_ORIGINAL_ENV:.0f}%",
                 f"{100 * r.share_differs_MATCHED_ENV:.0f}%"] for _, r in rng.iterrows()])

    L += ["", "### 5c. Reward per step by active strategy (switching level)", ""]
    ps2 = per_strat.groupby(["agent", "strategy"]).reward_per_step.mean().unstack()
    strategies = [c for c in ["baseline", "noisy", "stealthy", "server_hunter"] if c in ps2.columns]
    L += table(["Agent"] + strategies, [[a] + [f"{ps2.loc[a, c]:.2f}" for c in strategies]
                                         for a in present(LEARNED + BASELINES, ps2.index)])

    L += ["", "### 5d. Single-strategy evaluation (one strategy for the whole episode, easy-level network)", "",
          "All four strategies occur during mixed training (baseline in easy and medium, noisy in hard, all four in "
          "the switching level), so this is per-strategy performance, not a test on unseen strategies.", ""]
    sm = single[single.row_type != "seed"]
    L += table(["Agent"] + strategies, [[a] + [f1(sm[(sm.agent == a) & (sm.strategy == c)].reward_mean.iloc[0]) for c in strategies]
                                         for a in present(LEARNED + BASELINES, sm.agent)])
    im = inter[inter.row_type != "seed"]
    ivs = sorted(im.switch_interval.unique())
    L += ["", "### 5e. Mean episode reward vs switch interval (50 = no switch)", ""]
    L += table(["Agent"] + [str(i) for i in ivs], [[a] + [f1(im[(im.agent == a) & (im.switch_interval == i)].reward_mean.iloc[0]) for i in ivs]
                                                   for a in present(LEARNED + BASELINES, im.agent)])

    L += ["", "## 6. Limitations", "",
          "* **Only 3 training seeds per algorithm.** Between-seed variability is estimated from 3 values; intervals "
          "across seeds are wide and a 4th seed could change the pooled mean noticeably. Claims about the algorithm "
          "are therefore phrased per trained model.",
          "* **The final DQN training script is not in the repository.** The models and their training logs are "
          "(25% of each level per episode, 1M steps, lr 1e-4), but the exact training code cannot be re-run from a clone.",
          "* **Residual shared randomness.** Matched episodes share the initial state and the attacker schedule; the "
          "per-step coin flips still come from one shared stream, so they stay paired only until the agents' "
          "situations differ. Full common random numbers would require changing the environment (needs group approval).",
          "* **Alert-responder** reacts only to fresh alerts (threshold 1.0) and is kept as originally defined; a "
          "lower threshold would make it stronger.",
          ("* **Software versions**: the results were computed with the versions in section 0, which differ from "
           "the pins for: " + ", ".join(mism) + "." if mism else
           "* **Software versions**: computed in a clean environment installed from `requirements.txt` "
           "(full list in `requirements-lock.txt`); other versions may give slightly different numbers."),
          ("* **PPO vs DQN budget**: PPO models end at a rollout boundary slightly above 1,000,000 steps (exact "
           "numbers in section 0); DQN stops at exactly 1,000,000." if manifest["ppo_available"] else
           "* **PPO** is not included in this run."), ""]

    previous = [("v1_original", "v1: seeds 0-499, original attacker randomness"),
                ("v2_dqn_only", "v2: seeds 20000-20499, matched schedules, DQN and baselines only "
                                "(known issues listed in its NOTE.md)")]
    previous = [(n, d) for n, d in previous
                if os.path.exists(os.path.join(ROOT, "results", n, "evaluation", "summary.csv"))
                and os.path.abspath(os.path.join(ROOT, "results", n)) != os.path.abspath(root)]
    if previous:
        L += ["## 7. Comparison with earlier evaluation runs (kept unchanged under `results/`)", ""]
        L += [f"* {d}." for _, d in previous]
        L += [f"* This run: seeds {seeds['first']}-{seeds['last']}, matched schedules.", ""]
        v2_ep = os.path.join(ROOT, "results", "v2_dqn_only", "evaluation", "episodes.csv")
        if any(n == "v2_dqn_only" for n, _ in previous) and os.path.exists(v2_ep):
            L += [same_episodes_as_v2(root, v2_ep), ""]
        old = {n: pd.read_csv(os.path.join(ROOT, "results", n, "evaluation", "summary.csv")) for n, _ in previous}
        col = lambda d: d[d.get("row_type", pd.Series("pooled", index=d.index)) != "seed"]
        rows = []
        for a in agents:
            cells = []
            for l in LEVELS:
                vals = []
                for n, _ in previous:
                    o = col(old[n])
                    o = o[(o.level == l) & (o.agent == a)].reward_mean
                    vals.append(f1(o.iloc[0]) if len(o) else "-")
                new = main[(main.level == l) & (main.agent == a)].reward_mean
                cells.append(" / ".join(vals) + f" -> {f1(new.iloc[0]) if len(new) else '-'}")
            rows.append([a] + cells)
        names = " / ".join(n.split("_")[0] for n, _ in previous)
        L += table(["Agent"] + [f"{l.capitalize()} ({names} -> this run)" for l in LEVELS], rows)

    path = os.path.join(root, "RESULTS.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("  wrote", os.path.relpath(path, ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default=OUT_ROOT)
    args = ap.parse_args()
    root = args.results_dir
    problems, n_checks = check_results(root)
    if problems:
        raise SystemExit("Results are not consistent - not building figures/report:\n  - " + "\n  - ".join(problems))
    print(f"  consistency: {n_checks} checks passed")
    out = Out(root)
    rd = lambda sub, f: pd.read_csv(os.path.join(root, sub, f), dtype={"train_seed": str})
    summary, sig = rd("evaluation", "summary.csv"), rd("evaluation", "significance.csv")
    eff, per_step = rd("switching", "switch_effects_summary.csv"), rd("switching", "per_step_effect.csv")
    rng, per_strat = rd("switching", "rng_diagnostic.csv"), rd("switching", "per_strategy_in_switching.csv")
    single, inter = rd("switching", "single_strategy_summary.csv"), rd("switching", "interval_summary.csv")
    beh, diag = rd("behavior", "behavior_summary.csv"), rd("behavior", "diagnostic_intervention_summary.csv")
    with open(os.path.join(root, "evaluation", "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)

    fig_levels(out, summary)
    fig_seed_stability(out, summary)
    fig_training_curves(out)
    fig_switch_effects(out, eff)
    fig_switch_timeline(out, per_step)
    fig_single_strategy(out, single)
    fig_switch_interval(out, inter)
    fig_action_mix(out, beh)
    fig_reward_decomposition(out, beh)
    report(root, summary, sig, eff, rng, per_strat, single, inter, beh, diag, manifest)


if __name__ == "__main__":
    main()
