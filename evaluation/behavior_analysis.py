"""
behavior_analysis.py - what do the agents actually do? (run python -m evaluation.evaluate first)

1. Behaviour of every evaluated agent, from results/final/evaluation/episodes.csv (the same
   episodes as the main comparison; each DQN training seed reported separately):
     * action frequencies (all 16 actions, and monitor / block / patch / isolate shares)
     * unnecessary blocking: blocking a host that is visibly NOT vulnerable. Such a host
       cannot be compromised this step; the block only matters if a new vulnerability appears
       during the step (2% per host on easy, 20% on medium / hard)
     * redundant patching: patching a host that is not vulnerable (no effect at all)
     * idle-state activity: share of steps with no visible vulnerability where the agent did
       something other than monitor
     * reward decomposition: reward = damage part + action-cost part + unavailability part
     * server compromise: share of episodes with the server compromised, and mean steps
2. DIAGNOSTIC policy intervention (kept separate - NOT a result of the trained agents):
   each trained model is evaluated again on the same seeds with every unnecessary block
   replaced by "monitor". This tests how much of the gap to Reactive-patch comes from
   unnecessary blocking. The trained models themselves are not changed.

Outputs (results/final/behavior/): behavior_summary.csv, action_frequencies.csv,
diagnostic_intervention_episodes.csv, diagnostic_intervention_summary.csv
"""
import argparse
from dataclasses import replace
import os

import numpy as np
import pandas as pd

from .baselines import Policy
from config import N_HOSTS
from .evaluate import (ACTION_NAMES, OUT_ROOT, evaluate_agents, load_agents, paired_test,
                       write_manifest)
from levels import make_config

EVAL_DIR = os.path.join(OUT_ROOT, "evaluation")
STEPS = 50


def _views(df):
    """Baselines as one row; learned agents pooled ('all') and per training seed."""
    for (level, agent, family), g in df.groupby(["level", "agent", "family"], sort=False):
        if family == "baseline":
            yield level, agent, family, "-", g
        else:
            yield level, agent, family, "all", g
            for s, gs in g.groupby("train_seed", sort=True):
                yield level, agent, family, s, gs


def behavior_tables(ep: pd.DataFrame):
    rows, freq = [], []
    for level, agent, family, seed, g in _views(ep):
        steps = len(g) * STEPS
        n_block = g.n_block.sum()
        rows.append({
            "level": level, "agent": agent, "family": family, "train_seed": seed, "episodes": len(g),
            "share_monitor": g.n_monitor.sum() / steps, "share_block": n_block / steps,
            "share_patch": g.n_patch.sum() / steps, "share_isolate": g.n_isolate.sum() / steps,
            "unnecessary_blocks_per_episode": g.n_block_not_vuln.mean(),
            "unnecessary_block_share_of_steps": g.n_block_not_vuln.sum() / steps,
            "unnecessary_block_share_of_blocks": g.n_block_not_vuln.sum() / n_block if n_block else np.nan,
            "redundant_patches_per_episode": g.n_patch_not_vuln.mean(),
            "idle_steps_per_episode": g.n_idle_steps.mean(),
            "idle_nonmonitor_share": g.n_idle_nonmonitor.sum() / g.n_idle_steps.sum() if g.n_idle_steps.sum() else np.nan,
            "reward_mean": g.reward.mean(), "r_damage_mean": g.r_damage.mean(),
            "r_cost_mean": g.r_cost.mean(), "r_unavail_mean": g.r_unavail.mean(),
            "server_compromised_episode_share": g.server_compromised.mean(),
            "server_compromised_steps_mean": g.server_compromised_steps.mean(),
            "new_compromises_mean": g.new_compromises.mean(),
        })
        freq.append({"level": level, "agent": agent, "family": family, "train_seed": seed,
                     **{name: g[f"a_{name}"].sum() / steps for name in ACTION_NAMES}})
    return pd.DataFrame(rows), pd.DataFrame(freq)


class NoUnnecessaryBlock(Policy):
    """DIAGNOSTIC wrapper: replaces a block of a visibly non-vulnerable host by 'monitor'."""

    def __init__(self, inner: Policy):
        self.inner = inner
        self.name = inner.name + " [diagnostic: no unnecessary blocks]"

    def reset(self, seed=None):
        self.inner.reset(seed)

    def act(self, obs):
        a = self.inner.act(obs)
        if 1 <= a <= N_HOSTS and obs[5 * (a - 1) + 1] < 0.5:
            return 0
        return a


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", default=EVAL_DIR)
    ap.add_argument("--ppo-dir", default=None, help="only used if the evaluation included PPO")
    ap.add_argument("--out", default=os.path.join(OUT_ROOT, "behavior"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ep = pd.read_csv(os.path.join(args.eval_dir, "episodes.csv"), dtype={"train_seed": str})
    summary, freq = behavior_tables(ep)
    summary.to_csv(os.path.join(args.out, "behavior_summary.csv"), index=False)
    freq.to_csv(os.path.join(args.out, "action_frequencies.csv"), index=False)

    # ---- diagnostic intervention on exactly the same episodes ----
    seeds = sorted(int(s) for s in ep.episode_seed.unique())
    # Use exactly the learned agents of the evaluation run (PPO only if it was evaluated there).
    with_ppo = "PPO" in set(ep.family)
    learned = load_agents(include_baselines=False, ppo_dir=args.ppo_dir, verbose=False,
                          include_ppo=with_ppo, require_ppo=with_ppo)
    manifest_agents = learned                       # the unmodified models, as in the evaluation
    diagnostic = [replace(a, name=a.name + " [diagnostic]", policy=NoUnnecessaryBlock(a.policy))
                  for a in learned]
    rows = []
    for level in ep.level.unique():
        rows += evaluate_agents(diagnostic, lambda lv=level: make_config(lv), seeds, {"level": level})
    diag = pd.DataFrame(rows)
    diag.to_csv(os.path.join(args.out, "diagnostic_intervention_episodes.csv"), index=False)

    out = []
    for (level, agent, seed), g in diag.groupby(["level", "agent", "train_seed"], sort=False):
        orig_name = agent.replace(" [diagnostic]", "")
        o = ep[(ep.level == level) & (ep.agent == orig_name) & (ep.train_seed == seed)].set_index("episode_seed")
        d = g.set_index("episode_seed").reindex(o.index)
        rp = ep[(ep.level == level) & (ep.agent == "Reactive-patch")].set_index("episode_seed").reward.reindex(o.index)
        res = paired_test(d.reward, o.reward)
        out.append({"level": level, "agent": orig_name, "train_seed": seed,
                    "original_reward": o.reward.mean(), "diagnostic_reward": d.reward.mean(),
                    "change": res["diff_mean"], "change_ci95_low": res["diff_ci95_low"],
                    "change_ci95_high": res["diff_ci95_high"], "reactive_patch_reward": rp.mean(),
                    "gap_to_reactive_original": o.reward.mean() - rp.mean(),
                    "gap_to_reactive_diagnostic": d.reward.mean() - rp.mean(),
                    "original_cost_part": o.r_cost.mean(), "diagnostic_cost_part": d.r_cost.mean(),
                    "original_damage_part": o.r_damage.mean(), "diagnostic_damage_part": d.r_damage.mean()})
    pd.DataFrame(out).to_csv(os.path.join(args.out, "diagnostic_intervention_summary.csv"), index=False)
    write_manifest(os.path.join(args.out, "manifest.json"), manifest_agents, seeds,
                   {"experiment": "behavior", "source_episodes": os.path.relpath(args.eval_dir, os.path.dirname(args.out))})

    pd.set_option("display.width", 220)
    cols = ["level", "agent", "train_seed", "share_monitor", "share_block", "share_patch",
            "unnecessary_block_share_of_steps", "idle_nonmonitor_share", "r_damage_mean", "r_cost_mean",
            "server_compromised_episode_share"]
    print(summary[cols].round(3).to_string(index=False))
    print("\nDIAGNOSTIC (not a trained-agent result): unnecessary blocks replaced by monitor")
    print(pd.DataFrame(out)[["level", "agent", "train_seed", "original_reward", "diagnostic_reward",
                             "gap_to_reactive_original", "gap_to_reactive_diagnostic"]].round(1).to_string(index=False))
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
