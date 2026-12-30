"""
switching_experiment.py - how do the agents cope when the attacker CHANGES strategy?

Same conditions as evaluate.py: final seed range 20000-20499, raw reward, greedy actions,
matched attacker schedules (matched_attacker.py), identical code path for every agent.

A. Matched no-switch controls (the main switching result)
   Switching level: the strategy changes at steps 16, 31 and 46. For every episode and every
   switch at step s, the agent also plays a CONTROL episode: same seed, same schedule up to
   step s-1, then the pre-switch strategy is kept (that switch and later ones removed).
   Both runs are step-for-step identical before s (checked), so
       switch effect = metric after s (switch run) - metric after s (control run)
   is the causal effect of the switch for that agent, free of time trends (compromises
   accumulate over an episode, which confounded the v1 "after minus before" comparison).
   Metrics per step: reward, new compromises, incremental damage (damage weight of newly
   compromised hosts: server 3, workstation 1) and defensive actions (non-monitor actions).
   Windows: the 5 and the 15 steps starting at the switch. ONLY COMPLETE WINDOWS are used
   (window_slice): with switches at 16, 31, 46 in a 50-step episode, the 5-step window uses
   all three switches and the 15-step window only the switches at 16 and 31 (the switch at 46
   has 5 steps left). The window never reaches the next switch.
   Holm: one family per metric (reward, new compromises, incremental damage, defensive
   actions), each over agents (pooled over training seeds) x windows, all switches combined.
   Per-switch and per-training-seed rows carry unadjusted p-values (descriptive only).
   Interpretation: a CI around 0 means no harm was DETECTED at this sample size. It is not
   evidence that an agent adapts to the new strategy (the agents cannot observe the strategy)
   and not a demonstration of equivalence (no equivalence margin was pre-specified).
B. Reward per active strategy inside switching episodes (descriptive).
C. RNG diagnostic: with the ORIGINAL environment, how often do two agents playing the same
   seed meet different attacker schedules? (Motivates the matched schedules.)
D. Single-strategy evaluation: one attacker strategy for the whole episode, easy-level
   network settings. All four strategies occur during mixed training (baseline in easy and
   medium, noisy in hard, all four in the switching level), so this measures performance
   per strategy, not generalisation to unseen strategies.
E. Sensitivity to the switch interval: 5, 10, 15 (training setting), 25, and 50 (= no switch).

Outputs (results/final/switching/): switch_effects_episodes.csv, switch_effects_summary.csv,
per_step_effect.csv, per_strategy_in_switching.csv, rng_diagnostic.csv,
single_strategy_episodes.csv, single_strategy_summary.csv, interval_episodes.csv,
interval_summary.csv
"""
import argparse
import os
import time
from collections import defaultdict

import numpy as np
import pandas as pd

from config import ATTACKER_PROFILES, SERVER_NAME, EnvConfig
from cyber_env import CyberSecurityEnv
from .evaluate import (FINAL_EPISODES, FINAL_SEED_START, OUT_ROOT, evaluate_agents, holm,
                       load_agents, paired_test, run_episode, summarize, write_manifest)
from levels import make_config
from .matched_attacker import make_matched_env, make_schedule, switch_steps, without_switch_at

STRATEGIES = list(ATTACKER_PROFILES.keys())       # baseline, noisy, stealthy, server_hunter
INTERVALS = [5, 10, 15, 25, 50]                   # 50 = no switch inside a 50-step episode
WINDOWS = [5, 15]
STEP_METRICS = ["reward", "new_compromises", "incremental_damage", "defensive_actions"]


def window_slice(switch_step: int, window: int, horizon: int):
    """0-based slice of the `window` steps starting at the (1-based) switch step, or None if
    the episode ends before the window is complete."""
    start = switch_step - 1
    if start < 0 or start + window > horizon:
        return None
    return slice(start, start + window)


def play_trace(env, policy, seed, schedule):
    """Run one episode; return per-step arrays of the STEP_METRICS and the strategies."""
    cfg = env.config
    rec = {m: [] for m in STEP_METRICS}
    strategies = []

    def cb(step, action, reward, info, obs_before):
        rec["reward"].append(reward)
        rec["new_compromises"].append(len(info["new_compromises"]))
        rec["incremental_damage"].append(sum(cfg.damage_server if h == SERVER_NAME else cfg.damage_workstation
                                             for h in info["new_compromises"]))
        rec["defensive_actions"].append(int(action != 0))
        strategies.append(info["attacker_strategy"])
    run_episode(env, policy, seed, schedule=schedule, step_callback=cb)
    return {m: np.asarray(v, dtype=float) for m, v in rec.items()}, strategies


def part_a_b(agents, seeds):
    cfg = make_config("switching")
    horizon = cfg.max_episode_steps
    ep_rows, step_rows, strat_rows = [], [], []
    for agent in agents:
        env = make_matched_env(make_config("switching"))
        diff_first = {m: np.zeros((len(seeds), horizon)) for m in ("reward", "new_compromises")}
        strat_sum, strat_n = defaultdict(float), defaultdict(int)
        for i, seed in enumerate(seeds):
            schedule = make_schedule(cfg, seed)
            sw, strategies = play_trace(env, agent.policy, seed, schedule)
            assert strategies == schedule, "agent did not meet the scheduled attacker"
            for t, name in enumerate(strategies):
                strat_sum[name] += sw["reward"][t]
                strat_n[name] += 1
            for k, s in enumerate(switch_steps(schedule)):
                ctl, _ = play_trace(env, agent.policy, seed, without_switch_at(schedule, s))
                for m in STEP_METRICS:      # matched by construction: identical before the switch
                    if not np.array_equal(sw[m][:s - 1], ctl[m][:s - 1]):
                        raise AssertionError(f"switch and control runs differ before step {s} "
                                             f"({agent.name}, seed {seed}, {m})")
                if k == 0:
                    for m in diff_first:
                        diff_first[m][i] = sw[m] - ctl[m]
                row = {"agent": agent.name, "family": agent.family, "train_seed": agent.train_seed,
                       "episode_seed": seed, "switch_no": k + 1, "switch_step": s,
                       "from_strategy": schedule[s - 2], "to_strategy": schedule[s - 1]}
                for w in WINDOWS:
                    a = window_slice(s, w, horizon)
                    for m in STEP_METRICS:          # incomplete window -> NaN (excluded)
                        row[f"{m}_w{w}_switch"] = sw[m][a].mean() if a else np.nan
                        row[f"{m}_w{w}_control"] = ctl[m][a].mean() if a else np.nan
                        row[f"{m}_w{w}_effect"] = sw[m][a].mean() - ctl[m][a].mean() if a else np.nan
                b = slice(max(0, s - 1 - 5), s - 1)
                for m in STEP_METRICS:
                    row[f"{m}_before5"] = sw[m][b].mean()
                ep_rows.append(row)
        env.close()
        base = {"agent": agent.name, "family": agent.family, "train_seed": agent.train_seed}
        for t in range(horizon):
            step_rows.append({**base, "step": t + 1,
                              **{f"{m}_effect_switch1": diff_first[m][:, t].mean() for m in diff_first}})
        for name in STRATEGIES:
            if strat_n[name]:
                strat_rows.append({**base, "strategy": name, "steps": strat_n[name],
                                   "reward_per_step": strat_sum[name] / strat_n[name]})
    return pd.DataFrame(ep_rows), pd.DataFrame(step_rows), pd.DataFrame(strat_rows)


def summarize_effects(ep: pd.DataFrame) -> pd.DataFrame:
    """Mean switch effect with 95% CI over episodes and a paired test (switch vs control),
    for each agent pooled over training seeds and for each training seed, per switch and
    over all switches (average of the episode's switch effects). Holm over the pooled,
    all-switches rows (the headline family)."""
    rows = []
    views = [("all", ep)] + [(f"#{k} (step {s})", g) for (k, s), g in ep.groupby(["switch_no", "switch_step"])]
    for switch_label, g in views:
        for (agent, family), ga in g.groupby(["agent", "family"], sort=False):
            groups = [("all", ga)] if family == "baseline" else \
                [("all", ga)] + [(s, gs) for s, gs in ga.groupby("train_seed", sort=True)]
            for seed_label, gs in groups:
                # one value per episode: average over training seeds and over switches
                for w in WINDOWS:
                    gw = gs.dropna(subset=[f"reward_w{w}_switch"])          # complete windows only
                    if gw.empty:
                        continue
                    per_ep = gw.groupby("episode_seed").mean(numeric_only=True)
                    used = sorted(gw.switch_step.unique())
                    for m in STEP_METRICS:
                        res = paired_test(per_ep[f"{m}_w{w}_switch"], per_ep[f"{m}_w{w}_control"])
                        rows.append({"switch": switch_label, "agent": agent, "family": family,
                                     "train_seed": seed_label, "window": w, "metric": m,
                                     "switch_steps_used": " ".join(map(str, used)),
                                     "switch_mean": per_ep[f"{m}_w{w}_switch"].mean(),
                                     "control_mean": per_ep[f"{m}_w{w}_control"].mean(),
                                     "effect": res["diff_mean"], "ci95_low": res["diff_ci95_low"],
                                     "ci95_high": res["diff_ci95_high"], "p_ttest": res["p_ttest"],
                                     "n_episodes": res["n"]})
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    out["holm_family"] = ""
    out["holm_family_size"] = np.nan
    for m in STEP_METRICS:      # one Holm family per metric: agents (pooled) x windows, all switches
        fam = (out.switch == "all") & (out.train_seed == "all") & (out.metric == m)
        out.loc[fam, "p_holm"] = holm(out.loc[fam, "p_ttest"])
        out.loc[fam, "holm_family"] = f"switch effect on {m}: all agents (pooled) x windows {WINDOWS}, all switches"
        out.loc[fam, "holm_family_size"] = int(fam.sum())
    return out


def part_c_rng_diagnostic(agents, seeds):
    """Original environment (unmodified): compare each agent's attacker schedule with the
    Reactive-patch schedule on the same seed."""
    ref = next(a for a in agents if a.name == "Reactive-patch")
    def schedules(agent):
        env = CyberSecurityEnv(config=make_config("switching"))
        out = []
        for s in seeds:
            seq = []
            run_episode(env, agent.policy, s, step_callback=lambda st, a, r, inf, o: seq.append(inf["attacker_strategy"]))
            out.append(tuple(seq))
        return out
    ref_s = schedules(ref)
    rows = []
    for agent in agents:
        if agent is ref:
            continue
        sched = schedules(agent)
        rows.append({"agent": agent.name, "train_seed": agent.train_seed, "episodes": len(seeds),
                     "share_schedule_differs_from_reactive_patch_ORIGINAL_ENV": np.mean([a != b for a, b in zip(sched, ref_s)]),
                     "share_differs_MATCHED_ENV": 0.0})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=FINAL_EPISODES)
    ap.add_argument("--seed-start", type=int, default=FINAL_SEED_START)
    ap.add_argument("--ppo-dir", default=None)
    ap.add_argument("--require-ppo", action="store_true")
    ap.add_argument("--no-ppo", action="store_true", help="baselines + DQN only")
    ap.add_argument("--out", default=os.path.join(OUT_ROOT, "switching"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    print(f"Episode seeds {seeds[0]}-{seeds[-1]}")
    print("Loading agents...")
    agents = load_agents(ppo_dir=args.ppo_dir, require_ppo=args.require_ppo, include_ppo=not args.no_ppo)
    save = lambda df, name: df.to_csv(os.path.join(args.out, name), index=False)

    t0 = time.time()
    ep, steps, strat = part_a_b(agents, seeds)
    save(ep, "switch_effects_episodes.csv")
    effects = summarize_effects(ep)
    save(effects, "switch_effects_summary.csv")
    save(steps, "per_step_effect.csv")
    save(strat, "per_strategy_in_switching.csv")
    print(f"  A/B matched switch controls done ({time.time() - t0:.0f}s)")

    t0 = time.time()
    save(part_c_rng_diagnostic(agents, seeds), "rng_diagnostic.csv")
    print(f"  C RNG diagnostic done ({time.time() - t0:.0f}s)")

    t0 = time.time()
    rows = []
    for strat_name in STRATEGIES:
        rows += evaluate_agents(agents, lambda s=strat_name: EnvConfig(attacker_mode="fixed", attacker_strategy=s),
                                seeds, {"strategy": strat_name})
    single = pd.DataFrame(rows)
    save(single, "single_strategy_episodes.csv")
    save(summarize(single, ["strategy"]), "single_strategy_summary.csv")
    print(f"  D single-strategy evaluation done ({time.time() - t0:.0f}s)")

    t0 = time.time()
    rows = []
    for iv in INTERVALS:
        rows += evaluate_agents(agents, lambda i=iv: EnvConfig(attacker_mode="switching", switch_interval=i),
                                seeds, {"switch_interval": iv})
    inter = pd.DataFrame(rows)
    save(inter, "interval_episodes.csv")
    save(summarize(inter, ["switch_interval"]), "interval_summary.csv")
    print(f"  E switch intervals done ({time.time() - t0:.0f}s)")
    write_manifest(os.path.join(args.out, "manifest.json"), agents, seeds,
                   {"experiment": "switching", "windows": WINDOWS, "intervals": INTERVALS,
                    "strategies": STRATEGIES})

    pd.set_option("display.width", 220)
    head = effects[(effects.switch == "all") & (effects.train_seed == "all") & (effects.window == 5)]
    print("\n=== A. Switch effect (switch run - matched control), 5 steps after each switch, all switches ===")
    print(head.pivot(index="agent", columns="metric", values="effect").round(3).to_string())
    print("\n=== C. Share of episodes whose attacker schedule differs from Reactive-patch's (original env) ===")
    print(pd.read_csv(os.path.join(args.out, "rng_diagnostic.csv")).round(3).to_string(index=False))
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
