"""
evaluate.py - final, fair evaluation of the six baselines and the trained agents
(final Mixed DQN, and PPO once its final models exist) on easy / medium / hard / switching.

Evaluation conditions (identical for every agent, baselines and learned agents alike)
  * Episode seeds: the FINAL range 20000-20499 (500 episodes per level, `--seed-start`,
    `--episodes`): the fixed final comparison set, used for every agent and experiment.
    Other ranges: the notebook used 0-99, the teammates' evaluations 1000-1099, the
    first version of this script and the review diagnostics 0-499 (kept in
    results/v1_original/ for comparison).
  * Episode k of a level: env.reset(seed=k) and the attacker-strategy schedule drawn from
    the same seed by matched_attacker.py (so every agent meets the same attacker; see the
    shared-RNG note there). For fixed-strategy levels this is identical to the original env.
  * Raw environment reward (no ScaleReward), greedy actions (deterministic=True), CPU.
  * Agents see only the 26 visible features; info[...] is used for logging only.

Models (strict discovery - ambiguous or incomplete model sets are rejected)
  * DQN: Final_Mixed_Models/dqn_mixed_final1m_1000000_seed{42,123,456}.zip, nothing else.
  * PPO: <dir>/ppo_mix_seed_{42,123,456}.zip (the names train_ppo.py writes) in
    results/ppo_mix/models/ or Final_PPO_Models/, or --ppo-dir. If no PPO folder holds
    models, PPO is reported as "not available"; --require-ppo turns that into an error.

Statistics (see summarize() / paired_tests())
  * Episode-level uncertainty: 95% CI of the mean over the 500 evaluation episodes.
  * Training-seed variability: the three per-seed means, their SD and range, and a t-based
    95% interval over the 3 seeds (df = 2, therefore very wide - reported, not hidden).
  * Paired comparisons on identical episodes: paired t-test and Wilcoxon signed-rank,
    Holm-corrected over the whole family of comparisons.

Outputs (results/final/evaluation/): episodes.csv, summary.csv, significance.csv, manifest.json
"""
import argparse
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .baselines import Policy, make_baselines
from config import HOST_NAMES, N_ACTIONS, N_HOSTS, SERVER_NAME
from levels import make_config
from .matched_attacker import ScheduledAttacker, make_matched_env, make_schedule, switch_steps

try:
    from scipy import stats as _scipy_stats
except ImportError:          # statistics fall back to a normal approximation (flagged in output)
    _scipy_stats = None

LEVELS = ["easy", "medium", "hard", "switching"]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_ROOT = os.path.join(ROOT, "results", "final")

FINAL_SEED_START = 20_000            # fixed final comparison set (see docstring)
FINAL_EPISODES = 500
REQUIRED_TRAIN_SEEDS = (42, 123, 456)

DQN_DIR = os.path.join(ROOT, "Final_Mixed_Models")
DQN_PATTERN = r"dqn_mixed_final1m_1000000_seed(\d+)\.zip"
PPO_DIRS = [os.path.join(ROOT, "results", "ppo_mix", "models"), os.path.join(ROOT, "Final_PPO_Models")]
PPO_PATTERN = r"ppo_mix_seed_(\d+)\.zip"
EXPECTED_TIMESTEPS = 1_000_000

ACTION_NAMES = ["monitor"] + [f"{k}_{h}" for k in ("block", "patch", "isolate") for h in HOST_NAMES]


# --------------------------------------------------------------------------------------
# Agents and strict model discovery
# --------------------------------------------------------------------------------------
class ModelDiscoveryError(RuntimeError):
    pass


class SB3Policy(Policy):
    """A trained Stable-Baselines3 model in the baselines.Policy interface (greedy action)."""

    def __init__(self, model, name: str):
        self.model = model
        self.name = name

    def act(self, obs):
        action, _ = self.model.predict(obs, deterministic=True)
        return int(action)


@dataclass
class Agent:
    name: str                 # display name, e.g. "DQN (mixed)"
    family: str               # "baseline" | "DQN" | "PPO"
    train_seed: str           # "42" ... for learned agents, "-" for baselines
    policy: Policy
    info: Dict[str, object] = field(default_factory=dict)   # file, md5, timesteps (manifest)


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_models(folder: str, pattern: str, required_seeds: Sequence[int] = REQUIRED_TRAIN_SEEDS,
                    label: str = "model") -> Dict[int, str]:
    """Map training seed -> model file. Every .zip in `folder` must match `pattern` exactly;
    unexpected files (e.g. checkpoints), duplicate seeds and missing seeds are errors."""
    if not os.path.isdir(folder):
        raise ModelDiscoveryError(f"{label}: folder not found: {folder}")
    zips = sorted(f for f in os.listdir(folder) if f.lower().endswith(".zip"))
    found: Dict[int, str] = {}
    problems = []
    for f in zips:
        m = re.fullmatch(pattern, f)
        if not m:
            problems.append(f"unexpected file '{f}' (expected names matching {pattern}; "
                            "move checkpoints / other runs out of this folder)")
            continue
        seed = int(m.group(1))
        if seed in found:
            problems.append(f"two files for training seed {seed}: '{os.path.basename(found[seed])}' and '{f}'")
            continue
        found[seed] = os.path.join(folder, f)
    missing = sorted(set(required_seeds) - set(found))
    extra = sorted(set(found) - set(required_seeds))
    if missing:
        problems.append(f"missing training seeds {missing}")
    if extra:
        problems.append(f"unexpected training seeds {extra} (required: {list(required_seeds)})")
    if problems:
        raise ModelDiscoveryError(f"{label} models in {folder}:\n  - " + "\n  - ".join(problems))
    return {s: found[s] for s in required_seeds}


def find_ppo_folder(explicit: Optional[str]) -> Optional[str]:
    """The PPO model folder: --ppo-dir if given, else the single default folder holding .zip
    files. Two default folders with models is ambiguous and rejected."""
    if explicit:
        return explicit
    candidates = [d for d in PPO_DIRS if os.path.isdir(d) and any(f.endswith(".zip") for f in os.listdir(d))]
    if len(candidates) > 1:
        raise ModelDiscoveryError(f"PPO models found in several folders {candidates}; pass --ppo-dir")
    return candidates[0] if candidates else None


def _load_learned(algo_cls, family: str, name: str, seed_paths: Dict[int, str], verbose: bool) -> List[Agent]:
    from config import OBS_SIZE
    agents = []
    for seed, path in seed_paths.items():
        model = algo_cls.load(path, device="cpu")
        if model.observation_space.shape != (OBS_SIZE,) or model.action_space.n != N_ACTIONS:
            raise ModelDiscoveryError(f"{path}: spaces {model.observation_space} / {model.action_space} "
                                      f"do not match the environment (26 obs, 16 actions)")
        rollout = rollout_size(model)
        status = training_budget_status(int(model.num_timesteps), EXPECTED_TIMESTEPS, rollout)
        info = {"file": os.path.relpath(path, ROOT).replace("\\", "/"), "md5": md5(path),
                "num_timesteps": int(model.num_timesteps), "algorithm": algo_cls.__name__,
                "rollout_size": rollout, "budget_status": status}
        if not status.startswith("matched"):
            print(f"  WARNING: {info['file']}: {status}")
        agents.append(Agent(name, family, str(seed), SB3Policy(model, f"{name} seed {seed}"), info))
        if verbose:
            print(f"  loaded {family:3s} seed {seed:>3}: {info['file']} ({model.num_timesteps:,} steps)")
    return agents


def rollout_size(model) -> int:
    """Granularity at which training can stop: on-policy algorithms (PPO) always finish the
    current rollout of n_steps x n_envs steps; off-policy DQN stops at the exact step."""
    n_steps = getattr(model, "n_steps", None)
    return int(n_steps * getattr(model, "n_envs", 1)) if n_steps else 1


def training_budget_status(num_timesteps: int, expected: int, rollout: int) -> str:
    """'matched ...' when the model was trained for the expected budget, allowing for the
    last rollout being completed (num_timesteps in [expected, expected + rollout))."""
    if num_timesteps == expected:
        return f"matched (exactly {num_timesteps:,} steps)"
    if rollout > 1 and expected < num_timesteps < expected + rollout:
        return (f"matched ({num_timesteps:,} steps = {expected:,} requested, rounded up to "
                f"{num_timesteps // rollout} complete rollouts of {rollout:,} steps; "
                f"+{100 * (num_timesteps - expected) / expected:.2f}%)")
    return (f"NOT budget-matched: {num_timesteps:,} steps vs {expected:,} expected "
            f"(rollout size {rollout:,})")


def load_agents(include_baselines: bool = True, ppo_dir: Optional[str] = None,
                require_ppo: bool = False, dqn_dir: str = DQN_DIR, verbose: bool = True,
                include_ppo: bool = True) -> List[Agent]:
    """Six baselines + final Mixed DQN (3 seeds, required) + PPO (3 seeds, if available and
    include_ppo). Every learned agent is evaluated by exactly the same code path."""
    agents: List[Agent] = []
    if include_baselines:
        for name, pol in make_baselines().items():
            agents.append(Agent(name, "baseline", "-", pol))

    from stable_baselines3 import DQN, PPO   # imported here: baselines work without SB3

    agents += _load_learned(DQN, "DQN", "DQN (mixed)",
                            discover_models(dqn_dir, DQN_PATTERN, label="DQN"), verbose)
    if not include_ppo:
        if require_ppo:
            raise ModelDiscoveryError("--require-ppo and --no-ppo are contradictory")
        if verbose:
            print("  PPO: excluded on request (--no-ppo)")
        return agents
    folder = find_ppo_folder(ppo_dir)
    if folder is None:
        if require_ppo:
            raise ModelDiscoveryError("PPO required (--require-ppo) but no PPO model folder found")
        if verbose:
            print("  PPO: not available (no final models yet) - evaluated agents: baselines + DQN")
    else:
        agents += _load_learned(PPO, "PPO", "PPO (mixed)",
                                discover_models(folder, PPO_PATTERN, label="PPO"), verbose)
    return agents


# --------------------------------------------------------------------------------------
# One episode, with behaviour counters
# --------------------------------------------------------------------------------------
def _host_weight(name: str, cfg) -> float:
    return cfg.damage_server if name == SERVER_NAME else cfg.damage_workstation


def run_episode(env, policy: Policy, seed: int, schedule: Optional[Sequence[str]] = None,
                step_callback: Optional[Callable[[int, int, float, dict, np.ndarray], None]] = None) -> dict:
    """Play one episode with env.reset(seed=seed). If env uses a ScheduledAttacker, the
    schedule (default: drawn from the seed) is installed first.
    step_callback(step, action, reward, info, obs_before) is called after every step."""
    cfg = env.config
    seed = int(seed)                       # gymnasium requires a Python int (not numpy.int64)
    if isinstance(env.attacker, ScheduledAttacker):
        schedule = list(schedule) if schedule is not None else make_schedule(cfg, seed)
        env.attacker.set_schedule(schedule)
    obs, info = env.reset(seed=seed)
    policy.reset(seed)
    tot = dict(reward=0.0, damage=0.0, action_cost=0.0, unavailable=0.0,
               new_compromises=0, incremental_damage=0.0, server_compromised_steps=0,
               n_block_not_vuln=0, n_patch_not_vuln=0, n_idle_steps=0, n_idle_nonmonitor=0)
    counts = np.zeros(N_ACTIONS, dtype=int)
    strategies = []
    step, done = 0, False
    while not done:
        action = int(policy.act(obs))
        vulnerable = [obs[5 * i + 1] >= 0.5 for i in range(N_HOSTS)]
        if action != 0:
            kind, host = (action - 1) // N_HOSTS, (action - 1) % N_HOSTS
            if kind == 0 and not vulnerable[host]:
                tot["n_block_not_vuln"] += 1
            if kind == 1 and not vulnerable[host]:
                tot["n_patch_not_vuln"] += 1
        if not any(vulnerable):
            tot["n_idle_steps"] += 1
            tot["n_idle_nonmonitor"] += int(action != 0)
        counts[action] += 1
        obs_before = obs
        obs, reward, terminated, truncated, info = env.step(action)
        step += 1
        tot["reward"] += reward
        tot["damage"] += info["security_damage"]
        tot["action_cost"] += info["action_cost"]
        tot["unavailable"] += info["unavailable_count"]
        tot["new_compromises"] += len(info["new_compromises"])
        tot["incremental_damage"] += sum(_host_weight(h, cfg) for h in info["new_compromises"])
        tot["server_compromised_steps"] += int(info["server_compromised"])
        strategies.append(info["attacker_strategy"])
        if step_callback is not None:
            step_callback(step, action, reward, info, obs_before)
        done = terminated or truncated
    out = {**tot,
           "r_damage": -cfg.w_damage * tot["damage"],
           "r_cost": -cfg.w_cost * tot["action_cost"],
           "r_unavail": -cfg.w_unavail * tot["unavailable"],
           "server_compromised": int(tot["server_compromised_steps"] > 0),
           "hosts_compromised_end": int(sum(info["true_compromised"])),
           "start_strategy": strategies[0],
           "n_switches": len(switch_steps(strategies)),
           "n_monitor": int(counts[0]),
           "n_block": int(counts[1:1 + N_HOSTS].sum()),
           "n_patch": int(counts[1 + N_HOSTS:1 + 2 * N_HOSTS].sum()),
           "n_isolate": int(counts[1 + 2 * N_HOSTS:].sum())}
    out.update({f"a_{ACTION_NAMES[i]}": int(counts[i]) for i in range(N_ACTIONS)})
    return out


def evaluate_agents(agents: List[Agent], config_factory: Callable[[], object], seeds: Sequence[int],
                    tag: Dict[str, object]) -> List[dict]:
    """Every agent plays the same seeds, in the same (matched-attacker) environment."""
    rows = []
    for agent in agents:
        env = make_matched_env(config_factory())
        for s in seeds:
            res = run_episode(env, agent.policy, s)
            rows.append({**tag, "agent": agent.name, "family": agent.family,
                         "train_seed": agent.train_seed, "episode_seed": s, **res})
        env.close()
    return rows


# --------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------
METRICS = ["damage", "action_cost", "unavailable", "new_compromises", "server_compromised",
           "r_damage", "r_cost", "r_unavail"]


def t_quantile(df: int) -> float:
    if _scipy_stats is not None:
        return float(_scipy_stats.t.ppf(0.975, df))
    return 1.96 if df >= 30 else {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}.get(df, 2.262)


def ci95_half(x) -> float:
    x = np.asarray(x, dtype=float)
    if x.size < 2:
        return float("nan")
    return t_quantile(x.size - 1) * x.std(ddof=1) / math.sqrt(x.size)


MAX_SCALE = 360          # covers averages over 1-3 models, windows of 5/15 steps and up to 3 switches


def exact_differences(d, max_scale: int = MAX_SCALE, tol: float = 1e-6):
    """Differences as exact integers when they are rationals with a small common denominator.

    Rewards are integers, so a per-episode average over k trained models is a multiple of 1/k, and
    its floating-point value carries rounding error: two differences that are equal (or zero) in exact
    arithmetic can differ in the last bits, which breaks the tie / zero handling of the Wilcoxon test.
    Returns the integer array round(d * s) for the smallest scale s <= max_scale that makes every value
    an integer (within tol), or None if there is no such scale. The Wilcoxon test is invariant to
    multiplying all differences by s > 0, so only the tie / zero structure is affected."""
    d = np.asarray(d, dtype=float)
    for s in range(1, max_scale + 1):
        x = d * s
        r = np.round(x)
        if np.all(np.abs(x - r) <= tol):
            return r.astype(np.int64)
    return None


def wilcoxon_p(d) -> float:
    """Two-sided Wilcoxon signed-rank p-value on exact (integer-scaled) differences where possible;
    zero differences are dropped (scipy's default zero_method='wilcox')."""
    if _scipy_stats is None:
        return float("nan")
    exact = exact_differences(d)
    x = exact if exact is not None else np.asarray(d, dtype=float)
    if np.all(x == 0):
        return 1.0
    return float(_scipy_stats.wilcoxon(x).pvalue)


def paired_test(a, b) -> dict:
    """Paired comparison of two arrays measured on the same episodes (a - b).
    Handles the degenerate cases explicitly (the v1 fallback reported p = 0 when all
    differences were 0):  all differences 0 -> p = 1;  constant non-zero difference -> p = 0.
    The Wilcoxon test uses exact integer-scaled differences (exact_differences), so ties and
    zero differences are recognised despite floating-point rounding of averages."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    exact = exact_differences(d)
    if exact is not None:                       # exact zero / constant detection as well
        zero, const = bool(np.all(exact == 0)), bool(np.all(exact == exact[0]))
    else:
        zero, const = bool(np.all(d == 0)), bool(np.all(d == d[0]))
    n = d.size
    out = {"n": n, "diff_mean": d.mean() if n else float("nan")}
    half = ci95_half(d)
    out["diff_ci95_low"], out["diff_ci95_high"] = out["diff_mean"] - half, out["diff_mean"] + half
    if n < 2:
        out.update(p_ttest=float("nan"), p_wilcoxon=float("nan"), method="n<2")
        return out
    if zero:
        out.update(p_ttest=1.0, p_wilcoxon=1.0, method="identical")
        return out
    if const:
        out.update(p_ttest=0.0, p_wilcoxon=wilcoxon_p(d), method="constant difference")
        return out
    if _scipy_stats is not None:
        out["p_ttest"] = float(_scipy_stats.ttest_1samp(d, 0.0).pvalue)
        out["p_wilcoxon"] = wilcoxon_p(d)                            # zero differences dropped
        out["method"] = ("paired t + Wilcoxon on exact scaled differences (scipy)" if exact is not None
                         else "paired t + Wilcoxon (scipy)")
    else:
        z = abs(d.mean()) / (d.std(ddof=1) / math.sqrt(n))
        out["p_ttest"] = math.erfc(z / math.sqrt(2))                    # two-sided normal approx.
        out["p_wilcoxon"] = float("nan")
        out["method"] = "normal approximation (scipy not installed)"
    return out


def holm(pvalues) -> np.ndarray:
    """Holm step-down adjusted p-values (NaN entries are ignored and stay NaN)."""
    p = np.asarray(pvalues, dtype=float)
    adj = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.where(ok)[0]
    if idx.size == 0:
        return adj
    order = idx[np.argsort(p[idx], kind="mergesort")]
    m = order.size
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def summarize(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    """One row per (group, agent) plus, for learned agents, one row per training seed.

    row_type   'baseline' | 'pooled' (learned agent, all seeds) | 'seed' (one trained model)
    reward_mean    mean episode reward (pooled: mean over all model x episode runs
                   = mean of the per-seed means, since every seed plays the same episodes)
    sd_runs        SD over every single run. Pooled rows: all n_models x n_episodes runs
                   (mixes episode-to-episode AND model-to-model differences). Baseline / seed
                   rows: the n_episodes runs (identical to sd_episodes).
    sd_episodes    SD over the n_episodes evaluation episodes of the per-episode value.
                   Pooled rows: per-episode AVERAGE of the trained models (seed-averaged);
                   baseline / seed rows: the episode reward itself.
    episode_ci95   95% CI half-width of the mean over evaluation episodes, computed from exactly
                   the sd_episodes population (t-quantile * sd_episodes / sqrt(n_episodes)).
                   It covers uncertainty from the finite set of evaluation episodes ONLY.
    seed_sd / seed_min / seed_max / seed_ci95_t2   (pooled rows only)
                   variability ACROSS TRAINING SEEDS: SD and range of the per-seed means, and a
                   t-interval with df = n_seeds - 1 (= 2, t = 4.30 for three seeds).
    """
    rows = []
    for keys, g in df.groupby(group_cols + ["agent", "family"], sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        base = dict(zip(group_cols + ["agent", "family"], keys))
        metric_means = {f"{m}_mean": g[m].mean() for m in METRICS if m in g}
        if base["family"] == "baseline":
            rows.append({**base, "row_type": "baseline", "train_seed": "-", "n_episodes": len(g),
                         "reward_mean": g.reward.mean(), "sd_runs": g.reward.std(ddof=1),
                         "sd_episodes": g.reward.std(ddof=1), "episode_ci95": ci95_half(g.reward),
                         **metric_means})
            continue
        per_ep = g.groupby("episode_seed")["reward"].mean()
        seed_means = g.groupby("train_seed")["reward"].mean()
        k = seed_means.size
        rows.append({**base, "row_type": "pooled", "train_seed": "all", "n_episodes": per_ep.size,
                     "n_train_seeds": k, "reward_mean": g.reward.mean(),
                     "sd_runs": g.reward.std(ddof=1), "sd_episodes": per_ep.std(ddof=1),
                     "episode_ci95": ci95_half(per_ep),
                     "seed_sd": seed_means.std(ddof=1) if k > 1 else float("nan"),
                     "seed_min": seed_means.min(), "seed_max": seed_means.max(),
                     "seed_ci95_t2": t_quantile(k - 1) * seed_means.std(ddof=1) / math.sqrt(k) if k > 1 else float("nan"),
                     **metric_means})
        for s, gs in g.groupby("train_seed", sort=True):
            rows.append({**base, "row_type": "seed", "train_seed": s, "n_episodes": len(gs),
                         "reward_mean": gs.reward.mean(), "sd_runs": gs.reward.std(ddof=1),
                         "sd_episodes": gs.reward.std(ddof=1), "episode_ci95": ci95_half(gs.reward),
                         **{f"{m}_mean": gs[m].mean() for m in METRICS if m in gs}})
    return pd.DataFrame(rows)


HOLM_FAMILIES = {
    "primary": "each learned agent (per-episode average of its trained models) vs every baseline, "
               "plus learned vs learned (DQN vs PPO), over all levels / settings in the file",
    "per-seed": "each trained model separately vs every baseline, over all levels / settings in the file",
}


def paired_tests(df: pd.DataFrame, group_cols: List[str], learned=("DQN", "PPO")) -> pd.DataFrame:
    """Paired comparisons on identical episodes, two Holm families:

    'primary'  each learned agent (per-episode average of its 3 models) vs every baseline,
               and learned vs learned (DQN vs PPO). Holm over ALL primary tests in the file.
               `seeds_better` = how many of the 3 trained models beat the comparator's mean.
    'per-seed' each trained model separately vs every baseline. Holm over all per-seed tests.
    diff = agent - comparator (positive = agent better)."""
    rows = []
    for keys, g in df.groupby(group_cols, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        tag = dict(zip(group_cols, keys))
        per_ep = g.groupby(["agent", "family", "episode_seed"])["reward"].mean()
        agents = list(dict.fromkeys(zip(g.agent, g.family)))
        learned_agents = [a for a in agents if a[1] in learned]
        for i, (a_name, a_fam) in enumerate(learned_agents):
            a = per_ep.loc[(a_name, a_fam)]
            seed_means = g[g.agent == a_name].groupby("train_seed")["reward"].mean()
            comparators = [c for c in agents if c[1] == "baseline"] + learned_agents[i + 1:]
            for (b_name, b_fam) in comparators:
                b = per_ep.loc[(b_name, b_fam)].reindex(a.index)
                res = paired_test(a.to_numpy(), b.to_numpy())
                rows.append({**tag, "family_test": "primary", "agent": a_name, "train_seed": "all",
                             "vs": b_name, **res,
                             "seeds_better": f"{int((seed_means > b.mean()).sum())}/{seed_means.size}"})
            for s, gs in g[g.agent == a_name].groupby("train_seed", sort=True):
                a_s = gs.set_index("episode_seed")["reward"]
                for (b_name, b_fam) in [c for c in agents if c[1] == "baseline"]:
                    b = per_ep.loc[(b_name, b_fam)].reindex(a_s.index)
                    rows.append({**tag, "family_test": "per-seed", "agent": a_name, "train_seed": s,
                                 "vs": b_name, **paired_test(a_s.to_numpy(), b.to_numpy()),
                                 "seeds_better": ""})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    for fam in out.family_test.unique():
        m = out.family_test == fam
        out.loc[m, "p_ttest_holm"] = holm(out.loc[m, "p_ttest"])
        out.loc[m, "p_wilcoxon_holm"] = holm(out.loc[m, "p_wilcoxon"])
        out.loc[m, "holm_family_size"] = int(m.sum())
        out.loc[m, "holm_family"] = HOLM_FAMILIES[fam]
    out["significant_holm_5pct"] = out.p_ttest_holm < 0.05
    out["agent_better"] = out.diff_mean > 0
    return out


# --------------------------------------------------------------------------------------
# Manifest (what exactly was evaluated, under which conditions)
# --------------------------------------------------------------------------------------
def package_versions() -> Dict[str, str]:
    versions = {"python": platform.python_version()}
    for mod in ("numpy", "pandas", "gymnasium", "torch", "stable_baselines3", "scipy", "matplotlib"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            versions[mod] = "not installed"
    return versions


def git_state() -> Dict[str, str]:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return {"commit": commit, "uncommitted_changes": bool(dirty)}
    except Exception:
        return {"commit": "unknown", "uncommitted_changes": "unknown"}


EVALUATION_CONDITIONS = {"reward": "raw (unscaled)", "actions": "greedy / deterministic=True",
                         "device": "cpu", "attacker": "matched schedule (matched_attacker.py)",
                         "observation": "26 visible features only",
                         "max_episode_steps": make_config("easy").max_episode_steps}


def write_manifest(path: str, agents: List[Agent], seeds: Sequence[int], extra: dict) -> None:
    req = os.path.join(ROOT, "requirements.txt")
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "episode_seeds": {"first": int(seeds[0]), "last": int(seeds[-1]), "count": len(seeds)},
        "conditions": EVALUATION_CONDITIONS,
        "requirements_md5": md5(req) if os.path.exists(req) else None,
        "agents": [{"name": a.name, "family": a.family, "train_seed": a.train_seed, **a.info} for a in agents],
        "ppo_available": any(a.family == "PPO" for a in agents),
        "packages": package_versions(), "git": git_state(), **extra,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=FINAL_EPISODES)
    ap.add_argument("--seed-start", type=int, default=FINAL_SEED_START)
    ap.add_argument("--levels", nargs="+", default=LEVELS, choices=LEVELS)
    ap.add_argument("--ppo-dir", default=None, help="folder with ppo_mix_seed_{42,123,456}.zip")
    ap.add_argument("--require-ppo", action="store_true", help="fail if PPO models are not found")
    ap.add_argument("--no-ppo", action="store_true", help="evaluate baselines + DQN only")
    ap.add_argument("--out", default=os.path.join(OUT_ROOT, "evaluation"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    print(f"Episode seeds {seeds[0]}-{seeds[-1]} ({len(seeds)} per level)")
    print("Loading agents...")
    agents = load_agents(ppo_dir=args.ppo_dir, require_ppo=args.require_ppo, include_ppo=not args.no_ppo)

    rows = []
    for level in args.levels:
        t0 = time.time()
        rows += evaluate_agents(agents, lambda lv=level: make_config(lv), seeds, {"level": level})
        print(f"  {level:9s} done ({len(agents)} agent runs x {len(seeds)} episodes, {time.time() - t0:.0f}s)")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "episodes.csv"), index=False)
    summary = summarize(df, ["level"])
    summary.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    sig = paired_tests(df, ["level"])
    sig.to_csv(os.path.join(args.out, "significance.csv"), index=False)
    write_manifest(os.path.join(args.out, "manifest.json"), agents, seeds,
                   {"experiment": "evaluation", "levels": args.levels})

    pd.set_option("display.width", 220)
    for level in args.levels:
        s = summary[summary.level == level]
        print(f"\n=== {level.upper()} ===")
        print(s[["agent", "row_type", "train_seed", "reward_mean", "sd_episodes", "episode_ci95",
                 "seed_sd", "damage_mean", "action_cost_mean", "server_compromised_mean"]]
              .round(1).to_string(index=False))
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
