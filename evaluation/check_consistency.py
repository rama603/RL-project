"""
check_consistency.py - verify that all experiment outputs belong to ONE consistent run:
same models (file, MD5, training steps), same episode seeds, same evaluation conditions,
same package versions, same code version and requirements file.

    python -m evaluation.check_consistency                  # checks results/final/
    python -m evaluation.check_consistency --results-dir results/v2_dqn_only

plot_results.py runs this check first and refuses to build figures / the report if it fails.
"""
import argparse
import json
import os
from typing import List, Tuple

import pandas as pd

from .evaluate import OUT_ROOT

EXPERIMENTS = {
    "evaluation": ["episodes.csv"],
    "switching": ["switch_effects_episodes.csv", "single_strategy_episodes.csv", "interval_episodes.csv"],
    "behavior": ["diagnostic_intervention_episodes.csv"],
}
SAME_ACROSS = ["episode_seeds", "conditions", "packages", "git", "requirements_md5"]
AGENT_KEYS = ("name", "family", "train_seed", "file", "md5", "num_timesteps")


def _agent_set(manifest, learned_only=False) -> set:
    return {tuple(str(a.get(k)) for k in AGENT_KEYS) for a in manifest["agents"]
            if not learned_only or a["family"] != "baseline"}


def check_results(root: str) -> Tuple[List[str], int]:
    """Returns (problems, number_of_checks). An empty problem list means consistent."""
    problems, checks = [], 0
    manifests = {}
    for exp in EXPERIMENTS:
        path = os.path.join(root, exp, "manifest.json")
        checks += 1
        if not os.path.exists(path):
            problems.append(f"{exp}: manifest.json missing")
            continue
        with open(path, encoding="utf-8") as f:
            manifests[exp] = json.load(f)
    if "evaluation" not in manifests:
        return problems, checks
    ref = manifests["evaluation"]

    # 1. identical seeds / conditions / packages / code / requirements in every manifest
    for exp, m in manifests.items():
        for key in SAME_ACROSS:
            checks += 1
            if m.get(key) != ref.get(key):
                problems.append(f"{exp}: '{key}' differs from evaluation ({m.get(key)} vs {ref.get(key)})")

    # 2. identical models (baselines + learned) for evaluation and switching; behaviour = learned agents
    for exp, m in manifests.items():
        checks += 1
        if exp == "behavior":
            if _agent_set(m) != _agent_set(ref, learned_only=True):
                problems.append("behavior: learned models differ from the evaluation's learned models")
        elif _agent_set(m) != _agent_set(ref):
            problems.append(f"{exp}: agents / model files differ from evaluation")

    # 3. every episode table uses exactly the manifest's seeds and agents
    seeds = set(range(ref["episode_seeds"]["first"], ref["episode_seeds"]["last"] + 1))
    eval_agents = {(a["name"], a["family"], str(a["train_seed"])) for a in ref["agents"]}
    for exp, files in EXPERIMENTS.items():
        for f in files:
            path = os.path.join(root, exp, f)
            checks += 1
            if not os.path.exists(path):
                problems.append(f"{exp}/{f}: missing")
                continue
            df = pd.read_csv(path, usecols=["agent", "family", "train_seed", "episode_seed"],
                             dtype={"train_seed": str})
            checks += 2
            if set(df.episode_seed.unique()) != seeds:
                problems.append(f"{exp}/{f}: episode seeds differ from the manifest range")
            agents = {(a.replace(" [diagnostic]", ""), fam, s) for a, fam, s in
                      df[["agent", "family", "train_seed"]].drop_duplicates().itertuples(index=False)}
            expected = eval_agents if exp != "behavior" else {x for x in eval_agents if x[1] != "baseline"}
            if agents != expected:
                problems.append(f"{exp}/{f}: agents differ from the manifest ({sorted(agents ^ expected)})")
    return problems, checks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default=OUT_ROOT)
    args = ap.parse_args()
    problems, n = check_results(args.results_dir)
    if problems:
        print(f"INCONSISTENT ({len(problems)} problem(s) in {n} checks):")
        for p in problems:
            print("  -", p)
        raise SystemExit(1)
    print(f"consistent: all {n} checks passed ({args.results_dir})")


if __name__ == "__main__":
    main()
