# RL Cyber Defense: protecting a simulated network from changing attack strategies

Reinforcement-learning course final project. An agent defends a simulated 5-machine
company network (PC1-PC4 + a critical Server) against an attacker whose strategy can change.

## Repository layout

| File | Purpose 
|---|---
| `config.py` | Every tunable number (topology, attacker profiles, probabilities, reward weights) 
| `attacker.py` | Attack strategies and strategy switching 
| `network_model.py` | `Computer` / `Network` classes: attacks, defenses, alerts, observation 
| `cyber_env.py` | Gymnasium environment `CyberSecurityEnv` (`reset`, `step`) 
| `levels.py` | Named difficulty levels: easy, medium, hard, switching 
| `test_env.py` | 19 unit tests of the environment 
| [`evaluation/`](evaluation/) | Baselines, experiments, statistical analysis, reporting and evaluation tests
| `docs/MDP_formulation.md` | States, observations, actions, dynamics, reward (for the report) 
| `train_agent.py` | First DQN training script (starting point) 
| `notebooks/` | Prototype benchmark / alert-ablation / switching cells (starting points) 
| `benchmark_results.csv` | First benchmark output (single seed, 100 episodes, preliminary) 

## Setup

```bash
!git clone <repo-url>
%cd <repo-folder>
pip install -r requirements.txt
python -m unittest test_env -v        # all 19 tests must pass before you do anything else
```

## Quick start

```python
from cyber_env import CyberSecurityEnv
from levels import make_config

env = CyberSecurityEnv(config=make_config("easy"))   # easy | medium | hard | switching
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

Train a first DQN: `python train_agent.py easy` (saves `dqn_easy.zip`).

## Evaluation (baselines, final agents, switching experiment)

The final agent is the **mixed-difficulty DQN** in `Final_Mixed_Models/` (training seeds 42, 123, 456).
The single-level models in `models/` and `InitialTraining/` were exploratory and are not part of the final comparison.

Run the modules from the repository root with the evaluation virtual environment active.
For a fresh setup in Windows PowerShell, keep the environment outside the repository.

```powershell
python -m venv "$HOME/.venvs/rl-project-eval"
& "$HOME/.venvs/rl-project-eval/Scripts/Activate.ps1"
python -m pip install -r requirements.txt
```

`requirements-lock.txt` lists the full tested environment. These checks leave the saved results unchanged.

```bash
python -m unittest discover -v                         # all environment and evaluation tests
python -m unittest evaluation.test_evaluation -v       # evaluation tests only
python -m evaluation.check_consistency                 # check the saved results in results/final/
python -m evaluation.evaluate --help                   # inspect options without starting a run
```

**Reproducing the benchmark** writes to `results/final/` by default. Run the following commands in order
only when you intend to replace the corresponding outputs. The final command regenerates the figures and report.

```bash
python -m evaluation.evaluate --require-ppo              # six baselines, DQN and PPO across four levels
python -m evaluation.switching_experiment --require-ppo  # controls, single strategies and intervals
python -m evaluation.behavior_analysis                   # action frequencies, reward components and diagnostic
python -m evaluation.check_consistency                   # check the new outputs together
python -m evaluation.plot_results                        # recheck, then write figures and results/final/RESULTS.md
```

For a DQN-only comparison, replace `--require-ppo` with `--no-ppo` in both experiment commands.

| File | Purpose
|---|---
| `evaluation/baselines.py` | Random, No-op, Patch-all, Patch-exposed, Reactive-patch, Alert-responder (same `reset(seed)` / `act(obs)` interface as the agents)
| `evaluation/matched_attacker.py` | Evaluation-only attacker with a pre-drawn strategy schedule, so every agent meets the same attacker (the environment files are unchanged)
| `evaluation/evaluate.py` | Final comparison: same seeds and attacker for every agent, raw reward, greedy actions; episode CIs, per-seed results, variability across training seeds, paired t / Wilcoxon tests with Holm correction; `manifest.json` with model hashes and package versions
| `evaluation/switching_experiment.py` | Effect of a strategy switch against a matched no-switch control (reward, new compromises, incremental damage, defensive actions), RNG diagnostic, single-strategy evaluation, switch-interval sensitivity
| `evaluation/behavior_analysis.py` | What the agents do; the diagnostic "no unnecessary blocks" intervention is reported separately and is not a trained-agent result
| `evaluation/check_consistency.py` | Refuses mixed outputs: every manifest and episode table must use the same models, seeds, conditions, packages and code version
| `evaluation/plot_results.py` | Nine figures and `results/final/RESULTS.md`
| `evaluation/test_evaluation.py` | Tests of baselines, matched attacker, statistics, switching windows, training-budget check, model discovery, PPO import, consistency check

**Evaluation seeds.** Episode seeds **20000-20499** are the fixed final comparison set, used for every agent and
experiment (other ranges: the notebook used 0-99, the teammates' evaluations 1000-1099, the first evaluation version 0-499).
`results/v1_original/` keeps that first version unchanged for comparison, and `results/v2_dqn_only/` the
DQN-and-baselines run on seeds 20000-20499 that preceded the PPO models (its known issues are listed in its `NOTE.md`).

**Statistics in the report.** Section 1 gives the mean, the SD over episodes and the 95% CI over episodes, all
from the same population (for DQN/PPO: the per-episode average of the 3 trained models). The pooled SD over all
3 x 500 runs and the variability across training seeds (SD, range, t-interval with df = 2) are reported
separately. Every Holm family is listed in the report: primary (each learned agent vs every baseline, plus DQN vs
PPO), per-seed (each trained model vs every baseline), and in the switching experiment one family per metric
(agents x windows). Switching windows are only used when complete (the 15-step window excludes the switch at step 46).

**Why matched attacker schedules.** In the original environment one random stream drives both the attacker's
strategy switches and the attack outcomes, and how many numbers are drawn depends on the defender's actions. With
the same seed, two agents can therefore meet different attacker schedules on the `switching` level.
`evaluation/matched_attacker.py` draws the schedule from a separate stream. On easy/medium/hard it reproduces the original
environment exactly (tested).

**PPO.** Train with `python train_ppo.py --seed 42` (also 123 and 456) from the repository root. The evaluation
requires exactly `ppo_mix_seed_42.zip`, `ppo_mix_seed_123.zip` and `ppo_mix_seed_456.zip` in
`results/ppo_mix/models/` (the default output) or `Final_PPO_Models/`, or a folder given with `--ppo-dir`.
Checkpoints, extra files or missing seeds are rejected. Then rerun the scripts above. PPO collects complete
rollouts of `n_steps` (2048) steps, so a 1,000,000-step run stores 1,001,472 steps (489 rollouts); the evaluation
accepts this as budget-matched, records the exact number in `manifest.json` and the report, and warns for anything else.

## Environment summary

- **Observation:** 26 floats in [0,1]: per host `[alert_level, vulnerable, blocked, isolated, service_available]`
  (PC1, PC2, PC3, PC4, Server) + time/50. The true `compromised` flag is **hidden**.
- **Actions (16):** 0 monitor | 1-5 block | 6-10 patch | 11-15 isolate (PC1..PC4, Server).
- **Reward:** `-(10*damage + 2*action_cost + 4*unavailable_hosts)`. Server damage counts 3x.
- **Episode:** 50 steps, ends by *truncation* (`truncated=True`), never `terminated`.
- **Details:** see `docs/MDP_formulation.md`.

## Rules for working on this repository (please read)

1. **Do not edit the environment files** (`config.py`, `attacker.py`, `network_model.py`, `cyber_env.py`,
   `levels.py`) without telling the group. Any change alters everyone's results.
   If a change is agreed: update `test_env.py`, rerun the tests, note it in `CHANGELOG` below, and
   retrain / re-benchmark affected models.
2. **Use `make_config(level)`** from `levels.py` so everyone runs identical settings. Do not copy parameters.
3. **Fair comparisons:** evaluate every policy on the *same seeds* (`env.reset(seed=ep)`). Report mean and std.
4. **Always evaluate on the raw reward.** The `ScaleReward` wrapper (reward / 100) is for training only.
5. **Never put `info["true_compromised"]` or `info["attacker_strategy"]` into the agent's input.** They are for
   logging and analysis only (the agent must work from the 26 visible features).
6. **Seeds:** all randomness goes through `env.np_random`; `env.reset(seed=s)` reproduces an episode exactly.
7. Use branches and pull requests for changes; do not commit directly to `main` after hand-off.

## Instructions per member

**Member 2 (algorithms and training).** Start from `train_agent.py`. The first DQN works well on `easy`
but is weak on `medium` and `hard` (see results). To do: justify the algorithm choice, tune learning rate /
gamma / exploration, train longer (try 1M steps), try warm-starting `medium`/`hard` from the `easy` model,
compare one alternative algorithm (e.g. PPO), use at least 3 training seeds, save models and training curves.

**Member 3 (baselines and evaluation).** Move the reference policies from the benchmark notebook into
`evaluation/baselines.py` (random, no-op, patch-all, patch-exposed, reactive-patch, and an alert-responder).
Write `evaluation/evaluate.py` that runs every policy on identical seeds for all levels, over multiple seeds / 500+
episodes, with mean, std and a significance estimate. **You own the "changing attack strategies" experiment**
(level `switching`, and agents tested on strategies they were not trained on).

**Member 4 (integration, visualization, advanced experiment).** Build `run_experiments.py` with logging,
`visualize.py` (network state and defensive decisions per step; use `env.render()` and
`info["true_compromised"]`), and one advanced experiment. Suggested: the alert ablation (a first version, with results above, is in
`benchmark_results.csv`; the cleaner version retrains the agent with the alert features hidden, on the `switching`
level, with several seeds) or a reward-weight ablation.
Check reproducibility from a fresh clone.

## Results so far (preliminary: 1 training seed, 100 episodes, raw reward)

Source: `benchmark_results.csv` (mean episode reward, higher is better; std in brackets). The CSV also contains the
alert-ablation rows (policy names ending in `| alerts zeroed` / `| alerts random`).

| Level | Trained DQN | Reactive patch rule | Patch all hosts | Random | No-Op |
|---|---|---|---|---|---|
| easy | -88.9 (258) | -83.7 (180) | -550.4 (411) | -1309.4 (387) | -1537.6 (729) |
| medium | -699.7 (720) | -365.6 (400) | -1865.5 (516) | -1564.6 (447) | -2093.1 (515) |
| hard | -1953.4 (949) | -625.4 (701) | -2397.6 (377) | -1845.4 (417) | -2749.6 (344) |
| switching | easy-DQN -53.5 (141) / switching-DQN **-46.9** (142) | -98.2 (193) | -559.1 (434) | -1382.8 (437) | -1710.4 (822) |

Reading:
- **easy:** the DQN and the reactive rule are practically tied (a 5-point gap, far below the spread). Both are far
  better than Random and No-Op.
- **medium:** the DQN beats Random, No-Op and Patch-all, but is clearly behind the reactive rule.
- **hard:** the DQN is no better than Random (-1953 vs -1845, within noise) and far behind the rule. Training did not
  converge on the harder levels.
- The rule uses only the 26 visible features, so a good policy exists; the gap comes from training, not from the environment.

- **switching (attacker changes strategy every 15 steps):** both DQNs score better than the reactive rule
  (-53.5 and -46.9 vs -98.2; damage 3.4 / 2.7 vs 6.4). The two DQNs are indistinguishable from each other, so training
  on switching attackers did not help compared with training on easy. With 100 episodes and one training seed the
  advantage over the rule is suggestive, not conclusive (the gap is about two standard errors).
  Do not compare numbers across levels: each level draws different episodes.

### Alert ablation (do the trained agents use the alert features?)

The trained DQN was evaluated on the same 100 episodes with the five alert features set to 0 ("zeroed") or to random
values ("random"). Numbers are the change in mean reward relative to the same model with normal alerts
(positive = better than normal; std of a mean over 100 episodes is roughly 15-95 depending on the level).

| Level | Model | Normal reward | Alerts zeroed | Alerts random |
|---|---|---|---|---|
| easy | DQN (easy) | -88.9 | -21.7 | +13.0 |
| medium | DQN (medium) | -699.7 | +126.7 | +29.2 |
| hard | DQN (hard) | -1953.4 | -79.6 | -121.8 |
| switching | DQN (trained on easy) | -53.5 | -1.4 | -51.0 |
| switching | DQN (trained on switching) | -46.9 | -18.0 | -31.4 |

Reading:
- **easy, medium, hard:** no consistent effect. The changes go in both directions (the medium model is even *better*
  with zeroed alerts) and are within the run-to-run variation. The medium and hard models are poorly trained, so they
  say little about alert use. The easy result agrees with the rule-based tests: preventing attacks by patching works
  without alerts.
- **switching:** all four alert-tampered variants are equal or worse than normal (changes of -1 to -51), and damage
  rises (for example 3.4 -> 8.5 for the easy-trained model with random alerts). This weakly suggests that agents facing
  a changing attacker use alerts somewhat. The effect is small (about 1-2 standard errors), so it is a hint, not a
  finding.
- **Caveat:** zeroing or randomizing an input the network never saw like that in training can degrade it even if it
  did not rely on it, so this test cannot prove reliance. The cleaner test is to retrain the agent with alerts hidden and
  compare (suggested for Member 4, see above), with 500+ episodes and several seeds.

## Known limitations and open decisions

- All probabilities are assumptions, not real-world measurements; the network is tiny.
- Compromise is permanent (patch only removes the vulnerability, isolate only disconnects), so prevention
  is cheap and alerts have little value for simple policies. The group decided to keep this design.
- Added beyond the original design document: random initial vulnerabilities (70%), vulnerabilities that
  reappear (2% per step), four attacker strategies, PC1/PC3 as the gateway-exposed hosts.
- The three difficulty levels and the switching level are our own experimental settings.

## Changelog

- v1.0: environment frozen after Member 1 hand-off (19 unit tests pass).


## Final Mixed DQN Training

A general-purpose DQN was trained across four environment configurations: Easy, Medium, Hard, and Switching.

**Training configuration:**

| Parameter | Value |
|---|---|
| Algorithm | DQN (Stable-Baselines3) |
| Training timesteps | 1,000,000 per model |
| Learning rate | 0.0001 |
| Gamma | 0.99 |
| Exploration fraction | 0.3 |
| Initial epsilon | 1.0 |
| Final epsilon | 0.05 |
| Replay buffer | 100,000 |
| Batch size | 64 |
| Learning starts | 5,000 |
| Random seeds | 42, 123, 456 |
| Device | CPU |

Training rewards were scaled by 1/100. Evaluation uses the original environment rewards.

**Reproduce training:**

Run from the repository root:

```bash
python train_Fatima.py mixed --timesteps 1000000 --gamma 0.99 --learning-rate 0.0001 --exploration-fraction 0.3 --seed 42 --run-name final1m
```

Repeat with seeds 123 and 456.

**Saved results:**

- Three trained Mixed DQN models in `models/`.
- Training configurations and Monitor logs in `training_runs/`.
- Mixed environment implementation in `mixed_trainingFiles/`.

The models were evaluated on Easy, Medium, Hard, and Switching environments and compared with specialized DQN models.
