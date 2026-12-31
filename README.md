# RL Cyber Defense: protecting a simulated network from changing attack strategies

Final project of the course *Introduction to Reinforcement Learning* (University of Haifa).

A reinforcement-learning agent defends a simulated company network (four workstations PC1-PC4 and a critical
Server) against an attacker whose strategy can change. The defender sees only 26 features: the true compromise
status of every host and the attacker's current strategy are hidden. We trained **DQN** and **PPO** (3 training
seeds each, about 1,000,000 steps, on a mixed-difficulty environment) and compared them with **six baseline
strategies** on four levels (easy, medium, hard, switching), using 500 identical episodes per level.

**Main result.** Both agents are far better than Random, No-op, Patch-all, Patch-exposed and Alert-responder on every
level, and DQN and PPO are close to each other. A simple rule that patches visibly vulnerable hosts
(Reactive-patch) is better than both agents on all four levels. Details: [results/final/RESULTS.md](results/final/RESULTS.md)
and the written report ([RL_Final_Project_Report .docx](RL_Final_Project_Report%20.docx)).

## Repository map

### Environment (frozen since v1.0)

| File | Purpose |
|---|---|
| `config.py` | Every tunable number: topology, attacker profiles, probabilities, reward weights |
| `attacker.py` | Attack strategies and strategy switching |
| `network_model.py` | `Computer` / `Network` classes: attacks, defenses, alerts, observation |
| `cyber_env.py` | Gymnasium environment `CyberSecurityEnv` (`reset`, `step`) |
| `levels.py` | Difficulty levels: `easy`, `medium`, `hard`, `switching` (`make_config(level)`) |
| `test_env.py` | 19 unit tests of the environment |
| `MDP_formulation.md` | States, observations, actions, dynamics and reward (problem formulation) |

### Agents and training

| File / folder | Purpose |
|---|---|
| `mixed_trainingFiles/mixed_env.py` | `MixedDifficultyEnv`: draws the level of each episode (25% easy / medium / hard / switching) |
| `train_Fatima.py` | **DQN training script** used for the final models and the sweeps (`easy` / `medium` / `hard` / `mixed`, all hyperparameters as flags). A copy is in `mixed_trainingFiles/` |
| `train_ppo.py` | Trains PPO on the mixed environment (`--seed`, `--timesteps`) |
| `Final_Mixed_Models/` | The three final DQN models (seeds 42, 123, 456), with their training configs and Monitor logs |
| `results/ppo_mix/models/` | The three final PPO models (seeds 42, 123, 456) |
| `parameters_tuning_DQN/` | DQN sweeps over learning rate, gamma and exploration fraction (scripts and result CSVs) |
| `training_runs/` | Training configs and Monitor logs of the sweep runs |
| `models/` | Models of the sweep runs and of the per-level DQN agents (not used in the final comparison) |

### Evaluation and analysis (package `evaluation/`)

All evaluation code is in the `evaluation/` package and is run **from the repository root** with `python -m evaluation.<name>`.

| File | Purpose |
|---|---|
| `evaluation/baselines.py` | Random, No-op, Patch-all, Patch-exposed, Reactive-patch, Alert-responder (same `reset(seed)` / `act(obs)` interface as the agents; they read only the 26 visible features) |
| `evaluation/matched_attacker.py` | Evaluation-only attacker with a pre-drawn strategy schedule, so every agent meets the same attacker (the environment files are unchanged) |
| `evaluation/evaluate.py` | Final comparison: same seeds and attacker for every method, raw reward, greedy actions, confidence intervals, paired t / Wilcoxon tests with Holm correction, `manifest.json` with model hashes and package versions |
| `evaluation/switching_experiment.py` | Effect of a strategy switch against a matched no-switch control, single-strategy evaluation, switch-interval sensitivity |
| `evaluation/behavior_analysis.py` | Action frequencies, unnecessary blocks, reward decomposition, and a separate diagnostic intervention |
| `evaluation/check_consistency.py` | Refuses mixed outputs: models, seeds, settings and package versions must agree across all result files |
| `evaluation/plot_results.py` | Figures and `results/final/RESULTS.md` |
| `evaluation/test_evaluation.py` | 38 tests of baselines, matched attacker, statistics, switching windows, model discovery and the consistency check |

### Results

| Folder | Content |
|---|---|
| `results/final/` | **Final results**: `RESULTS.md`, `evaluation/`, `behavior/`, `switching/`, `figures/` |
| `results/v1_original/`, `results/v2_dqn_only/` | Earlier evaluation versions, kept unchanged for comparison (superseded; see `results/v2_dqn_only/NOTE.md`) |

### Exploratory material (not part of the final comparison)

`train_agent.py` (first single-level DQN prototype; superseded by `train_Fatima.py`),
`InitialTraining/`, `models/` (sweep and single-level models), the early evaluation scripts and CSVs in
`mixed_trainingFiles/` (`evaluate_mixed.py`, `evaluate_generalization.py`, `compare_specialized_mixed.py`),
`DocumentationDON/` (training plots and notes), and the notebook `PPO_Mix_Training_Evaluation.ipynb`.

## Setup

Tested with Python 3.13. Run every command in this file from the repository root. Use a clean virtual environment and install the exact pinned versions
(`requirements-lock.txt` lists every package of the environment used for the final results):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m unittest test_env evaluation.test_evaluation -v    # 57 tests (19 + 38); run from the repository root, before anything else
```

## Quick start

```python
from cyber_env import CyberSecurityEnv
from levels import make_config

env = CyberSecurityEnv(config=make_config("easy"))   # easy | medium | hard | switching
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

## Environment summary

- **Observation:** 26 floats in [0, 1]: for each host `[alert_level, vulnerable, blocked, isolated, service_available]`
  (PC1, PC2, PC3, PC4, Server), then `time / 50`. The true `compromised` flag is hidden.
- **Actions (16):** 0 monitor, 1-5 block, 6-10 patch, 11-15 isolate (PC1..PC4, Server).
- **Reward:** `-(10*damage + 2*action_cost + 4*unavailable_hosts)`; a compromised server counts 3x.
- **Episode:** 50 steps, ends by truncation (`truncated=True`), never `terminated`.
- **Attackers:** `baseline`, `noisy`, `stealthy`, `server_hunter`; the `switching` level changes the strategy every 15 steps.
- Full formulation and step order: [MDP_formulation.md](MDP_formulation.md).

## Reproducing the results

### 1. Final evaluation (models are included in the repository)

```bash
python -m evaluation.evaluate --require-ppo             # 6 baselines + DQN + PPO, 4 levels, 500 episodes each (--no-ppo: without PPO)
python -m evaluation.switching_experiment --require-ppo # switch vs matched no-switch control, single strategies, intervals
python -m evaluation.behavior_analysis                  # action frequencies, unnecessary blocks, diagnostic intervention
python -m evaluation.check_consistency                  # all outputs must use the same models, seeds, settings, packages
python -m evaluation.plot_results                       # runs the consistency check, then figures and results/final/RESULTS.md
```

`evaluation/evaluate.py` expects exactly `Final_Mixed_Models/dqn_mixed_final1m_1000000_seed{42,123,456}.zip` and
`ppo_mix_seed_{42,123,456}.zip` in `results/ppo_mix/models/` (or `Final_PPO_Models/`, or `--ppo-dir`).
Incomplete or extra model files are rejected.

### 2. Training PPO

```bash
python train_ppo.py --seed 42 --timesteps 1000000     # also --seed 123 and --seed 456
```

Models are written to `results/ppo_mix/models/`. PPO collects complete rollouts of 2,048 steps, so a request of
1,000,000 steps ends at 1,001,472 steps (+0.15%); the evaluation accepts this as budget-matched and records the exact
number in `manifest.json`.

### 3. Training the final DQN

The final models in `Final_Mixed_Models/` were trained on the mixed environment with these settings
(see the `config.json` next to each model):

| Parameter | Value |
|---|---|
| Algorithm | DQN, Stable-Baselines3, `MlpPolicy` |
| Environment | `MixedDifficultyEnv` (25% each level), reward scaled by 1/100 for training |
| Training steps | 1,000,000 per model; seeds 42, 123, 456 |
| Learning rate / gamma | 0.0001 / 0.99 |
| Exploration | epsilon 1.0 to 0.05 over the first 30% of training |
| Replay buffer / batch size / learning starts | 100,000 / 64 / 5,000 |

Training script: [`train_Fatima.py`](train_Fatima.py) in the repository root. The defaults differ from the final
settings (the default learning rate is 5e-4), so pass the learning rate explicitly:

```bash
python train_Fatima.py mixed --timesteps 1000000 --seed 42 \
    --learning-rate 0.0001 --gamma 0.99 --run-name final1m      # also --seed 123 and --seed 456
```

The script writes the model to `models/dqn_mixed_final1m_1000000_seed<seed>.zip` and the config and Monitor log to
`training_runs/dqn_mixed_final1m_1000000_seed<seed>/`. To use a retrained model in the evaluation, copy the `.zip`
into `Final_Mixed_Models/` (the evaluation accepts only that exact file name pattern). The remaining flags
(`--exploration-fraction 0.3`, `--exploration-initial-eps 1.0`, `--exploration-final-eps 0.05`, `--learning-starts 5000`,
`--batch-size 64`, `--buffer-size 100000`) already default to the values in the table above.

### 4. Hyperparameter sweeps

Results of the one-at-a-time sweeps (100,000 steps, seed 42, last-20-episode training reward) are in
`parameters_tuning_DQN/*.csv`. Final settings were chosen from them; see the report, Section 5.3, for the caveats. The sweep scripts are
`parameters_tuning_DQN/run_lr_sweep.py`, `run_gamma_sweep.py` and `run_exploration_sweep.py`.

## Evaluation protocol

- Episode seeds **20000-20499** (500 per level), identical for every method. Other seed ranges in older folders
  (notebooks 0-99, early evaluations 0-499 and 1000-1099) are exploratory.
- Every method meets the same episodes and the same attacker-strategy schedule (`matched_attacker.py`).
  Reason: in the original environment the strategy switches and the attack outcomes share one random stream, so the
  same seed could give two agents different attacker schedules on the `switching` level. On easy / medium / hard the
  matched attacker reproduces the original environment exactly (tested).
- Raw (unscaled) reward, greedy actions, CPU, only the 26 visible features.
- Learned agents are reported as the per-episode average of their three trained models, plus per-model results and
  variability across training seeds.
- Statistics: paired t-test and Wilcoxon signed-rank test on identical episodes, Holm correction within each family.

## Final results (mean episode reward over 500 episodes; higher is better)

| Method | Easy | Medium | Hard | Switching |
|---|---|---|---|---|
| DQN (mixed) | -168.5 | -445.3 | -824.5 | -174.8 |
| PPO (mixed) | -164.2 | -425.9 | -818.6 | -167.6 |
| Reactive-patch | **-68.9** | **-336.3** | **-731.6** | **-77.5** |
| Alert-responder | -736.5 | -1,699.5 | -2,308.5 | -761.8 |
| Patch-exposed | -743.5 | -1,964.3 | -2,500.0 | -863.6 |
| Patch-all | -522.2 | -1,919.7 | -2,377.9 | -521.9 |
| Random | -1,318.9 | -1,524.0 | -1,865.0 | -1,320.6 |
| No-op | -1,524.4 | -2,140.9 | -2,781.5 | -1,684.6 |

Confidence intervals, per-model results, paired tests, behavior analysis and the switching experiment are in
[results/final/RESULTS.md](results/final/RESULTS.md).

## Rules for working on this repository

1. **Do not edit the environment files** (`config.py`, `attacker.py`, `network_model.py`, `cyber_env.py`, `levels.py`)
   without agreeing it in the group. Any change alters every result. If a change is agreed, update `test_env.py`,
   rerun the tests and the whole evaluation, and add a line to the changelog below.
2. Use `make_config(level)` from `levels.py` so everyone runs identical settings.
3. Compare methods on the same seeds, and always evaluate on the raw reward (the `1/100` scaling is for training only).
4. Never feed `info["true_compromised"]` or `info["attacker_strategy"]` to an agent: they are for logging and analysis only.
5. All randomness goes through `env.np_random`; `env.reset(seed=s)` reproduces an episode exactly.
6. Commit before running the final evaluation: `manifest.json` records the git commit and whether there were
   uncommitted changes.
7. Run Python commands from the repository root (the code imports `config`, `levels`, `cyber_env` as top-level modules
   and the evaluation code is the package `evaluation/`).

## Known limitations

- All probabilities are assumptions, not measurements, and the network has only five hosts.
- Compromise is permanent (patching only removes the vulnerability, isolation only disconnects) and vulnerabilities
  are visible, so prevention dominates and alerts add little. The group decided to keep this design.
- Only three training seeds per algorithm; DQN was tuned per level with one seed and 100,000 steps; PPO is untuned.
- The switching experiment uses strategies seen in training, so it measures robustness, not adaptation to unseen attackers.
- Per-step random events are paired between agents only until their situations differ (full common random numbers
  would require an environment change).

## Team

| Member | Part | Main files |
|---|---|---|
| Rama Kadi | Part 1: environment, actions and attacks | `config.py`, `attacker.py`, `network_model.py`, `cyber_env.py`, `levels.py`, `test_env.py`, `MDP_formulation.md` |
| Bayan Dahamshy (Fatima) | Part 2: DQN training and hyperparameter tuning | `train_Fatima.py`, `mixed_trainingFiles/`, `parameters_tuning_DQN/`, `Final_Mixed_Models/`, `training_runs/` |
| Leen Atamni | Part 3: baselines and evaluation | `evaluation/`, `results/final/` |
| Saada Sabek (Selin) | Part 4: PPO | `train_ppo.py`, `results/ppo_mix/`, `PPO_Mix_Training_Evaluation.ipynb` |

## Changelog

- **v1.0**: environment frozen (19 unit tests).
- **Final evaluation**: baselines, matched attacker, DQN and PPO on seeds 20000-20499, switching experiment,
  behavior analysis, consistency check, 38 evaluation tests.
- **Final repository**: evaluation code moved into the `evaluation/` package (run with `python -m evaluation.<name>`),
  final DQN training script added (`train_Fatima.py`), report added.
