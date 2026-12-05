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
`baselines.py` (random, no-op, patch-all, patch-exposed, reactive-patch, and an alert-responder).
Write `evaluate.py` that runs every policy on identical seeds for all levels, over multiple seeds / 500+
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
