"""
matched_attacker.py - EVALUATION-ONLY attacker with a pre-drawn strategy schedule.

Why this exists (the shared random-number-generator issue)
-----------------------------------------------------------
In the original environment every random draw - the attacker's strategy choice AND every
attack / detection / vulnerability coin flip - comes from ONE stream, env.np_random.
Several draws only happen in certain states, e.g.
    network_model.py  _try_compromise : draws only if the target is vulnerable and reachable
    network_model.py  end_of_step     : draws only for hosts that are NOT vulnerable
    network_model.py  lateral_movement: one draw per compromised host
So two policies that play the same seed consume the stream differently as soon as their
actions differ. In the `switching` level the strategy chosen at each switch
(attacker.py, Attacker.update) is drawn from that same stream, so with the original code
**the sequence of attacker strategies depends on what the defender did before the switch**:
the same "episode seed" does not give different agents the same attacker.

What this module does
---------------------
ScheduledAttacker subclasses the original Attacker (attacker.py is NOT modified) and plays
a strategy schedule that is drawn in advance from a SEPARATE generator seeded only by the
episode seed. The schedule follows exactly the same rules as the original attacker
(start uniformly from the pool; at every switch move uniformly to a different strategy;
`fixed` mode = constant), so the distribution of attackers is unchanged, but every agent
now meets the same attacker schedule for the same seed. It also allows matched controls:
the same schedule with a switch removed.

For `fixed` attacker mode (easy / medium / hard) the original attacker never draws from
env.np_random, so a ScheduledAttacker reproduces the original environment exactly
(checked in test_evaluation.py).

Remaining limitation (documented, not fixed)
--------------------------------------------
The per-step coin flips (attack success, detection, false alarms, new vulnerabilities)
still come from the shared env.np_random, whose consumption depends on the state. Matched
episodes therefore share the initial network state and the attacker schedule, and they are
step-for-step identical until the first moment the agents' situations differ; after that
the coin flips are not paired. Fully common random numbers would require changing how
network_model.py draws its random numbers, i.e. an environment change that needs the
group's approval.
"""
from typing import List, Optional, Sequence

import numpy as np

from attacker import Attacker
from config import ATTACKER_PROFILES, EnvConfig
from cyber_env import CyberSecurityEnv

SCHEDULE_STREAM = 0x5C_4ED   # fixed tag so schedules never share a stream with env seeds


def make_schedule(config: EnvConfig, episode_seed: int) -> List[str]:
    """Strategy active at each step 1..max_episode_steps (index = step - 1).
    Same rules as attacker.Attacker, but drawn from its own generator."""
    rng = np.random.default_rng([SCHEDULE_STREAM, int(episode_seed)])
    pool, horizon = list(config.strategy_pool), config.max_episode_steps
    if config.attacker_mode == "fixed":
        return [config.attacker_strategy] * horizon
    current = pool[int(rng.integers(len(pool)))]
    schedule = []
    for step in range(1, horizon + 1):
        if (config.attacker_mode == "switching" and step > 1
                and (step - 1) % config.switch_interval == 0):
            others = [n for n in pool if n != current]
            if others:
                current = others[int(rng.integers(len(others)))]
        schedule.append(current)
    return schedule


def switch_steps(schedule: Sequence[str]) -> List[int]:
    """1-based steps at which the strategy changes."""
    return [i + 1 for i in range(1, len(schedule)) if schedule[i] != schedule[i - 1]]


def without_switch_at(schedule: Sequence[str], step: int) -> List[str]:
    """Matched control: identical schedule up to `step - 1`, then the pre-switch strategy
    is kept until the end of the episode (this switch and all later ones removed)."""
    keep = schedule[step - 2]
    return list(schedule[:step - 1]) + [keep] * (len(schedule) - (step - 1))


class ScheduledAttacker(Attacker):
    """Attacker that follows a given schedule and never draws from env.np_random."""

    def __init__(self, config: EnvConfig):
        super().__init__(config)
        self.schedule: Optional[List[str]] = None

    def set_schedule(self, schedule: Sequence[str]) -> None:
        if len(schedule) < self.config.max_episode_steps:
            raise ValueError("schedule shorter than the episode")
        unknown = set(schedule) - set(ATTACKER_PROFILES)
        if unknown:
            raise ValueError(f"unknown strategies in schedule: {unknown}")
        self.schedule = list(schedule)

    def reset(self, rng) -> None:                       # rng intentionally unused
        if self.schedule is None:
            raise RuntimeError("ScheduledAttacker.set_schedule() must be called before reset()")
        self.profile = ATTACKER_PROFILES[self.schedule[0]]

    def update(self, step: int, rng) -> None:           # rng intentionally unused
        self.profile = ATTACKER_PROFILES[self.schedule[step - 1]]


def make_matched_env(config: EnvConfig) -> CyberSecurityEnv:
    """The original CyberSecurityEnv with its attacker replaced by a ScheduledAttacker."""
    env = CyberSecurityEnv(config=config)
    env.attacker = ScheduledAttacker(env.config)
    return env
