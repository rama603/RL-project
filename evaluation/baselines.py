"""
baselines.py - hand-written reference policies for the cyber-defense environment.

Every policy has the same small interface, so evaluate.py can treat baselines and
trained agents (DQN / PPO) identically:

    policy.reset(seed)      called at the start of every episode (seed = episode seed)
    policy.act(obs) -> int  one action for the current 26-feature observation

Policies only read the 26 VISIBLE features (never info["true_compromised"] or
info["attacker_strategy"]), exactly like the learning agents.

Observation layout (see cyber_env.py): for host i in (PC1, PC2, PC3, PC4, Server)
    obs[5*i + 0] alert_level   obs[5*i + 1] vulnerable   obs[5*i + 2] blocked
    obs[5*i + 3] isolated      obs[5*i + 4] service_available
    obs[25]      current_step / max_episode_steps
Actions: 0 monitor | 1-5 block | 6-10 patch | 11-15 isolate  (PC1..PC4, Server)
"""
from typing import Dict, List, Optional, Sequence

import numpy as np

from config import EXPOSED_HOSTS, HOST_NAMES, N_ACTIONS, N_HOSTS, TOPOLOGY

# ---- observation / action helpers ----------------------------------------------
HOST_IDX: Dict[str, int] = {name: i for i, name in enumerate(HOST_NAMES)}
MONITOR = 0
MAX_EPISODE_STEPS = 50            # EnvConfig default, identical for every level


def block(host: str) -> int:
    return 1 + HOST_IDX[host]


def patch(host: str) -> int:
    return 1 + N_HOSTS + HOST_IDX[host]


def isolate(host: str) -> int:
    return 1 + 2 * N_HOSTS + HOST_IDX[host]


def alert(obs, host: str) -> float:
    return float(obs[5 * HOST_IDX[host] + 0])


def is_vulnerable(obs, host: str) -> bool:
    return obs[5 * HOST_IDX[host] + 1] >= 0.5


def is_isolated(obs, host: str) -> bool:
    return obs[5 * HOST_IDX[host] + 3] >= 0.5


def current_step(obs, max_episode_steps: int = MAX_EPISODE_STEPS) -> int:
    """Number of steps already taken in the episode (0 right after reset).
    The observation only holds step / max_episode_steps, so the episode length must be known."""
    return int(round(float(obs[-1]) * max_episode_steps))


# Hosts ordered by distance to the server (lateral path PC1/PC3 -> PC2 -> PC4 -> Server).
SERVER_FIRST: List[str] = ["Server", "PC4", "PC2", "PC1", "PC3"]
# Exposed hosts first: the attacker always enters through PC1 / PC3.
ENTRY_FIRST: List[str] = ["PC1", "PC3", "PC2", "PC4", "Server"]


# ---- base class ----------------------------------------------------------------
class Policy:
    """Base class. Subclasses override act() (and reset() if they keep state)."""
    name = "policy"

    def reset(self, seed: Optional[int] = None) -> None:
        pass

    def act(self, obs) -> int:
        raise NotImplementedError

    def __call__(self, obs) -> int:
        return self.act(obs)


# ---- 1. Random -----------------------------------------------------------------
class RandomPolicy(Policy):
    """Uniformly random action. Its generator is reseeded from the episode seed, so the
    random actions of episode k are the same on every run (fair, reproducible)."""
    name = "Random"

    def __init__(self, seed_offset: int = 987_654):
        self.seed_offset = seed_offset
        self.rng = np.random.default_rng(seed_offset)

    def reset(self, seed=None):
        self.rng = np.random.default_rng(None if seed is None else seed + self.seed_offset)

    def act(self, obs):
        return int(self.rng.integers(N_ACTIONS))


# ---- 2. No-op ------------------------------------------------------------------
class NoOpPolicy(Policy):
    """Always 'monitor' (does nothing). Lower bound: the cost of not defending at all."""
    name = "No-op"

    def act(self, obs):
        return MONITOR


# ---- 3 / 4. Scripted patching at the start of the episode ----------------------
class ScriptedPolicy(Policy):
    """Plays a fixed action sequence at steps 0, 1, 2, ... and then monitors forever."""

    def __init__(self, sequence: Sequence[int], name: str, max_episode_steps: int = MAX_EPISODE_STEPS):
        self.sequence = list(sequence)
        self.name = name
        self.max_episode_steps = max_episode_steps

    def act(self, obs):
        t = current_step(obs, self.max_episode_steps)
        return self.sequence[t] if t < len(self.sequence) else MONITOR


def PatchAllPolicy(max_episode_steps: int = MAX_EPISODE_STEPS) -> ScriptedPolicy:
    """Patch every host once at the start (PC1..PC4, Server), then monitor.
    Open loop: ignores vulnerabilities that reappear later."""
    return ScriptedPolicy([patch(h) for h in HOST_NAMES], "Patch-all", max_episode_steps)


def PatchExposedPolicy(max_episode_steps: int = MAX_EPISODE_STEPS) -> ScriptedPolicy:
    """Patch only the gateway-exposed hosts (PC1, PC3) once at the start, then monitor."""
    return ScriptedPolicy([patch(h) for h in EXPOSED_HOSTS], "Patch-exposed", max_episode_steps)


# ---- 5. Reactive patch ---------------------------------------------------------
class ReactivePatchPolicy(Policy):
    """Closed loop on the visible 'vulnerable' flag: whenever a host is vulnerable, patch it
    (entry hosts first: PC1, PC3, PC2, PC4, Server); otherwise monitor.
    Same rule as the benchmark notebook's 'Reactive patch'."""
    name = "Reactive-patch"

    def __init__(self, order: Sequence[str] = ENTRY_FIRST):
        self.order = list(order)

    def act(self, obs):
        for host in self.order:
            if is_vulnerable(obs, host):
                return patch(host)
        return MONITOR


# ---- 6. Alert responder --------------------------------------------------------
class AlertResponderPolicy(Policy):
    """Acts ONLY on alerts (no proactive patching).

    When a host raises a fresh alert (alert_level >= threshold), the responder assumes it may
    be compromised and tries to stop the attack from spreading, in this order:
      1. patch the alerted host itself if it is vulnerable;
      2. otherwise patch its most server-critical vulnerable neighbour;
      3. otherwise (and only if `allow_isolate`) isolate the alerted host.
    Alerts are handled from the most critical host outward (Server, PC4, PC2, PC1, PC3).
    With no actionable alert it monitors.

    Isolation is off by default: in this environment isolation is permanent and costs
    4 reward per step for the rest of the episode, so isolating on (often false-positive)
    alerts is heavily punished. Use AlertResponderPolicy(allow_isolate=True) to test it.

    Known limitation (kept on purpose so the original baseline is preserved): with
    threshold 1.0 the responder only sees alerts on the step they are raised. It can act on
    one host per step, so when several alerts arrive together the others have decayed to
    0.75 by the next step and are ignored. A lower threshold (e.g. 0.75) is a stronger
    variant; it is not part of the evaluated baseline set.
    """

    def __init__(self, threshold: float = 1.0, allow_isolate: bool = False):
        self.threshold = threshold
        self.allow_isolate = allow_isolate
        self.name = "Alert-responder" + (" (isolate)" if allow_isolate else "")

    def act(self, obs):
        for host in SERVER_FIRST:
            if alert(obs, host) < self.threshold - 1e-6:
                continue
            if is_vulnerable(obs, host):
                return patch(host)
            neighbours = sorted(TOPOLOGY[host], key=SERVER_FIRST.index)
            for nb in neighbours:
                if is_vulnerable(obs, nb):
                    return patch(nb)
            if self.allow_isolate and not is_isolated(obs, host):
                return isolate(host)
        return MONITOR


# ---- registry ------------------------------------------------------------------
def make_baselines(max_episode_steps: int = MAX_EPISODE_STEPS) -> Dict[str, Policy]:
    """Fresh instances of all six baseline policies, keyed by display name."""
    policies = [
        RandomPolicy(),
        NoOpPolicy(),
        PatchAllPolicy(max_episode_steps),
        PatchExposedPolicy(max_episode_steps),
        ReactivePatchPolicy(),
        AlertResponderPolicy(),
    ]
    return {p.name: p for p in policies}


BASELINE_NAMES = list(make_baselines().keys())


if __name__ == "__main__":
    # Quick smoke test: one episode per baseline on the easy level.
    from cyber_env import CyberSecurityEnv
    from levels import make_config

    env = CyberSecurityEnv(config=make_config("easy"))
    for name, pol in make_baselines().items():
        obs, _ = env.reset(seed=0)
        pol.reset(0)
        total, done = 0.0, False
        while not done:
            obs, r, term, trunc, _ = env.step(pol.act(obs))
            total += r
            done = term or trunc
        print(f"{name:18s} reward on easy (seed 0): {total:8.1f}")
