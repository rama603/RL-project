"""
cyber_env.py - Gymnasium wrapper around the simulated network.

Fixed order of one step():
    1. defender action        4. lateral movement       7. reward
    2. alerts decay           5. detection / alerts     8. end-of-step maintenance
    3. external attack        6. damage + availability  9. truncation check
"""
from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from attacker import Attacker
from config import N_ACTIONS, OBS_SIZE, EnvConfig
from network_model import Network


class CyberSecurityEnv(gym.Env):
    """Defend a 5-host network (4 PCs + 1 critical server) against changing attackers.

    Observation (26 floats in [0, 1]): per host [alert_level, vulnerable, blocked,
    isolated, service_available] for PC1..PC4, Server, then time / max_steps.
    The true `compromised` flag is HIDDEN (partial observability).

    Actions (Discrete 16): 0 monitor | 1-5 block | 6-10 patch | 11-15 isolate (PC1..PC4, Server).

    Reward: r = -(w_damage*D + w_cost*C + w_unavail*U)  (weights in EnvConfig).
    Episodes end by TRUNCATION at max_episode_steps (there is no terminal state).
    """
    metadata = {"render_modes": ["human"], "render_fps": 4}

    def __init__(self, max_episode_steps: Optional[int] = None,
                 config: Optional[EnvConfig] = None, render_mode: Optional[str] = None):
        super().__init__()
        self.config = config or EnvConfig()
        if max_episode_steps is not None:           # keeps the old call signature working
            self.config.max_episode_steps = max_episode_steps
        self.max_episode_steps = self.config.max_episode_steps
        self.render_mode = render_mode

        self.network = Network(self.config)
        self.attacker = Attacker(self.config)
        self.current_step = 0

        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Box(0.0, 1.0, shape=(OBS_SIZE,), dtype=np.float32)

    def _obs(self) -> np.ndarray:
        return self.network.get_global_observation(self.current_step, self.max_episode_steps)

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)                    # creates / reseeds self.np_random
        self.current_step = 0
        self.network.reset(self.np_random)
        self.attacker.reset(self.np_random)
        info = {"attacker_strategy": self.attacker.profile.name}
        return self._obs(), info

    def step(self, action):
        if self.current_step >= self.max_episode_steps:
            raise RuntimeError("Episode is over - call reset().")
        rng, net, cfg = self.np_random, self.network, self.config
        action = int(action)
        self.current_step += 1

        self.attacker.update(self.current_step, rng)
        profile = self.attacker.profile

        # 1. defender acts FIRST (so a block can stop an attack in this same step)
        net.apply_action(action)
        # 2. old alerts fade
        net.decay_alerts()
        # 3. external attack
        already_compromised = [n for n, c in net.computers.items() if c.compromised]
        new_ext = net.external_attack(profile, rng)
        # 4. lateral movement (only from hosts compromised before this step)
        new_lat = net.lateral_movement(profile, rng, already_compromised)
        # 5. detection and false positives
        net.update_alerts(new_ext + new_lat, profile, rng)
        # 6. damage + availability
        damage = net.security_damage()
        unavailable = net.unavailable_count()
        cost = net.action_cost(action)
        # 7. reward
        reward = -(cfg.w_damage * damage + cfg.w_cost * cost + cfg.w_unavail * unavailable)
        # 8. maintenance (block timers, new vulnerabilities)
        net.end_of_step(rng)
        # 9. time limit -> truncation (not termination)
        terminated = False
        truncated = self.current_step >= self.max_episode_steps

        info = {
            "security_damage": damage,
            "unavailable_count": unavailable,
            "action_cost": cost,
            "attacker_strategy": profile.name,
            "new_compromises": new_ext + new_lat,
            # Ground truth: for evaluation/plots only, NOT part of the observation.
            "true_compromised": net.true_compromised(),
            "server_compromised": net.computers["Server"].compromised,
        }
        return self._obs(), float(reward), terminated, truncated, info

    def render(self):
        print(f"--- Step {self.current_step} | attacker: {self.attacker.profile.name} ---")
        for name, c in self.network.computers.items():
            print(f"{name:7} | compromised(HIDDEN)={c.compromised!s:5} alert={c.alert_level:.2f} "
                  f"vuln={c.vulnerable!s:5} blocked={c.blocked!s:5} isolated={c.isolated!s:5}")
