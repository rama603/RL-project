
import gymnasium as gym
import numpy as np

from cyber_env import CyberSecurityEnv
from levels import make_config


class MixedDifficultyEnv(gym.Env):
    """
    One environment that samples a scenario at the beginning
    of each episode.

    Scenarios:
        easy:      25%
        medium:    25%
        hard:      25%
        switching: 25%

    A single DQN agent learns across all scenarios.
    """

    metadata = {"render_modes": ["human"], "render_fps": 4}

    def __init__(self, render_mode=None):
        super().__init__()

        self.levels = [
            "easy",
            "medium",
            "hard",
            "switching"
        ]

        self.probabilities = np.array([
            0.25, 0.25, 0.25, 0.25
        ])

        # Create one environment for each scenario.
        self.envs = {
            level: CyberSecurityEnv(
                config=make_config(level),
                render_mode=render_mode
            )
            for level in self.levels
        }

        # All scenarios share the same observation/action spaces.
        reference_env = self.envs["easy"]

        self.observation_space = reference_env.observation_space
        self.action_space = reference_env.action_space

        self.active_env = None
        self.active_level = None

    def reset(self, *, seed=None, options=None):

        super().reset(seed=seed)

        # Select a scenario for this episode.
        self.active_level = str(
            self.np_random.choice(
                self.levels,
                p=self.probabilities
            )
        )

        self.active_env = self.envs[self.active_level]

        # Generate a reproducible seed for the selected environment.
        episode_seed = int(
            self.np_random.integers(0, 2**32 - 1)
        )

        obs, info = self.active_env.reset(
            seed=episode_seed,
            options=options
        )

        info = dict(info)
        info["training_scenario"] = self.active_level

        return obs, info

    def step(self, action):

        if self.active_env is None:
            raise RuntimeError("Call reset() before step().")

        obs, reward, terminated, truncated, info = (
            self.active_env.step(action)
        )

        info = dict(info)
        info["training_scenario"] = self.active_level

        return obs, reward, terminated, truncated, info

    def render(self):

        if self.active_env is not None:
            return self.active_env.render()

    def close(self):

        for env in self.envs.values():
            env.close()
