"""
attacker.py - decides WHICH attack strategy is active at each step.

The attacker's strategy is deliberately NOT part of the observation: the defender
has to infer it from alerts (this is what makes changing strategies hard).
It is exposed through `info["attacker_strategy"]` for logging/analysis only.
"""
from config import ATTACKER_PROFILES, AttackerProfile, EnvConfig


class Attacker:
    def __init__(self, config: EnvConfig):
        self.config = config
        for name in (config.attacker_strategy, *config.strategy_pool):
            if name not in ATTACKER_PROFILES:
                raise ValueError(f"Unknown attacker strategy: {name}")
        if config.attacker_mode not in ("fixed", "random_per_episode", "switching"):
            raise ValueError(f"Unknown attacker_mode: {config.attacker_mode}")
        self.profile: AttackerProfile = ATTACKER_PROFILES[config.attacker_strategy]

    def reset(self, rng) -> None:
        """Choose the strategy for the start of a new episode."""
        cfg = self.config
        if cfg.attacker_mode == "fixed":
            name = cfg.attacker_strategy
        else:  # random_per_episode or switching
            name = cfg.strategy_pool[int(rng.integers(len(cfg.strategy_pool)))]
        self.profile = ATTACKER_PROFILES[name]

    def update(self, step: int, rng) -> None:
        """Called at the start of every step (step is 1-based). May switch strategy."""
        cfg = self.config
        if cfg.attacker_mode == "switching" and step > 1 and (step - 1) % cfg.switch_interval == 0:
            others = [n for n in cfg.strategy_pool if n != self.profile.name]
            if others:
                self.profile = ATTACKER_PROFILES[others[int(rng.integers(len(others)))]]
