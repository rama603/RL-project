"""
config.py - every tunable number of the simulation lives here.

Nothing in network_model.py / cyber_env.py hard-codes a probability or a
reward weight, so the group can run experiments by changing only this file
(or by passing a modified EnvConfig to the environment).
"""
from dataclasses import dataclass, field
from typing import Dict, Tuple

# ----------------------------------------------------------------------------
# Fixed network design (environment design v1.0)
# ----------------------------------------------------------------------------
HOST_NAMES: Tuple[str, ...] = ("PC1", "PC2", "PC3", "PC4", "Server")
SERVER_NAME = "Server"

# Bidirectional links between defendable machines.
TOPOLOGY: Dict[str, Tuple[str, ...]] = {
    "PC1": ("PC2",),
    "PC2": ("PC1", "PC3", "PC4"),
    "PC3": ("PC2",),
    "PC4": ("PC2", "Server"),
    "Server": ("PC4",),
}

# Hosts the external gateway can reach directly (workstations only).
# The server can only be reached by lateral movement: PC1/PC3 -> PC2 -> PC4 -> Server.
EXPOSED_HOSTS: Tuple[str, ...] = ("PC1", "PC3")

# Action ids: 0 = monitor, 1-5 = block, 6-10 = patch, 11-15 = isolate.
N_HOSTS = len(HOST_NAMES)
N_ACTIONS = 1 + 3 * N_HOSTS          # 16
OBS_SIZE = 5 * N_HOSTS + 1           # 26


# ----------------------------------------------------------------------------
# Attacker strategies (the "changing attack strategies" of the project)
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class AttackerProfile:
    """One attack strategy. All probabilities are simulation assumptions."""
    name: str
    attack_rate: float          # P(attacker attempts an external attack this step)
    ext_success_prob: float     # P(success | attempt on a reachable vulnerable host)
    lat_success_prob: float     # P(success | lateral attempt on a reachable vulnerable host)
    detection_prob: float       # P(alert | a compromise succeeds)  -> how "noisy" the attacker is
    target_policy: str = "random"   # "random" or "toward_server"


ATTACKER_PROFILES: Dict[str, AttackerProfile] = {
    # Numbers from the agreed design document (30% / 20% / 70%).
    "baseline": AttackerProfile("baseline", 1.0, 0.30, 0.20, 0.70, "random"),
    # Fast and loud: succeeds often but nearly always triggers an alert.
    "noisy": AttackerProfile("noisy", 1.0, 0.50, 0.35, 0.95, "random"),
    # Slow and quiet: succeeds rarely, but usually goes unnoticed.
    "stealthy": AttackerProfile("stealthy", 0.6, 0.25, 0.15, 0.25, "random"),
    # Goes straight for the critical asset.
    "server_hunter": AttackerProfile("server_hunter", 1.0, 0.30, 0.30, 0.50, "toward_server"),
}


# ----------------------------------------------------------------------------
# Environment configuration
# ----------------------------------------------------------------------------
@dataclass
class EnvConfig:
    # --- episode ---
    max_episode_steps: int = 50

    # --- host dynamics ---
    block_duration: int = 2                 # a block covers 2 attack phases
    initial_vulnerable_prob: float = 0.7    # each host starts vulnerable with this prob. (randomised per episode)
    new_vulnerability_prob: float = 0.02    # per host, per step: a patched host becomes vulnerable again
    patch_cleans_compromise: bool = False   # design doc: patch ONLY removes the vulnerability

    # --- detection ---
    false_positive_prob: float = 0.10       # per host, per step
    alert_decay: float = 0.25               # alert level drops by this much each step

    # --- reward:  r = -(w_damage*D + w_cost*C + w_unavail*U) ---
    w_damage: float = 10.0
    w_cost: float = 2.0
    w_unavail: float = 4.0
    damage_workstation: float = 1.0
    damage_server: float = 3.0
    action_costs: Dict[str, float] = field(default_factory=lambda: {
        "monitor": 0.0, "block": 1.0, "patch": 2.0, "isolate": 3.0,
    })

    # --- attacker behaviour ---
    # "fixed"              : always use `attacker_strategy`
    # "random_per_episode" : draw a strategy from `strategy_pool` at every reset()
    # "switching"          : start from a random pool strategy and switch to a different
    #                        one every `switch_interval` steps (changing attack strategy)
    attacker_mode: str = "fixed"
    attacker_strategy: str = "baseline"
    strategy_pool: Tuple[str, ...] = ("baseline", "noisy", "stealthy", "server_hunter")
    switch_interval: int = 15
