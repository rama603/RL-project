"""
network_model.py - the simulated company network (no Gymnasium code in here).

Phases of one environment step (see cyber_env.py), in this fixed order:
    1. apply_action()        defender acts
    2. decay_alerts()        old alerts fade
    3. external_attack()     attacker -> gateway-exposed hosts
    4. lateral_movement()    compromised hosts -> neighbours
    5. update_alerts()       detection of new compromises + false positives
    6. (env) damage / availability / reward
    7. end_of_step()         block timers tick, new vulnerabilities may appear
"""
from collections import deque
from typing import Dict, List, Tuple

import numpy as np

from config import (EXPOSED_HOSTS, HOST_NAMES, N_ACTIONS, N_HOSTS, OBS_SIZE,
                    SERVER_NAME, TOPOLOGY, AttackerProfile, EnvConfig)


# ----------------------------------------------------------------------------
# Action decoding
# ----------------------------------------------------------------------------
def decode_action(action_id: int) -> Tuple[str, str]:
    """0 -> ('monitor', None); 1-5 block; 6-10 patch; 11-15 isolate."""
    action_id = int(action_id)
    if not 0 <= action_id < N_ACTIONS:
        raise ValueError(f"Invalid action {action_id}; must be in [0, {N_ACTIONS - 1}]")
    if action_id == 0:
        return "monitor", None
    kind = ("block", "patch", "isolate")[(action_id - 1) // N_HOSTS]
    return kind, HOST_NAMES[(action_id - 1) % N_HOSTS]


# ----------------------------------------------------------------------------
# One machine
# ----------------------------------------------------------------------------
class Computer:
    def __init__(self, name: str, is_server: bool = False):
        self.name = name
        self.is_server = is_server
        self.reset()

    def reset(self, vulnerable: bool = True) -> None:
        self.compromised = False        # TRUE state - hidden from the agent
        self.alert_level = 0.0          # visible, in [0, 1]
        self.vulnerable = vulnerable    # visible
        self.blocked = False            # visible: incoming connections blocked
        self.block_timer = 0            # internal: remaining attack phases of the block
        self.isolated = False           # visible: disconnected from the network
        self.service_available = True   # visible: False while isolated

    def get_observation_features(self) -> List[float]:
        """The 5 VISIBLE features. `compromised` is intentionally NOT included."""
        return [float(self.alert_level), float(self.vulnerable), float(self.blocked),
                float(self.isolated), float(self.service_available)]


# ----------------------------------------------------------------------------
# The whole network
# ----------------------------------------------------------------------------
class Network:
    def __init__(self, config: EnvConfig = None):
        self.config = config or EnvConfig()
        self.host_names = list(HOST_NAMES)
        self.computers: Dict[str, Computer] = {
            n: Computer(n, is_server=(n == SERVER_NAME)) for n in self.host_names}
        self.topology = {k: list(v) for k, v in TOPOLOGY.items()}
        self.exposed_hosts = list(EXPOSED_HOSTS)
        self.dist_to_server = self._bfs_distances(SERVER_NAME)

    # -- helpers ---------------------------------------------------------------
    def _bfs_distances(self, source: str) -> Dict[str, int]:
        dist, queue = {source: 0}, deque([source])
        while queue:
            cur = queue.popleft()
            for nb in self.topology[cur]:
                if nb not in dist:
                    dist[nb] = dist[cur] + 1
                    queue.append(nb)
        return dist

    @staticmethod
    def _pick(rng, items: List[str]) -> str:
        return items[int(rng.integers(len(items)))]

    def _choose_toward_server(self, rng, candidates: List[str]) -> str:
        best = min(self.dist_to_server[c] for c in candidates)
        return self._pick(rng, [c for c in candidates if self.dist_to_server[c] == best])

    def _is_reachable(self, comp: Computer) -> bool:
        """A host can be attacked only if it is connected and not blocking traffic."""
        return not comp.isolated and not comp.blocked

    def _try_compromise(self, comp: Computer, success_prob: float, rng) -> bool:
        """Attempt a compromise. Returns True only for a NEW successful compromise."""
        if comp.compromised or not comp.vulnerable or not self._is_reachable(comp):
            return False
        if rng.random() < success_prob:
            comp.compromised = True
            return True
        return False

    # -- episode start ---------------------------------------------------------
    def reset(self, rng) -> None:
        """Reset all hosts. Initial vulnerabilities are randomised per episode."""
        for comp in self.computers.values():
            comp.reset(vulnerable=bool(rng.random() < self.config.initial_vulnerable_prob))

    # -- phase 1: defender action ----------------------------------------------
    def apply_action(self, action_id: int) -> None:
        kind, target = decode_action(action_id)
        if kind == "monitor":
            return
        comp = self.computers[target]
        if kind == "block":
            comp.blocked = True
            comp.block_timer = self.config.block_duration     # re-blocking refreshes the timer
        elif kind == "patch":
            comp.vulnerable = False                           # removes the vulnerability ONLY
            if self.config.patch_cleans_compromise:
                comp.compromised = False
        elif kind == "isolate":
            comp.isolated = True                              # disconnects ONLY (stays compromised)
            comp.service_available = False

    # -- phase 2: alerts fade --------------------------------------------------
    def decay_alerts(self) -> None:
        d = self.config.alert_decay
        for comp in self.computers.values():
            comp.alert_level = max(0.0, comp.alert_level - d)

    # -- phase 3: external attack ----------------------------------------------
    def external_attack(self, profile: AttackerProfile, rng) -> List[str]:
        """The attacker tries ONE gateway-exposed host. Returns newly compromised names."""
        if rng.random() >= profile.attack_rate:
            return []
        if profile.target_policy == "toward_server":
            target = self._choose_toward_server(rng, self.exposed_hosts)
        else:
            target = self._pick(rng, self.exposed_hosts)
        if self._try_compromise(self.computers[target], profile.ext_success_prob, rng):
            return [target]
        return []

    # -- phase 4: lateral movement ---------------------------------------------
    def lateral_movement(self, profile: AttackerProfile, rng,
                         sources: List[str]) -> List[str]:
        """
        Every source host makes ONE attempt on one neighbour.
        `sources` is the list of hosts that were compromised BEFORE this step,
        so a host compromised this step cannot also spread this step.
        An isolated source is disconnected and cannot spread.
        """
        newly = []
        for src in sources:
            if self.computers[src].isolated:
                continue
            neighbours = self.topology[src]
            if profile.target_policy == "toward_server":
                target = self._choose_toward_server(rng, neighbours)
            else:
                target = self._pick(rng, neighbours)
            if self._try_compromise(self.computers[target], profile.lat_success_prob, rng):
                newly.append(target)
        return newly

    # -- phase 5: detection ----------------------------------------------------
    def update_alerts(self, newly_compromised: List[str], profile: AttackerProfile, rng) -> None:
        """Detect new compromises (true positives) and add false positives."""
        alerted = set()
        for name in newly_compromised:
            if rng.random() < profile.detection_prob:
                self.computers[name].alert_level = 1.0
                alerted.add(name)
        for name, comp in self.computers.items():
            if name not in alerted and rng.random() < self.config.false_positive_prob:
                comp.alert_level = 1.0

    # -- metrics for the reward ------------------------------------------------
    def security_damage(self) -> float:
        cfg = self.config
        return sum((cfg.damage_server if c.is_server else cfg.damage_workstation)
                   for c in self.computers.values() if c.compromised)

    def unavailable_count(self) -> int:
        return sum(1 for c in self.computers.values() if not c.service_available)

    def action_cost(self, action_id: int) -> float:
        kind, _ = decode_action(action_id)
        return float(self.config.action_costs[kind])

    # -- phase 7: end of step --------------------------------------------------
    def end_of_step(self, rng) -> None:
        for comp in self.computers.values():
            if comp.block_timer > 0:                          # block timers tick down
                comp.block_timer -= 1
                comp.blocked = comp.block_timer > 0
            if not comp.vulnerable and rng.random() < self.config.new_vulnerability_prob:
                comp.vulnerable = True                        # a new vulnerability appears

    # -- observation / debugging -----------------------------------------------
    def get_global_observation(self, time_step: int, max_steps: int = 50) -> np.ndarray:
        """26 features: 5 visible per host (in HOST_NAMES order) + normalised time."""
        obs: List[float] = []
        for name in self.host_names:
            obs.extend(self.computers[name].get_observation_features())
        obs.append(min(1.0, float(time_step) / float(max_steps)))
        arr = np.array(obs, dtype=np.float32)
        assert arr.shape == (OBS_SIZE,)
        return arr

    def true_compromised(self) -> List[bool]:
        """Ground truth. For logging/evaluation ONLY - never feed to the agent."""
        return [self.computers[n].compromised for n in self.host_names]
