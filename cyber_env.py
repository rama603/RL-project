import gymnasium as gym
from gymnasium import spaces
import numpy as np
from network_model import Network

class CyberSecurityEnv(gym.Env):
    """
    Custom Gymnasium Environment for Reinforcement Learning Cybersecurity Project.
    The agent defends a 5-node network against external compromises and lateral movements.
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self, max_episode_steps=50):
        super(CyberSecurityEnv, self).__init__()
        
        self.max_episode_steps = max_episode_steps
        self.current_step = 0
        
        # Initialize the network model
        self.network = Network()
        
        # Define Action Space: 16 discrete actions
        # 0: Monitor, 1-5: Block PC1-Server, 6-10: Patch PC1-Server, 11-15: Isolate PC1-Server
        self.action_space = spaces.Discrete(16)
        
        # Define Observation Space: 26 continuous numerical features
        # (5 features * 5 computers) + 1 normalized time feature
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(26,), dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        """Resets the environment to its initial state."""
        super().reset(seed=seed)
        
        if seed is not None:
            np.random.seed(seed)
            
        self.current_step = 0
        self.network.reset()
        
        # Get initial observation
        observation = self.network.get_global_observation(self.current_step, self.max_episode_steps)
        info = {}
        
        return observation, info

    def step(self, action):
        """
        Executes one step in the environment following the precise execution order:
        1. Apply defensive action chosen by the agent.
        2. Simulate external attacks.
        3. Simulate lateral movement.
        4. Update alert levels and service availability.
        5. Calculate rewards and check termination conditions.
        """
        self.current_step += 1
        
        # 1. Apply defensive action
        self.network.apply_action(action)
        
        # 2 & 3. Simulate attacks (external and lateral movement)
        self.network.simulate_attacks(ext_success_prob=0.3, lat_success_prob=0.2)
        
        # 4. Calculate metrics for rewards (Damage, Cost, Disruption)
        security_damage = 0.0
        unavailable_count = 0
        
        for name, comp in self.network.computers.items():
            if comp.compromised:
                # Critical server weighted more heavily (3 damage units vs 1 for workstation)
                security_damage += 3.0 if comp.is_server else 1.0
            
            if not comp.service_available or comp.isolated:
                unavailable_count += 1

        # Action cost: Monitor (0) costs 0, others cost a small penalty
        action_cost = 0.0 if action == 0 else (1.0 if 1 <= action <= 5 else (2.0 if 6 <= action <= 10 else 3.0))

        # 5. Main Reward Function: r_t = -(10 * Damage + 2 * Cost + 4 * Disruption)
        reward = -(10.0 * security_damage + 2.0 * action_cost + 4.0 * unavailable_count)
        
        # 6. Check if episode is done
        terminated = self.current_step >= self.max_episode_steps
        truncated = False
        
        # 7. Get next observation
        observation = self.network.get_global_observation(self.current_step, self.max_episode_steps)
        
        info = {
            "security_damage": security_damage,
            "unavailable_count": unavailable_count,
            "action_cost": action_cost
        }
        
        return observation, reward, terminated, truncated, info

    def render(self):
        """Optional rendering to print current network status."""
        print(f"--- Step: {self.current_step} ---")
        for name, comp in self.network.computers.items():
            print(f"Host: {name} | Compromised (Hidden): {comp.compromised} | Vulnerable: {comp.vulnerable} | Blocked: {comp.blocked} | Isolated: {comp.isolated}")
