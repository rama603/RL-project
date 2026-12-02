import numpy as np

class Computer:
    def __init__(self, name, is_server=False):
        self.name = name
        self.is_server = is_server
        
        # Internal properties (as specified in the design)
        self.compromised = False      # Hidden from agent
        self.alert_level = 0.0        # Visible to agent (0.0 to 1.0)
        self.vulnerable = True        # Visible to agent (True/False)
        self.blocked = False          # Visible to agent (True/False)
        self.isolated = False         # Visible to agent (True/False)
        self.service_available = True # Visible to agent (True/False)

    def reset(self):
        """Resets the computer to a clean initial state."""
        self.compromised = False
        self.alert_level = 0.0
        self.vulnerable = True
        self.blocked = False
        self.isolated = False
        self.service_available = True

    def get_observation_features(self):
        """
        Returns the 5 visible features for this computer.
        Note: 'compromised' is intentionally excluded because it's hidden.
        """
        return [
            float(self.alert_level),
            float(self.vulnerable),
            float(self.blocked),
            float(self.isolated),
            float(self.service_available)
        ]


class Network:
    def __init__(self):
        # Initialize the 5 machines
        self.computers = {
            "PC1": Computer("PC1", is_server=False),
            "PC2": Computer("PC2", is_server=False),
            "PC3": Computer("PC3", is_server=False),
            "PC4": Computer("PC4", is_server=False),
            "Server": Computer("Server", is_server=True)
        }
        
        # Define the fixed topology connections
        self.topology = {
            "PC1": ["PC2"],
            "PC2": ["PC1", "PC3", "PC4"],
            "PC3": ["PC2"],
            "PC4": ["PC2", "Server"],
            "Server": ["PC4"]
        }

    def reset(self):
        """Resets all computers in the network."""
        for comp in self.computers.values():
            comp.reset()

    
    def apply_action(self, action_id):
        """
        Applies the 16 discrete defensive actions:
        0: Monitor (Do nothing)
        1-5: Block PC1-Server
        6-10: Patch PC1-Server
        11-15: Isolate PC1-Server
        """
        host_names = ["PC1", "PC2", "PC3", "PC4", "Server"]
        
        if action_id == 0:
            return # Monitor / No-op
        elif 1 <= action_id <= 5:
            target = host_names[action_id - 1]
            self.computers[target].blocked = True
        elif 6 <= action_id <= 10:
            target = host_names[action_id - 6]
            self.computers[target].vulnerable = False
        elif 11 <= action_id <= 15:
            target = host_names[action_id - 11]
            self.computers[target].isolated = True
            self.computers[target].service_available = False

    def simulate_attacks(self, ext_success_prob=0.3, lat_success_prob=0.2):
        """
        Simulates external compromises and lateral movement between connected machines.
        """
        # 1. External Attack (Targets exposed/vulnerable hosts via gateway)
        for name, comp in self.computers.items():
            if not comp.isolated and comp.vulnerable and not comp.blocked:
                if np.random.rand() < ext_success_prob:
                    comp.compromised = True
                    comp.alert_level = min(1.0, comp.alert_level + 0.5)

        # 2. Lateral Movement (From compromised hosts to connected neighbors)
        compromised_hosts = [name for name, comp in self.computers.items() if comp.compromised]
        
        for host in compromised_hosts:
            for neighbor_name in self.topology[host]:
                neighbor = self.computers[neighbor_name]
                # Can only spread if neighbor is reachable (not isolated, not blocked) and vulnerable
                if not neighbor.isolated and not neighbor.blocked and neighbor.vulnerable:
                    if np.random.rand() < lat_success_prob:
                        neighbor.compromised = True
                        neighbor.alert_level = min(1.0, neighbor.alert_level + 0.5)

    def get_global_observation(self, time_step, max_steps=50):
        """
        Gathers all 26 numerical features (5 features * 5 computers + 1 time feature).
        """
        obs = []
        for name in ["PC1", "PC2", "PC3", "PC4", "Server"]:
            obs.extend(self.computers[name].get_observation_features())
        
        # Add normalized time feature
        obs.append(float(time_step) / float(max_steps))
        return np.array(obs, dtype=np.float32)
