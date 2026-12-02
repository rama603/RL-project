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

    opi = get_global_observation = property(lambda self: [
        # Helper to gather all features (5 features * 5 computers = 25) + 1 time feature placeholder
        # We will handle the full 26-vector formatting in the environment class next.
    ])
