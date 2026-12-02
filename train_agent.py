import gymnasium as sp
from stable_baselines3 import DQN
from stable_baselines3.common.env_checker import check_env
from cyber_env import CyberSecurityEnv

# 1. Instantiate the environment
env = CyberSecurityEnv(max_episode_steps=50)

# Optional: Verify that your custom environment complies with Gymnasium standards
check_env(env, warn=True)
print("Gymnasium environment check passed successfully!")

# 2. Initialize the Deep Q-Network (DQN) agent
# We use an MLP (Multi-Layer Perceptron) policy suitable for 26 continuous features
model = DQN(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=1e-3,
    buffer_size=50000,
    learning_starts=1000,
    batch_size=64,
    gamma=0.99
)

# 3. Train the agent
print("Starting training of the RL cyber defense agent...")
model.learn(total_timesteps=10000)

# 4. Save the trained model
model.save("dqn_cyber_defender")
print("Model trained and saved successfully as 'dqn_cyber_defender.zip'!")
