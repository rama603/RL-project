import argparse
import gymnasium as gym
from stable_baselines3 import DQN
from stable_baselines3.common.env_checker import check_env
from cyber_env import CyberSecurityEnv
from levels import make_config

parser = argparse.ArgumentParser()
parser.add_argument("level", nargs="?", default="easy", choices=["easy", "medium", "hard", "switching"])
parser.add_argument("--timesteps", type=int, default=300000)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()


class ScaleReward(gym.RewardWrapper):
    """Divide rewards by 100 so Q-values stay small (raw rewards reach about -1500 per episode).
    Only used for training. Evaluation uses the raw environment."""
    def __init__(self, env, scale=100.0):
        super().__init__(env)
        self.scale = scale

    def reward(self, reward):
        return reward / self.scale


# 1. Environment (check the raw one, train on the scaled one)
check_env(CyberSecurityEnv(config=make_config(args.level)), warn=True)
print("Gymnasium environment check passed successfully!")
env = ScaleReward(CyberSecurityEnv(config=make_config(args.level)))

# 2. DQN agent
model = DQN(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=5e-4,
    buffer_size=100000,
    learning_starts=5000,
    batch_size=64,
    gamma=0.99,
    exploration_fraction=0.3,
    exploration_initial_eps=1.0,
    exploration_final_eps=0.05,
    seed=args.seed,
)

# 3. Train
print(f"Starting training on level '{args.level}' ({args.timesteps} steps)...")
model.learn(total_timesteps=args.timesteps)

# 4. Save (one file per level, so models don't overwrite each other)
model_name = f"dqn_{args.level}"
model.save(model_name)
print(f"Model trained and saved successfully as '{model_name}.zip'!")
