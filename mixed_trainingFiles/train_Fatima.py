import argparse
import json
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import DQN
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

from cyber_env import CyberSecurityEnv
from levels import make_config
from mixed_trainingFiles.mixed_env import MixedDifficultyEnv



# --------------------------------------------------
# 1. Arguments
# --------------------------------------------------

parser = argparse.ArgumentParser(
    description="Train a DQN cybersecurity defender"
)

parser.add_argument(
    "level",
    choices=["easy", "medium", "hard", "mixed"],
    help="Training difficulty"
)

parser.add_argument("--timesteps", type=int, default=300000)
parser.add_argument("--seed", type=int, default=42)

parser.add_argument("--learning-rate", type=float, default=5e-4)
parser.add_argument("--gamma", type=float, default=0.99)

parser.add_argument("--exploration-fraction", type=float, default=0.3)
parser.add_argument("--exploration-initial-eps", type=float, default=1.0)
parser.add_argument("--exploration-final-eps", type=float, default=0.05)

parser.add_argument("--learning-starts", type=int, default=5000)
parser.add_argument("--batch-size", type=int, default=64)
parser.add_argument("--buffer-size", type=int, default=100000)

parser.add_argument("--run-name", type=str, default="baseline")

args = parser.parse_args()


# --------------------------------------------------
# 2. Reward scaling
# --------------------------------------------------

class ScaleReward(gym.RewardWrapper):

    """Scale training rewards without changing environment dynamics."""

    def __init__(self, env, scale=100.0):
        super().__init__(env)
        self.scale = scale

    def reward(self, reward):
        return reward / self.scale


# --------------------------------------------------
# 3. Experiment folders
# --------------------------------------------------

experiment_name = (
    f"dqn_{args.level}_{args.run_name}_"
    f"{args.timesteps}_seed{args.seed}"
)

run_dir = Path("training_runs") / experiment_name
run_dir.mkdir(parents=True, exist_ok=True)

model_dir = Path("models")
model_dir.mkdir(exist_ok=True)


# --------------------------------------------------
# 4. Environment
# --------------------------------------------------

if args.level == "mixed":
    raw_env = MixedDifficultyEnv()
else:
    raw_env = CyberSecurityEnv(
        config=make_config(args.level)
    )


check_env(raw_env, warn=True)

print("Environment check passed!")

# Monitor records ORIGINAL, unscaled episode rewards.
monitored_env = Monitor(
    raw_env,
    filename=str(run_dir / "training"),
    info_keywords=("difficulty_level",) if args.level == "mixed" else ()
)

# DQN receives scaled rewards.
env = ScaleReward(monitored_env)


# --------------------------------------------------
# 5. DQN
# --------------------------------------------------

model = DQN(
    "MlpPolicy",
    env,
    verbose=1,

    learning_rate=args.learning_rate,
    buffer_size=args.buffer_size,
    learning_starts=args.learning_starts,
    batch_size=args.batch_size,
    gamma=args.gamma,

    exploration_fraction=args.exploration_fraction,
    exploration_initial_eps=args.exploration_initial_eps,
    exploration_final_eps=args.exploration_final_eps,

    seed=args.seed,
    device="cpu"
)


# --------------------------------------------------
# 6. Training
# --------------------------------------------------

print("\nStarting DQN training")
print("Level:", args.level)
print("Timesteps:", args.timesteps)
print("Gamma:", args.gamma)
print("Learning rate:", args.learning_rate)
print("Exploration fraction:", args.exploration_fraction)
print("Seed:", args.seed)

try:
    model.learn(
        total_timesteps=args.timesteps,
        progress_bar=True
    )

finally:
    env.close()


# --------------------------------------------------
# 7. Save model
# --------------------------------------------------

model_path = model_dir / experiment_name

model.save(str(model_path))

print("\nModel saved:", str(model_path) + ".zip")


# --------------------------------------------------
# 8. Save experiment configuration
# --------------------------------------------------

configuration = vars(args)

configuration["model_path"] = str(model_path) + ".zip"

with open(run_dir / "config.json", "w") as f:
    json.dump(configuration, f, indent=4)

print("Configuration saved.")

print("\nTraining completed successfully!")
