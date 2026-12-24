"""Train a PPO agent on the mixed-difficulty cyber defense environment.

Run one seed per process, for example:
    python train_ppo.py --seed 42 --timesteps 1000000
    python train_ppo.py --seed 123 --timesteps 1000000
    python train_ppo.py --seed 456 --timesteps 1000000

The environment reward is divided by 100 during training, matching the
reward scaling used by the project's DQN training script. Evaluation should
use the raw, unscaled environment reward.
"""

import argparse
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

# mixed_env.py lives in mixed_trainingFiles/; import it from there so the script runs from the
# repository root (python train_ppo.py ...) like every other script.
from mixed_trainingFiles.mixed_env import MixedDifficultyEnv


class ScaleReward(gym.RewardWrapper):
    """Scale training rewards while leaving the underlying environment intact."""

    def __init__(self, env, scale: float = 100.0):
        super().__init__(env)
        self.scale = float(scale)

    def reward(self, reward):
        return reward / self.scale


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train PPO on the mixed-difficulty cyber defense environment."
    )
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="results/ppo_mix")
    parser.add_argument("--checkpoint-freq", type=int, default=100_000)
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    model_dir = output_dir / "models"
    log_dir = output_dir / "logs"
    checkpoint_dir = output_dir / "checkpoints"

    for directory in (model_dir, log_dir, checkpoint_dir):
        directory.mkdir(parents=True, exist_ok=True)

    # Validate the original mixed environment before adding training wrappers.
    check_env(MixedDifficultyEnv(), warn=True)
    print("MixedDifficultyEnv check passed.")

    # Monitor records episode statistics; ScaleReward matches DQN's training scale.
    env = MixedDifficultyEnv()
    env.reset(seed=args.seed)
    env = Monitor(env, filename=str(log_dir / f"monitor_seed_{args.seed}"))
    env = ScaleReward(env, scale=100.0)

    checkpoint_callback = CheckpointCallback(
        save_freq=max(args.checkpoint_freq, 1),
        save_path=str(checkpoint_dir),
        name_prefix=f"ppo_mix_seed_{args.seed}",
        verbose=1,
    )

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=1,
        seed=args.seed,
        device="auto",
    )

    print(
        f"Starting PPO training: MixedDifficultyEnv, seed={args.seed}, "
        f"timesteps={args.timesteps:,}"
    )
    model.learn(
        total_timesteps=args.timesteps,
        callback=checkpoint_callback,
        progress_bar=False,
    )

    model_path = model_dir / f"ppo_mix_seed_{args.seed}"
    model.save(str(model_path))
    env.close()

    print(f"Training finished. Model saved to: {model_path}.zip")
    print(f"Training logs and checkpoints are under: {output_dir}")


if __name__ == "__main__":
    main()
