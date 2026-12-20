
import csv
import numpy as np

from stable_baselines3 import DQN
from cyber_env import CyberSecurityEnv
from levels import make_config


models = {
    "baseline_lr_0005":
        "dqn_fatima_easy_reproduce-baseline_300000_seed0.zip",

    "low_lr_0001":
        "dqn_fatima_easy_lr-1e-4_300000_seed0.zip",

    "high_lr_001":
        "dqn_fatima_easy_lr-1e-3_300000_seed0.zip",
}

N_EPISODES = 100
results = []

for name, model_path in models.items():

    print(f"\nEvaluating {name}...")

    model = DQN.load(model_path, device="cpu")
    env = CyberSecurityEnv(config=make_config("easy"))

    episode_rewards = []

    for episode in range(N_EPISODES):

        obs, info = env.reset(seed=1000 + episode)

        terminated = False
        truncated = False
        total_reward = 0

        while not (terminated or truncated):

            action, _ = model.predict(
                obs, deterministic=True
            )

            obs, reward, terminated, truncated, info = (
                env.step(int(action))
            )

            total_reward += reward

        episode_rewards.append(total_reward)

        results.append({
            "model": name,
            "episode": episode + 1,
            "seed": 1000 + episode,
            "reward": total_reward
        })

    print(f"Mean reward: {np.mean(episode_rewards):.2f}")
    print(f"Std reward:  {np.std(episode_rewards):.2f}")

    env.close()


with open("fatima_evaluation.csv", "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=["model", "episode", "seed", "reward"]
    )

    writer.writeheader()
    writer.writerows(results)

print("\nEvaluation completed!")
print("Results saved to fatima_evaluation.csv")
