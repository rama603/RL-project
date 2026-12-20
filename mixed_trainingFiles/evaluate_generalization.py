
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

levels = ["easy", "medium", "hard", "switching"]
N_EPISODES = 100

results = []

for model_name, model_path in models.items():

    print(f"\n{'='*55}")
    print(f"MODEL: {model_name}")
    print(f"{'='*55}")

    model = DQN.load(model_path, device="cpu")

    for level in levels:

        print(f"\nTesting on {level}...")

        env = CyberSecurityEnv(config=make_config(level))

        rewards = []
        lengths = []

        for episode in range(N_EPISODES):

            obs, info = env.reset(seed=1000 + episode)

            terminated = False
            truncated = False
            total_reward = 0
            steps = 0

            while not (terminated or truncated):

                action, _ = model.predict(
                    obs, deterministic=True
                )

                obs, reward, terminated, truncated, info = (
                    env.step(int(action))
                )

                total_reward += reward
                steps += 1

            rewards.append(total_reward)
            lengths.append(steps)

            results.append({
                "model": model_name,
                "training_level": "easy",
                "testing_level": level,
                "episode": episode + 1,
                "seed": 1000 + episode,
                "reward": total_reward,
                "steps": steps
            })

        print(f"Mean reward: {np.mean(rewards):.2f}")
        print(f"Std reward:  {np.std(rewards):.2f}")
        print(f"Mean episode length: {np.mean(lengths):.2f}")

        env.close()


with open("fatima_generalization.csv", "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "model",
            "training_level",
            "testing_level",
            "episode",
            "seed",
            "reward",
            "steps"
        ]
    )

    writer.writeheader()
    writer.writerows(results)


print("\nGeneralization evaluation completed!")
print("Results saved to fatima_generalization.csv")
