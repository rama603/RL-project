
import csv
import numpy as np

from stable_baselines3 import DQN
from cyber_env import CyberSecurityEnv
from levels import make_config


MODEL_PATH = "dqn_fatima_mixed_mixed-equal_1000000_seed42.zip"

LEVELS = ["easy", "medium", "hard", "switching"]
N_EPISODES = 100

model = DQN.load(MODEL_PATH, device="cpu")

results = []

for level in LEVELS:

    print(f"\n{'=' * 50}")
    print(f"EVALUATING ON: {level.upper()}")
    print(f"{'=' * 50}")

    env = CyberSecurityEnv(config=make_config(level))

    rewards = []
    damages = []
    unavailable = []
    action_costs = []
    server_compromises = []

    for episode in range(N_EPISODES):

        obs, info = env.reset(seed=1000 + episode)

        terminated = False
        truncated = False

        total_reward = 0
        total_damage = 0
        total_unavailable = 0
        total_action_cost = 0
        server_ever_compromised = False
        steps = 0

        while not (terminated or truncated):

            action, _ = model.predict(
                obs, deterministic=True
            )

            obs, reward, terminated, truncated, info = (
                env.step(int(action))
            )

            total_reward += reward
            total_damage += info["security_damage"]
            total_unavailable += info["unavailable_count"]
            total_action_cost += info["action_cost"]

            if info["server_compromised"]:
                server_ever_compromised = True

            steps += 1

        rewards.append(total_reward)
        damages.append(total_damage)
        unavailable.append(total_unavailable)
        action_costs.append(total_action_cost)
        server_compromises.append(server_ever_compromised)

        results.append({
            "level": level,
            "episode": episode + 1,
            "seed": 1000 + episode,
            "reward": total_reward,
            "security_damage": total_damage,
            "unavailable_host_steps": total_unavailable,
            "action_cost": total_action_cost,
            "server_compromised": int(server_ever_compromised),
            "steps": steps
        })

    print(f"Mean reward: {np.mean(rewards):.2f}")
    print(f"Reward std: {np.std(rewards):.2f}")
    print(f"Mean security damage: {np.mean(damages):.2f}")
    print(f"Mean unavailable host-steps: {np.mean(unavailable):.2f}")
    print(f"Mean action cost: {np.mean(action_costs):.2f}")
    print(
        f"Server compromised: "
        f"{100*np.mean(server_compromises):.1f}% of episodes"
    )

    env.close()


with open("mixed_evaluation.csv", "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

print("\nEvaluation completed!")
print("Results saved to mixed_evaluation.csv")
