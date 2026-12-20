
import csv
import numpy as np

from stable_baselines3 import DQN
from cyber_env import CyberSecurityEnv
from levels import make_config


LEVELS = ["easy", "medium", "hard", "switching"]
N_EPISODES = 100

MIXED_MODEL = "dqn_fatima_mixed_mixed-equal_300000_seed42.zip"

SPECIALIZED_MODELS = {
    "easy": "dqn_easy.zip",
    "medium": "dqn_medium.zip",
    "hard": "dqn_hard.zip",
    "switching": "dqn_switching.zip",
}

ACTION_NAMES = [
    "Monitor",
    "Block_PC1", "Block_PC2", "Block_PC3",
    "Block_PC4", "Block_Server",
    "Patch_PC1", "Patch_PC2", "Patch_PC3",
    "Patch_PC4", "Patch_Server",
    "Isolate_PC1", "Isolate_PC2", "Isolate_PC3",
    "Isolate_PC4", "Isolate_Server",
]

episode_results = []
action_results = []
summary_results = []


def evaluate_model(model_path, policy_name, level):

    print(f"\nEvaluating {policy_name} on {level}...")

    model = DQN.load(model_path, device="cpu")
    env = CyberSecurityEnv(config=make_config(level))

    rewards = []
    damages = []
    unavailable_steps = []
    action_costs = []
    server_compromises = []
    new_compromises = []

    action_counts = np.zeros(16, dtype=int)

    try:
        for episode in range(N_EPISODES):

            obs, info = env.reset(seed=1000 + episode)

            terminated = False
            truncated = False

            total_reward = 0
            total_damage = 0
            total_unavailable = 0
            total_cost = 0
            total_new_compromises = 0

            server_ever_compromised = False
            steps = 0

            while not (terminated or truncated):

                action, _ = model.predict(
                    obs, deterministic=True
                )

                action = int(action)
                action_counts[action] += 1

                obs, reward, terminated, truncated, info = (
                    env.step(action)
                )

                total_reward += reward
                total_damage += info["security_damage"]
                total_unavailable += info["unavailable_count"]
                total_cost += info["action_cost"]

                total_new_compromises += len(
                    info["new_compromises"]
                )

                if info["server_compromised"]:
                    server_ever_compromised = True

                steps += 1

            rewards.append(total_reward)
            damages.append(total_damage)
            unavailable_steps.append(total_unavailable)
            action_costs.append(total_cost)
            server_compromises.append(
                server_ever_compromised
            )
            new_compromises.append(total_new_compromises)

            episode_results.append({
                "policy": policy_name,
                "evaluation_level": level,
                "episode": episode + 1,
                "seed": 1000 + episode,
                "reward": total_reward,
                "security_damage": total_damage,
                "unavailable_host_steps": total_unavailable,
                "action_cost": total_cost,
                "new_compromises": total_new_compromises,
                "server_compromised": int(
                    server_ever_compromised
                ),
                "steps": steps,
            })

    finally:
        env.close()

    summary = {
        "policy": policy_name,
        "evaluation_level": level,
        "episodes": N_EPISODES,
        "mean_reward": np.mean(rewards),
        "std_reward": np.std(rewards, ddof=1),
        "mean_security_damage": np.mean(damages),
        "mean_unavailable_host_steps": np.mean(
            unavailable_steps
        ),
        "mean_action_cost": np.mean(action_costs),
        "mean_new_compromises": np.mean(new_compromises),
        "server_compromise_percent":
            100 * np.mean(server_compromises),
    }

    summary_results.append(summary)

    total_actions = action_counts.sum()

    for action_id, count in enumerate(action_counts):

        action_results.append({
            "policy": policy_name,
            "evaluation_level": level,
            "action_id": action_id,
            "action_name": ACTION_NAMES[action_id],
            "count": count,
            "percentage": (
                100 * count / total_actions
                if total_actions else 0
            ),
        })

    print(f"Mean reward: {summary['mean_reward']:.2f}")
    print(f"Reward std: {summary['std_reward']:.2f}")
    print(
        f"Mean security damage: "
        f"{summary['mean_security_damage']:.2f}"
    )
    print(
        f"Mean unavailable host-steps: "
        f"{summary['mean_unavailable_host_steps']:.2f}"
    )
    print(
        f"Server compromised: "
        f"{summary['server_compromise_percent']:.1f}%"
    )
    print(
        f"Mean new compromises: "
        f"{summary['mean_new_compromises']:.2f}"
    )


# Evaluate each specialized agent on its own scenario.
for level in LEVELS:

    evaluate_model(
        SPECIALIZED_MODELS[level],
        "specialized",
        level
    )


# Evaluate the mixed agent on all four scenarios.
for level in LEVELS:

    evaluate_model(
        MIXED_MODEL,
        "mixed",
        level
    )


# Save episode-level results.
with open(
        "specialized_mixed_episodes.csv",
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=episode_results[0].keys()
    )

    writer.writeheader()
    writer.writerows(episode_results)


# Save summary results.
with open(
        "specialized_mixed_summary.csv",
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=summary_results[0].keys()
    )

    writer.writeheader()
    writer.writerows(summary_results)


# Save action distributions.
with open(
        "specialized_mixed_actions.csv",
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=action_results[0].keys()
    )

    writer.writeheader()
    writer.writerows(action_results)


print("\n" + "=" * 55)
print("COMPARISON COMPLETED")
print("=" * 55)

for result in summary_results:

    print(
        f"{result['policy']:12} | "
        f"{result['evaluation_level']:10} | "
        f"Reward: {result['mean_reward']:9.2f} | "
        f"Damage: {result['mean_security_damage']:8.2f}"
    )

print("\nSaved:")
print("- specialized_mixed_episodes.csv")
print("- specialized_mixed_summary.csv")
print("- specialized_mixed_actions.csv")
