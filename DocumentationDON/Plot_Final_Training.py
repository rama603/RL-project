from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent

LEVELS = ["medium", "hard"]
SEEDS = [42, 123, 456]
TIMESTEPS = 1_000_000

results = []

for level in LEVELS:

    plt.figure(figsize=(10, 6))

    for seed in SEEDS:

        run_name = (
            f"dqn_{level}_final1m_"
            f"{TIMESTEPS}_seed{seed}"
        )

        monitor_path = (
            ROOT / "training_runs" /
            run_name / "training.monitor.csv"
        )

        df = pd.read_csv(monitor_path, comment="#")

        # Convert episode lengths into total timesteps
        df["steps"] = df["l"].cumsum()

        # Smooth reward over 200 episodes
        df["smooth_reward"] = (
            df["r"].rolling(200, min_periods=1).mean()
        )

        plt.plot(
            df["steps"],
            df["smooth_reward"],
            label=f"Seed {seed}",
            linewidth=1.5
        )

        results.append({
            "level": level,
            "seed": seed,
            "timesteps": TIMESTEPS,
            "episodes": len(df),
            "first_100_mean": df["r"].head(100).mean(),
            "last_100_mean": df["r"].tail(100).mean(),
            "last_100_std": df["r"].tail(100).std(),
        })

    plt.title(f"DQN Training — {level.capitalize()}")
    plt.xlabel("Training Timesteps")
    plt.ylabel("Mean Episode Reward (200-episode rolling)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output = ROOT / f"{level}_training_curve.png"
    plt.savefig(output, dpi=200)
    plt.close()

    print(f"Saved: {output.name}")

summary = pd.DataFrame(results)

summary.to_csv(
    ROOT / "final_training_summary.csv",
    index=False
)

print("\nFINAL TRAINING SUMMARY")
print(summary.round(2).to_string(index=False))
print("\nAll results saved successfully!")
