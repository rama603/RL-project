
import csv
import subprocess
import sys
from pathlib import Path
from statistics import mean, pstdev

HERE = Path(__file__).resolve().parent   # parameters_tuning_DQN/ (result CSVs)
ROOT = HERE.parent                       # repository root (training script, models/, training_runs/)

LEVELS = ["easy", "medium", "hard"]
GAMMAS = [0.90, 0.95, 0.99]

TIMESTEPS = 100_000
SEED = 42

TRAIN_SCRIPT = ROOT / "train_Fatima.py"
RESULTS_FILE = HERE / "gamma_sweep_results.csv"


def read_training_rewards(monitor_path):

    with open(monitor_path, "r") as f:
        next(f)  # Skip Monitor metadata

        reader = csv.DictReader(f)
        rewards = [float(row["r"]) for row in reader]

    return rewards


results = []

for gamma in GAMMAS:

    for level in LEVELS:

        run_name = f"gamma{int(gamma * 100):03d}"

        experiment_name = (
            f"dqn_{level}_{run_name}_"
            f"{TIMESTEPS}_seed{SEED}"
        )

        print("\n" + "=" * 55)
        print(f"Gamma: {gamma} | Level: {level}")
        print("=" * 55)

        command = [
            sys.executable,
            str(TRAIN_SCRIPT),
            level,
            "--timesteps", str(TIMESTEPS),
            "--gamma", str(gamma),
            "--seed", str(SEED),
            "--run-name", run_name,
        ]

        subprocess.run(command, cwd=ROOT, check=True)

        monitor_path = (
            ROOT / "training_runs" /
            experiment_name / "training.monitor.csv"
        )

        rewards = read_training_rewards(monitor_path)

        last_rewards = rewards[-20:]

        result = {
            "level": level,
            "gamma": gamma,
            "seed": SEED,
            "timesteps": TIMESTEPS,
            "completed_episodes": len(rewards),
            "last_20_mean_training_reward": mean(last_rewards),
            "last_20_reward_std": pstdev(last_rewards),
            "model": f"models/{experiment_name}.zip",
            "monitor": str(monitor_path.relative_to(ROOT)),
        }

        results.append(result)

        # Save after every run so results aren't lost.
        with open(RESULTS_FILE, "w", newline="") as f:

            writer = csv.DictWriter(
                f,
                fieldnames=result.keys()
            )

            writer.writeheader()
            writer.writerows(results)

        print("Training episodes:", len(rewards))
        print(
            "Last 20 training episodes mean:",
            round(mean(last_rewards), 2)
        )

print("\nGAMMA SWEEP COMPLETED")
print("Results saved to:", RESULTS_FILE)
