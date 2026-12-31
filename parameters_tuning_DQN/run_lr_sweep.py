
import csv
import subprocess
import sys
from pathlib import Path
from statistics import mean, pstdev

HERE = Path(__file__).resolve().parent   # parameters_tuning_DQN/ (result CSVs)
ROOT = HERE.parent                       # repository root (training script, models/, training_runs/)

LEVELS = ["easy", "medium", "hard"]
LEARNING_RATES = [0.0001, 0.0005, 0.001]

GAMMA = 0.99
TIMESTEPS = 100_000
SEED = 42

RESULTS_FILE = HERE / "lr_sweep_results.csv"
TRAIN_SCRIPT = ROOT / "train_Fatima.py"

results = []


def read_training_rewards(monitor_path):
    with open(monitor_path, "r") as f:
        next(f)  # Skip Monitor metadata
        reader = csv.DictReader(f)
        return [float(row["r"]) for row in reader]


for learning_rate in LEARNING_RATES:
    for level in LEVELS:

        # Reuse previously trained gamma=0.99 models
        # for the original learning rate.
        if learning_rate == 0.0005:
            run_name = "gamma099"
        else:
            run_name = f"lr{learning_rate:.4f}"

        experiment_name = (
            f"dqn_{level}_{run_name}_"
            f"{TIMESTEPS}_seed{SEED}"
        )

        model_path = (
            ROOT / "models" / f"{experiment_name}.zip"
        )

        monitor_path = (
            ROOT / "training_runs" /
            experiment_name / "training.monitor.csv"
        )

        print("\n" + "=" * 60)
        print(f"Level: {level}")
        print(f"Learning rate: {learning_rate}")
        print(f"Gamma: {GAMMA}")
        print("=" * 60)

        # Train only when a complete run is unavailable.
        if model_path.exists() and monitor_path.exists():
            print("Existing completed run found. Reusing it.")
        else:
            command = [
                sys.executable,
                str(TRAIN_SCRIPT),
                level,
                "--timesteps", str(TIMESTEPS),
                "--seed", str(SEED),
                "--gamma", str(GAMMA),
                "--learning-rate", str(learning_rate),
                "--run-name", run_name,
            ]

            subprocess.run(
                command,
                cwd=ROOT,
                check=True
            )

        rewards = read_training_rewards(monitor_path)

        last_20 = rewards[-20:]
        last_100 = rewards[-100:]

        result = {
            "level": level,
            "learning_rate": learning_rate,
            "gamma": GAMMA,
            "seed": SEED,
            "timesteps": TIMESTEPS,
            "episodes": len(rewards),
            "last_20_mean_reward": mean(last_20),
            "last_20_std": pstdev(last_20),
            "last_100_mean_reward": mean(last_100),
            "last_100_std": pstdev(last_100),
            "model_path": str(model_path.relative_to(ROOT)),
            "monitor_path": str(
                monitor_path.relative_to(ROOT)
            ),
        }

        results.append(result)

        # Save immediately after each completed experiment.
        with open(RESULTS_FILE, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=result.keys()
            )
            writer.writeheader()
            writer.writerows(results)

        print(
            f"Last 100 training episodes: "
            f"{result['last_100_mean_reward']:.2f}"
        )


print("\nLEARNING-RATE SWEEP COMPLETED")
print("Results saved to:", RESULTS_FILE)
