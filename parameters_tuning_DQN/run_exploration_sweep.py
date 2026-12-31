
import csv
import subprocess
import sys
from pathlib import Path
from statistics import mean, pstdev

HERE = Path(__file__).resolve().parent   # parameters_tuning_DQN/ (result CSVs)
ROOT = HERE.parent                       # repository root (training script, models/, training_runs/)

LEVELS = ["easy", "medium", "hard"]
EXPLORATION_FRACTIONS = [0.1, 0.3, 0.5]

LEARNING_RATES = {
    "easy": 0.0005,
    "medium": 0.0001,
    "hard": 0.001,
}

GAMMA = 0.99
TIMESTEPS = 100_000
SEED = 42

TRAIN_SCRIPT = ROOT / "train_Fatima.py"
RESULTS_FILE = HERE / "exploration_sweep_fresh_results.csv"

results = []


def read_training_rewards(monitor_path):
    with open(monitor_path, "r", newline="") as f:
        reader = csv.DictReader(
            line for line in f if not line.startswith("#")
        )
        rows = list(reader)

    rewards = [float(row["r"]) for row in rows]
    steps = sum(int(float(row["l"])) for row in rows)

    return rewards, steps


for level in LEVELS:
    for fraction in EXPLORATION_FRACTIONS:

        lr = LEARNING_RATES[level]

        # New names, independent of earlier experiments
        run_name = f"explorefresh{int(round(fraction * 100))}"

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
        print(f"Learning rate: {lr}")
        print(f"Gamma: {GAMMA}")
        print(f"Exploration fraction: {fraction}")
        print(f"Training steps: {TIMESTEPS}")
        print("=" * 60)

        # Reuse only complete runs from THIS fresh sweep.
        complete = False

        if model_path.exists() and monitor_path.exists():
            rewards, recorded_steps = read_training_rewards(
                monitor_path
            )

            complete = (
                recorded_steps >= TIMESTEPS
                and len(rewards) > 0
            )

        if complete:
            print("Completed run found. Skipping retraining.")

        else:
            # Avoid overwriting a partially completed run.
            if model_path.exists() or monitor_path.exists():
                raise RuntimeError(
                    f"Incomplete previous run: {experiment_name}. "
                    "Preserve its files and resolve it before retrying."
                )

            command = [
                sys.executable,
                str(TRAIN_SCRIPT),
                level,
                "--timesteps", str(TIMESTEPS),
                "--seed", str(SEED),
                "--gamma", str(GAMMA),
                "--learning-rate", str(lr),
                "--exploration-fraction", str(fraction),
                "--run-name", run_name,
            ]

            subprocess.run(
                command,
                cwd=ROOT,
                check=True
            )

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model was not saved: {model_path}"
            )

        if not monitor_path.exists():
            raise FileNotFoundError(
                f"Monitor file missing: {monitor_path}"
            )

        rewards, recorded_steps = read_training_rewards(
            monitor_path
        )

        if not rewards or recorded_steps < TIMESTEPS:
            raise RuntimeError(
                f"Training not completed: {experiment_name}. "
                f"Recorded steps: {recorded_steps}"
            )

        last_20 = rewards[-20:]
        last_100 = rewards[-100:]

        result = {
            "level": level,
            "learning_rate": lr,
            "gamma": GAMMA,
            "exploration_fraction": fraction,
            "seed": SEED,
            "timesteps": TIMESTEPS,
            "episodes": len(rewards),
            "last_20_mean_reward": mean(last_20),
            "last_20_std": pstdev(last_20),
            "last_100_mean_reward": mean(last_100),
            "last_100_std": pstdev(last_100),
            "model_path": str(model_path.relative_to(ROOT)),
        }

        results.append(result)

        # Save after EACH experiment.
        with open(RESULTS_FILE, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=result.keys()
            )
            writer.writeheader()
            writer.writerows(results)

        print(
            f"Completed {len(results)}/9 experiments"
        )
        print(
            f"Last 100 episodes mean reward: "
            f"{result['last_100_mean_reward']:.2f}"
        )


print("\n" + "=" * 60)
print("EXPLORATION SWEEP COMPLETED SUCCESSFULLY")
print(f"Total configurations: {len(results)}")
print(f"Results saved to: {RESULTS_FILE}")
print("=" * 60)
