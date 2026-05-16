"""Plot federated graph learning accuracy curves."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import config


def main() -> None:
    history_path = Path(config.FED_HISTORY_PATH)
    if not history_path.exists():
        raise FileNotFoundError(
            f"{config.FED_HISTORY_PATH} not found. Run `python train_fed_graph.py` first."
        )

    Path("figures").mkdir(exist_ok=True)
    df = pd.read_csv(history_path)

    plt.figure(figsize=(8, 5))
    plt.plot(df["round"], df["global_train_acc"], marker="o", label="Train Accuracy")
    plt.plot(df["round"], df["global_val_acc"], marker="s", label="Validation Accuracy")
    plt.plot(df["round"], df["global_test_acc"], marker="^", label="Test Accuracy")
    plt.xlabel("Federated Round")
    plt.ylabel("Accuracy")
    plt.title("Federated Graph Learning Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(config.FED_FIGURE_PATH, dpi=150)
    print(f"Saved figure to {config.FED_FIGURE_PATH}")


if __name__ == "__main__":
    main()
