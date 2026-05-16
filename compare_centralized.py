"""Train a centralized GCN as a simple comparison baseline."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

import config
from data_utils import accuracy, generate_synthetic_graph, set_seed
from gcn import SimpleGCN


def main() -> None:
    set_seed(config.SEED)
    Path("results").mkdir(exist_ok=True)

    dataset = generate_synthetic_graph()
    model = SimpleGCN()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )

    history = []
    total_epochs = config.FED_ROUNDS * config.LOCAL_EPOCHS

    print("Starting centralized GCN baseline.")
    print(f"Total epochs: {total_epochs}")

    for epoch in range(1, total_epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(dataset.features, dataset.adjacency)
        loss = F.cross_entropy(logits[dataset.train_mask], dataset.labels[dataset.train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(dataset.features, dataset.adjacency)
            record = {
                "epoch": epoch,
                "loss": float(loss.item()),
                "train_acc": accuracy(logits, dataset.labels, dataset.train_mask),
                "val_acc": accuracy(logits, dataset.labels, dataset.val_mask),
                "test_acc": accuracy(logits, dataset.labels, dataset.test_mask),
            }
        history.append(record)

        if epoch % config.LOCAL_EPOCHS == 0:
            print(
                f"Epoch {epoch:03d} | "
                f"train={record['train_acc']:.3f} | "
                f"val={record['val_acc']:.3f} | "
                f"test={record['test_acc']:.3f}"
            )

    pd.DataFrame(history).to_csv(config.CENTRALIZED_HISTORY_PATH, index=False)
    print(f"Saved centralized training history to {config.CENTRALIZED_HISTORY_PATH}")


if __name__ == "__main__":
    main()
