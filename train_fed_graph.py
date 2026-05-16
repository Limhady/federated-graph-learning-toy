"""Run the federated graph learning toy experiment."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import config
from client import FederatedGraphClient
from data_utils import generate_synthetic_graph, set_seed
from graph_partition import partition_by_label_blocks
from server import FederatedGraphServer


def main() -> None:
    set_seed(config.SEED)
    Path("results").mkdir(exist_ok=True)

    dataset = generate_synthetic_graph()
    local_graphs = partition_by_label_blocks(dataset, config.NUM_CLIENTS)
    clients = [FederatedGraphClient(local_data) for local_data in local_graphs]
    server = FederatedGraphServer(dataset)

    history = []

    print("Starting federated graph learning experiment.")
    print(f"Number of clients: {config.NUM_CLIENTS}")
    print(f"Federated rounds: {config.FED_ROUNDS}")

    for round_id in range(1, config.FED_ROUNDS + 1):
        global_state = server.get_global_state()

        client_states = []
        aggregation_weights = []
        client_train_acc = []
        client_val_acc = []

        for client in clients:
            state, metrics = client.train(global_state)
            client_states.append(state)
            aggregation_weights.append(metrics["train_size"])
            client_train_acc.append(metrics["local_train_acc"])
            client_val_acc.append(metrics["local_val_acc"])

        server.aggregate(client_states, aggregation_weights)
        global_metrics = server.evaluate()

        record = {
            "round": round_id,
            "global_loss": global_metrics["loss"],
            "global_train_acc": global_metrics["train_acc"],
            "global_val_acc": global_metrics["val_acc"],
            "global_test_acc": global_metrics["test_acc"],
            "mean_client_train_acc": sum(client_train_acc) / len(client_train_acc),
            "mean_client_val_acc": sum(client_val_acc) / len(client_val_acc),
        }
        history.append(record)

        print(
            f"Round {round_id:02d} | "
            f"train={record['global_train_acc']:.3f} | "
            f"val={record['global_val_acc']:.3f} | "
            f"test={record['global_test_acc']:.3f}"
        )

    pd.DataFrame(history).to_csv(config.FED_HISTORY_PATH, index=False)
    print(f"Saved federated training history to {config.FED_HISTORY_PATH}")


if __name__ == "__main__":
    main()
