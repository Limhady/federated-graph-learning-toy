"""Graph partition utilities for simulating client-side local subgraphs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

import config
from data_utils import GraphDataset, normalize_adjacency


@dataclass
class LocalGraphData:
    client_id: int
    node_indices: np.ndarray
    features: torch.Tensor
    labels: torch.Tensor
    adjacency: torch.Tensor
    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor

    @property
    def train_size(self) -> int:
        return int(self.train_mask.sum().item())


def partition_by_label_blocks(dataset: GraphDataset, num_clients: int = config.NUM_CLIENTS) -> list[LocalGraphData]:
    """Partition nodes into clients.

    This simple method shuffles nodes within each class and distributes them
    across clients, making every client contain multiple classes. It avoids the
    extreme case in which one client has only one class and cannot train well.
    """
    rng = np.random.default_rng(config.SEED)
    labels_np = dataset.labels.numpy()

    client_nodes = [[] for _ in range(num_clients)]
    for class_id in np.unique(labels_np):
        class_nodes = np.where(labels_np == class_id)[0]
        rng.shuffle(class_nodes)
        chunks = np.array_split(class_nodes, num_clients)
        for client_id, chunk in enumerate(chunks):
            client_nodes[client_id].extend(chunk.tolist())

    local_data = []
    full_adj = dataset.adjacency.numpy()

    for client_id, nodes in enumerate(client_nodes):
        nodes = np.array(sorted(nodes), dtype=np.int64)

        # Reconstruct an unnormalized-looking binary matrix approximately for
        # subgraph normalization. For a toy project this is sufficient.
        sub_adj_dense = (full_adj[np.ix_(nodes, nodes)] > 0).astype(np.float32)
        np.fill_diagonal(sub_adj_dense, 0.0)
        local_adj = normalize_adjacency(sub_adj_dense)

        local_data.append(
            LocalGraphData(
                client_id=client_id,
                node_indices=nodes,
                features=dataset.features[nodes],
                labels=dataset.labels[nodes],
                adjacency=local_adj,
                train_mask=dataset.train_mask[nodes],
                val_mask=dataset.val_mask[nodes],
                test_mask=dataset.test_mask[nodes],
            )
        )

    return local_data
