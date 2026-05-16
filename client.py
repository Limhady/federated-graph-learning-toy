"""Client-side local training logic."""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F

import config
from data_utils import accuracy
from gcn import SimpleGCN
from graph_partition import LocalGraphData


class FederatedGraphClient:
    """A toy client that trains a local GCN on its own subgraph."""

    def __init__(self, local_data: LocalGraphData):
        self.local_data = local_data

    def train(self, global_state_dict: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        model = SimpleGCN()
        model.load_state_dict(copy.deepcopy(global_state_dict))
        model.train()

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY,
        )

        for _ in range(config.LOCAL_EPOCHS):
            optimizer.zero_grad()
            logits = model(self.local_data.features, self.local_data.adjacency)
            loss = F.cross_entropy(
                logits[self.local_data.train_mask],
                self.local_data.labels[self.local_data.train_mask],
            )
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(self.local_data.features, self.local_data.adjacency)
            train_acc = accuracy(logits, self.local_data.labels, self.local_data.train_mask)
            val_acc = accuracy(logits, self.local_data.labels, self.local_data.val_mask)

        metrics = {
            "client_id": float(self.local_data.client_id),
            "train_size": float(self.local_data.train_size),
            "local_train_acc": train_acc,
            "local_val_acc": val_acc,
        }

        return copy.deepcopy(model.state_dict()), metrics
