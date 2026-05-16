"""Server-side aggregation and evaluation."""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F

from data_utils import GraphDataset, accuracy
from gcn import SimpleGCN


class FederatedGraphServer:
    """A toy parameter server for FedAvg over local GCN models."""

    def __init__(self, dataset: GraphDataset):
        self.dataset = dataset
        self.global_model = SimpleGCN()

    def get_global_state(self) -> dict[str, torch.Tensor]:
        return copy.deepcopy(self.global_model.state_dict())

    def aggregate(self, client_states: list[dict[str, torch.Tensor]], weights: list[float]) -> None:
        total_weight = sum(weights)
        if total_weight <= 0:
            raise ValueError("Aggregation weights must contain at least one positive value.")

        aggregated = {}
        for key in client_states[0].keys():
            aggregated[key] = sum(
                state[key] * (weight / total_weight)
                for state, weight in zip(client_states, weights)
            )

        self.global_model.load_state_dict(aggregated)

    def evaluate(self) -> dict[str, float]:
        self.global_model.eval()
        with torch.no_grad():
            logits = self.global_model(self.dataset.features, self.dataset.adjacency)
            loss = F.cross_entropy(
                logits[self.dataset.train_mask],
                self.dataset.labels[self.dataset.train_mask],
            ).item()

            return {
                "loss": loss,
                "train_acc": accuracy(logits, self.dataset.labels, self.dataset.train_mask),
                "val_acc": accuracy(logits, self.dataset.labels, self.dataset.val_mask),
                "test_acc": accuracy(logits, self.dataset.labels, self.dataset.test_mask),
            }
