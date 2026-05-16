"""Synthetic graph generation utilities.

The graph is intentionally small and easy to inspect. Nodes are divided into
several communities, and each community corresponds to one class label.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import networkx as nx
import numpy as np
import torch

import config


@dataclass
class GraphDataset:
    graph: nx.Graph
    features: torch.Tensor
    labels: torch.Tensor
    adjacency: torch.Tensor
    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor


def set_seed(seed: int = config.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def normalize_adjacency(adjacency: np.ndarray) -> torch.Tensor:
    """Return symmetric normalized adjacency with self-loops."""
    adjacency = adjacency.astype(np.float32)
    adjacency = adjacency + np.eye(adjacency.shape[0], dtype=np.float32)
    degrees = adjacency.sum(axis=1)
    degrees_inv_sqrt = np.power(degrees, -0.5)
    degrees_inv_sqrt[np.isinf(degrees_inv_sqrt)] = 0.0
    degree_matrix = np.diag(degrees_inv_sqrt)
    normalized = degree_matrix @ adjacency @ degree_matrix
    return torch.tensor(normalized, dtype=torch.float32)


def generate_synthetic_graph() -> GraphDataset:
    """Generate a small community graph with node features and labels."""
    set_seed(config.SEED)

    sizes = [config.NUM_NODES // config.NUM_CLASSES] * config.NUM_CLASSES
    sizes[-1] += config.NUM_NODES - sum(sizes)

    probs = np.full((config.NUM_CLASSES, config.NUM_CLASSES), config.EDGE_PROB_INTER)
    np.fill_diagonal(probs, config.EDGE_PROB_INTRA)

    graph = nx.stochastic_block_model(sizes, probs, seed=config.SEED)

    labels = []
    for class_id, size in enumerate(sizes):
        labels.extend([class_id] * size)
    labels = np.array(labels, dtype=np.int64)

    class_centers = np.random.randn(config.NUM_CLASSES, config.FEATURE_DIM) * 2.0
    features = class_centers[labels] + np.random.randn(config.NUM_NODES, config.FEATURE_DIM) * 0.8

    adjacency_np = nx.to_numpy_array(graph, nodelist=list(range(config.NUM_NODES)))
    adjacency = normalize_adjacency(adjacency_np)

    train_mask, val_mask, test_mask = build_masks(labels)

    return GraphDataset(
        graph=graph,
        features=torch.tensor(features, dtype=torch.float32),
        labels=torch.tensor(labels, dtype=torch.long),
        adjacency=adjacency,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
    )


def build_masks(labels: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create stratified train / validation / test masks."""
    rng = np.random.default_rng(config.SEED)
    train_mask = np.zeros(len(labels), dtype=bool)
    val_mask = np.zeros(len(labels), dtype=bool)
    test_mask = np.zeros(len(labels), dtype=bool)

    for class_id in np.unique(labels):
        indices = np.where(labels == class_id)[0]
        rng.shuffle(indices)

        n_train = int(len(indices) * config.TRAIN_RATIO)
        n_val = int(len(indices) * config.VAL_RATIO)

        train_idx = indices[:n_train]
        val_idx = indices[n_train:n_train + n_val]
        test_idx = indices[n_train + n_val:]

        train_mask[train_idx] = True
        val_mask[val_idx] = True
        test_mask[test_idx] = True

    return (
        torch.tensor(train_mask, dtype=torch.bool),
        torch.tensor(val_mask, dtype=torch.bool),
        torch.tensor(test_mask, dtype=torch.bool),
    )


def accuracy(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> float:
    """Compute classification accuracy on masked nodes."""
    if int(mask.sum()) == 0:
        return 0.0
    predictions = logits.argmax(dim=1)
    correct = (predictions[mask] == labels[mask]).float().mean()
    return float(correct.item())
