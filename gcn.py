"""A minimal GCN implementation without PyTorch Geometric."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

import config


class GCNLayer(nn.Module):
    """Basic GCN layer: A_norm X W."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)

    def forward(self, features: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        support = self.linear(features)
        return adjacency @ support


class SimpleGCN(nn.Module):
    """Two-layer GCN for node classification."""

    def __init__(
        self,
        input_dim: int = config.FEATURE_DIM,
        hidden_dim: int = config.HIDDEN_DIM,
        num_classes: int = config.NUM_CLASSES,
        dropout: float = config.DROPOUT,
    ):
        super().__init__()
        self.gcn1 = GCNLayer(input_dim, hidden_dim)
        self.gcn2 = GCNLayer(hidden_dim, num_classes)
        self.dropout = dropout

    def forward(self, features: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        x = self.gcn1(features, adjacency)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.gcn2(x, adjacency)
        return x
