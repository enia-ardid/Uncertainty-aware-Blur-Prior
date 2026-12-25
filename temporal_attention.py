"""Lightweight temporal weighting modules for EEG signals.

These modules are stand-alone prototypes, not a verified integration with UBP.
Expected input: (batch, channels, time), e.g. (B, 17, 250).
"""

import torch
from torch import nn


def rescale_windows(x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Multiply each time window by its weight without changing EEG shape."""
    if x.ndim != 3:
        raise ValueError(f"Expected (B, C, T), received {tuple(x.shape)}")
    if weights.ndim != 2 or weights.shape[0] != x.shape[0]:
        raise ValueError("Weights must have shape (B, K)")
    k = weights.shape[1]
    if x.shape[-1] < k:
        raise ValueError("The signal must have at least K time points")
    windows = torch.tensor_split(x, k, dim=-1)
    return torch.cat(
        [window * weights[:, i].view(-1, 1, 1) for i, window in enumerate(windows)],
        dim=-1,
    )


class TemporalWindowAttention(nn.Module):
    """One shared MLP scores each window for each EEG sample."""

    def __init__(self, n_channels: int = 17, n_windows: int = 4, hidden_dim: int = 16):
        super().__init__()
        self.n_channels = n_channels
        self.n_windows = n_windows
        # Mean and standard deviation give a small per-channel window summary.
        self.score = nn.Sequential(
            nn.Linear(2 * n_channels, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        # Uniform scores -> softmax scores = 1/K -> weights = 1.
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, x: torch.Tensor, return_weights: bool = False):
        if x.ndim != 3 or x.shape[1] != self.n_channels:
            raise ValueError(f"Expected (B, {self.n_channels}, T)")
        if x.shape[-1] < self.n_windows:
            raise ValueError("Fewer time samples than windows")
        scores = []
        for window in torch.tensor_split(x, self.n_windows, dim=-1):
            mean = window.mean(dim=-1)
            std = window.std(dim=-1, unbiased=False)
            summary = torch.cat((mean, std), dim=1)
            scores.append(self.score(summary))
        scores = torch.cat(scores, dim=1)  # (B, K)
        weights = self.n_windows * torch.softmax(scores, dim=1)
        weighted_x = rescale_windows(x, weights)
        return (weighted_x, weights) if return_weights else weighted_x


class StaticTemporalWeights(nn.Module):
    """Four learnable time-window weights, shared by every EEG sample."""

    def __init__(self, n_windows: int = 4):
        super().__init__()
        self.n_windows = n_windows
        self.logits = nn.Parameter(torch.zeros(n_windows))

    def forward(self, x: torch.Tensor, return_weights: bool = False):
        if x.ndim != 3 or x.shape[-1] < self.n_windows:
            raise ValueError("Expected (B, C, T) with T >= n_windows")
        weights = self.n_windows * torch.softmax(self.logits, dim=0)
        weights = weights.unsqueeze(0).expand(x.shape[0], -1)
        weighted_x = rescale_windows(x, weights)
        return (weighted_x, weights) if return_weights else weighted_x
