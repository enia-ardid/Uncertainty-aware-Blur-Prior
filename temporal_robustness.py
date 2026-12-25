"""Simple perturbations for controlled EEG robustness experiments."""

import torch
from temporal_attention import rescale_windows


def channel_std_from_train(train_x: torch.Tensor) -> torch.Tensor:
    """Return train-only channel std, shape (1, C, 1).

    train_x should contain TRAIN samples only, with shape (N, C, T).
    """
    if train_x.ndim != 3:
        raise ValueError("Expected training EEG with shape (N, C, T)")
    return train_x.std(dim=(0, 2), unbiased=False).view(1, -1, 1).clamp_min(1e-8)


def add_window_noise(
    x: torch.Tensor,
    window_index: int,
    sigma_multiplier: float,
    train_channel_std: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Add Gaussian noise to one of four windows, leaving others untouched.

    Use identical generator seeds or precomputed perturbations for paired tests.
    For CUDA tensors, pass a generator created on the same device.
    """
    if x.ndim != 3 or not 0 <= window_index < 4:
        raise ValueError("Expected (B, C, T) and window index in {0, 1, 2, 3}")
    if sigma_multiplier < 0:
        raise ValueError("sigma_multiplier must be nonnegative")
    scales = train_channel_std.to(device=x.device, dtype=x.dtype)
    if scales.shape != (1, x.shape[1], 1):
        raise ValueError("Expected channel scales of shape (1, C, 1)")
    chunks = list(torch.tensor_split(x, 4, dim=-1))
    noise = torch.randn(
        chunks[window_index].shape,
        dtype=x.dtype, device=x.device, generator=generator,
    )
    chunks[window_index] = chunks[window_index] + sigma_multiplier * scales * noise
    return torch.cat(chunks, dim=-1)


def zero_window(x: torch.Tensor, window_index: int) -> torch.Tensor:
    if x.ndim != 3 or not 0 <= window_index < 4:
        raise ValueError("Expected (B, C, T) and window index in {0, 1, 2, 3}")
    chunks = list(torch.tensor_split(x, 4, dim=-1))
    chunks[window_index] = torch.zeros_like(chunks[window_index])
    return torch.cat(chunks, dim=-1)


def shuffle_attention_weights(x: torch.Tensor, weights: torch.Tensor, permutation: torch.Tensor):
    """Ablation: apply weights predicted for other samples to each input."""
    if permutation.shape != (x.shape[0],):
        raise ValueError("Permutation must have length B")
    return rescale_windows(x, weights[permutation])
