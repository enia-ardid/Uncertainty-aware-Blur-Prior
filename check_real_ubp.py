r"""Check real UBP encoder integration without training on THINGS-EEG.

Run from the root of the UBP repository:
    .\.venv\Scripts\python.exe check_real_ubp.py
"""

import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

from temporal_ubp import TemporalUBPBrain


def main():
    torch.manual_seed(7)

    model = TemporalUBPBrain(
        c_num=17,
        z_dim=1024,
        timesteps=[0, 250],
        mode="adaptive",
    )
    eeg = torch.randn(4, 17, 250)

    # 1. At initialization, all temporal weights equal 1.
    # Compare against the SAME underlying encoder to avoid random-init differences.
    model.eval()
    with torch.no_grad():
        original_output = model.encoder(eeg)
        temporal_output = model(eeg)
    torch.testing.assert_close(temporal_output, original_output, atol=1e-6, rtol=1e-5)
    print("1. Initial identity: OK")

    # 2. Check that the task loss can reach the temporal MLP and EEG encoder.
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    optimizer.zero_grad()

    output = model(eeg)
    target = torch.randn_like(output)  # Synthetic target; not the UBP loss.
    loss = F.mse_loss(output, target)
    loss.backward()

    mlp_grad = model.temporal.score[-1].weight.grad
    encoder_grads = [
        p.grad for p in model.encoder.parameters()
        if p.requires_grad and p.grad is not None
    ]
    assert mlp_grad is not None and torch.isfinite(mlp_grad).all()
    assert mlp_grad.abs().sum().item() > 0, "No gradient reached the temporal scoring layer"
    assert encoder_grads and any(
        torch.isfinite(g).all() and g.abs().sum().item() > 0 for g in encoder_grads
    ), "No usable gradient reached the original encoder"
    print(f"2. Backpropagation: OK (temporal gradient sum = {mlp_grad.abs().sum().item():.6g})")

    # 3. Check that an optimizer step changes a parameter of the temporal MLP.
    previous_weights = model.temporal.score[-1].weight.detach().clone()
    optimizer.step()
    max_change = (
        model.temporal.score[-1].weight.detach() - previous_weights
    ).abs().max().item()
    assert max_change > 0, "The optimizer did not update the temporal scoring layer"
    print(f"3. Optimizer update: OK (maximum weight change = {max_change:.6g})")

    # 4. Check that the attention parameters and encoder survive a checkpoint round trip.
    with tempfile.TemporaryDirectory() as folder:
        checkpoint_path = Path(folder) / "test_state_dict.pt"
        torch.save(model.state_dict(), checkpoint_path)
        restored = TemporalUBPBrain(
            c_num=17, z_dim=1024, timesteps=[0, 250], mode="adaptive"
        )
        restored.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
        model.eval()
        restored.eval()
        with torch.no_grad():
            expected = model(eeg)
            actual = restored(eeg)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    print("4. Checkpoint save/load: OK")
    print("All integration checks passed. This is not a real UBP training run.")


if __name__ == "__main__":
    main()
