"""Hardware-device selection."""

import torch


def resolve_device(requested_device: str | None = None) -> torch.device:
    """Resolve an explicit device or choose CUDA, MPS, then CPU."""

    if requested_device is not None:
        return torch.device(requested_device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
