"""
Shared torch device detection helpers.
Keeps GPU/CPU selection consistent across API and worker processes.
"""
import torch


def has_cuda() -> bool:
    """Return True when CUDA is available to PyTorch."""
    return torch.cuda.is_available()


def get_torch_device() -> str:
    """Return torch execution device string for model loading/inference."""
    return "cuda" if has_cuda() else "cpu"
