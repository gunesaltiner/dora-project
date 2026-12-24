"""Small helpers: seeding, device selection, parameter counting.

(Timing and memory helpers will be added together with src/train.py.)
"""
import random

import numpy as np
import torch


def set_seed(seed):
    """Seed Python, NumPy and PyTorch (CPU, CUDA and MPS) random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA and MPS


def get_device():
    """cuda -> mps -> cpu (CLAUDE.md, Section 3). Never hard-code "cuda"."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_parameters(model):
    """Return (trainable, total) number of parameters.

    model.parameters() lists a shared (tied) tensor only once, so nothing is counted twice.
    """
    trainable = 0
    total = 0
    for p in model.parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
    return trainable, total
