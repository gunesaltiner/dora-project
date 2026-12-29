"""Small helpers: seeding, device selection, parameter counting, timing, memory, git commit."""
import random
import subprocess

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


def synchronize(device):
    """Wait until the GPU has finished all queued work (GPU calls are asynchronous).

    Without this, a timer would only measure how long it took to *queue* the work.
    """
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def reset_peak_memory(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()


def peak_memory_mb(device):
    """Peak GPU memory allocated by PyTorch tensors since the last reset, in MB.

    Only CUDA keeps a peak value; on MPS / CPU we return None (empty cell in the CSV).
    """
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 1024**2
    return None


def git_commit():
    """Short hash of the current git commit, with "-dirty" if the CODE (src/) has uncommitted changes.

    Only src/ is checked: results/*.csv are tracked too and change after every run,
    which must not mark the next runs as "dirty".
    """
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "src"],
                                capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"
    return commit + ("-dirty" if status else "")
