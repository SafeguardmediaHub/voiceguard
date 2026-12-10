"""Checkpoint loading with PyTorch's restricted unpickler."""

import numpy as np
import torch


def load_checkpoint(path, device="cpu"):
    # Historical AASIST/LCNN checkpoints contain NumPy float64 scalar metadata.
    # Only these exact types are allowlisted; general pickle loading is forbidden.
    allow = [np._core.multiarray.scalar, np.dtype, type(np.dtype("float64"))]
    with torch.serialization.safe_globals(allow):
        return torch.load(path, map_location=device, weights_only=True)
