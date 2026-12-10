"""Restricted checkpoint loading must reject executable pickle globals."""

import os
import pytest
import torch

from safe_model_load import load_checkpoint


def test_restricted_load_rejects_executable_pickle(tmp_path):
    marker = tmp_path / "executed"

    class Executable:
        def __reduce__(self):
            return (os.system, (f'echo unsafe > "{marker}"',))

    checkpoint = tmp_path / "untrusted.pt"
    torch.save({"model": Executable()}, checkpoint)
    with pytest.raises(Exception):
        load_checkpoint(checkpoint)
    assert not marker.exists()


def test_restricted_load_accepts_tensor_and_numpy_scalar(tmp_path):
    import numpy as np
    checkpoint = tmp_path / "approved.pt"
    torch.save({"model": {"weight": torch.ones(2)}, "metric": np.float64(0.2)}, checkpoint)
    loaded = load_checkpoint(checkpoint)
    assert torch.equal(loaded["model"]["weight"], torch.ones(2))
    assert float(loaded["metric"]) == pytest.approx(0.2)
