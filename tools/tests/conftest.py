import pytest
import torch

from gigaam_tools.clips import synthetic_clips


@pytest.fixture(scope="session")
def calibration() -> list[torch.Tensor]:
    return [torch.from_numpy(samples) for samples in synthetic_clips().values()]
