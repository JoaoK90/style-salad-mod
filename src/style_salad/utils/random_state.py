"""Seeding and isolation of the random generators (Python, NumPy, Torch CPU and CUDA).

Validation, per-epoch evaluation and t-SNE run in the middle of training. They use
``isolated_rng`` so they are reproducible on their own and never shift the random
stream of the training run.
"""
import random
from contextlib import contextmanager

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextmanager
def isolated_rng(seed):
    """Seed every generator with ``seed`` inside the block; restore all previous states after."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(seed)
            np.random.seed(seed % (2**32))
            torch.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


@contextmanager
def evaluation_mode(model):
    """Eval mode inside the block.

    Every module's own training flag is restored afterwards, which keeps mixed modes such as
    the frozen teachers of the loss-conditional model.
    """
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        yield model
    finally:
        for module, mode in modes:
            module.training = mode
