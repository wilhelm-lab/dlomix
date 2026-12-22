"""One NumPy restatement of the Keras ``CyclicLR.clr()`` of ``dlomix.callbacks``.

Both backends' tests assert against this function, so the Keras callback
(``test_callbacks.py``, the TensorFlow job) and the PyTorch scheduler
(``test_callbacks_torch.py``, the PyTorch job) are checked against the same
numbers rather than against each other's code.

It is the formula of ``cyclic_lr.CyclicLR.clr()`` written out for a given batch,
with ``clr_iterations`` as the batch index: the batch's learning rate, counting
from 0 for the first batch of training.
"""

import numpy as np


def keras_cyclic_lr(
    batch,
    base_lr=0.001,
    max_lr=0.006,
    step_size=2000.0,
    mode="triangular",
    gamma=1.0,
):
    """The learning rate the Keras ``CyclicLR`` assigns for ``batch``."""
    cycle = np.floor(1 + batch / (2 * step_size))
    x = np.abs(batch / step_size - 2 * cycle + 1)

    if mode == "triangular":
        scale = 1.0
    elif mode == "triangular2":
        scale = 1 / (2.0 ** (cycle - 1))
    elif mode == "exp_range":
        scale = gamma**batch
    else:
        raise ValueError(f"unknown mode {mode!r}")

    return base_lr + (max_lr - base_lr) * np.maximum(0, 1 - x) * scale
