"""The cyclic learning rate schedule of :mod:`dlomix.callbacks.cyclic_lr`, for PyTorch.

PyTorch implements this schedule itself, as ``torch.optim.lr_scheduler.CyclicLR``,
and its three modes compute the same learning rates as the Keras callback. This
class is therefore a thin wrapper and not a second implementation: it takes the
Keras callback's argument names and defaults, so that the same settings describe
the same schedule on both backends, and builds the PyTorch scheduler from them.

``tests/cyclic_lr_reference.py`` restates ``CyclicLR.clr()`` as a NumPy function;
both backends' tests assert against it, so the two are checked step by step
against the same numbers.
"""

from typing import Callable, Optional


class CyclicLR:
    """A cyclic learning rate policy (CLR), as https://arxiv.org/abs/1506.01186.

    The learning rate cycles between two bounds with a constant frequency. Unlike
    the Keras class of the same name, this is not a callback: PyTorch has no
    callbacks, so it builds a scheduler for a training loop of your own::

        schedule = CyclicLR(base_lr=1e-5, max_lr=1e-3, step_size=4 * steps_per_epoch)
        scheduler = schedule.scheduler(optimizer)
        for batch in loader:
            ...
            optimizer.step()
            scheduler.step()  # once per batch, as the Keras callback does

    Stepped once per batch, it produces exactly the learning rates the Keras
    callback assigns, batch for batch.

    Parameters
    ----------
    base_lr:
        The lower bound, and the learning rate of the first batch.
    max_lr:
        The upper bound, reached after ``step_size`` batches.
    step_size:
        Batches in a half cycle (the rise). Commonly 2 to 8 times the batches of
        an epoch.
    mode:
        ``"triangular"`` (constant bounds), ``"triangular2"`` (the amplitude
        halves each cycle) or ``"exp_range"`` (the amplitude is scaled by
        ``gamma ** batch``). Ignored when ``scale_fn`` is given, as in Keras.
    gamma:
        The base of the ``"exp_range"`` scaling.
    scale_fn:
        A custom scaling of the amplitude, taking the cycle or the batch (see
        ``scale_mode``) and returning a factor. It replaces ``mode``.
    scale_mode:
        Whether ``scale_fn`` is called with the cycle (``"cycle"``) or with the
        batch (``"iterations"``). Only used when ``scale_fn`` is given, as in
        Keras; each ``mode`` brings its own.
    """

    MODES = ("triangular", "triangular2", "exp_range")
    SCALE_MODES = ("cycle", "iterations")

    def __init__(
        self,
        base_lr: float = 0.001,
        max_lr: float = 0.006,
        step_size: float = 2000.0,
        mode: str = "triangular",
        gamma: float = 1.0,
        scale_fn: Optional[Callable[[float], float]] = None,
        scale_mode: str = "cycle",
    ) -> None:
        # the Keras class leaves an unknown mode without a scale_fn, which fails
        # at the first batch; fail here instead, before any training
        if scale_fn is None and mode not in self.MODES:
            raise ValueError(
                f"mode must be one of {self.MODES}, got {mode!r}. Pass scale_fn to "
                "scale the amplitude in another way."
            )
        if scale_mode not in self.SCALE_MODES:
            raise ValueError(
                f"scale_mode must be one of {self.SCALE_MODES}, got {scale_mode!r}."
            )

        self.base_lr = base_lr
        self.max_lr = max_lr
        self.step_size = step_size
        self.mode = mode
        self.gamma = gamma
        self.scale_fn = scale_fn
        self.scale_mode = scale_mode

    def scheduler(self, optimizer):
        """The PyTorch scheduler of this schedule, for ``optimizer``.

        Step it once per batch, after ``optimizer.step()``. The learning rate of
        the optimizer's parameter groups is overwritten from the first batch on.

        Parameters
        ----------
        optimizer:
            The ``torch.optim.Optimizer`` whose learning rate is cycled.

        Returns
        -------
        torch.optim.lr_scheduler.CyclicLR
        """
        from torch.optim.lr_scheduler import CyclicLR as TorchCyclicLR

        return TorchCyclicLR(
            optimizer,
            base_lr=self.base_lr,
            max_lr=self.max_lr,
            step_size_up=self.step_size,
            mode=self.mode,
            gamma=self.gamma,
            scale_fn=self.scale_fn,
            scale_mode=self.scale_mode,
            # the Keras callback sets the learning rate and nothing else; PyTorch
            # would otherwise also cycle the momentum of an optimizer that has one
            cycle_momentum=False,
        )

    def get_config(self) -> dict:
        """The constructor arguments, as the Keras class reports them."""
        return {
            "base_lr": self.base_lr,
            "max_lr": self.max_lr,
            "step_size": self.step_size,
            "mode": self.mode,
            "gamma": self.gamma,
            "scale_mode": self.scale_mode,
        }

    def __repr__(self) -> str:
        settings = ", ".join(f"{k}={v!r}" for k, v in self.get_config().items())
        return f"{type(self).__name__}({settings})"
