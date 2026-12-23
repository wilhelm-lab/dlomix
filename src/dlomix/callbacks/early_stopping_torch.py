"""Keras' early stopping rule, for the PyTorch fine-tuning loop.

PyTorch has no early stopping of its own (``torch.optim`` and
``torch.optim.lr_scheduler`` have none; Lightning's belongs to its ``Trainer``,
which dlomix does not require), so this restates ``keras.callbacks.EarlyStopping``:
the same argument names and defaults, and the same rule, epoch for epoch, so that
the same settings stop the same run on both backends.
"""

import copy
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class EarlyStopping:
    """Stop fine-tuning once the monitored value has stopped improving.

    The callback of :meth:`~dlomix.pipelines.FineTunePipeline.finetune` on the
    PyTorch backend, with the rule of ``keras.callbacks.EarlyStopping``: an epoch
    improves when it beats the best so far by **more than** ``min_delta``; every
    epoch that does not increases the wait, and training stops once the wait
    reaches ``patience``. Like Keras, it never stops after the first epoch.

    A lower value is better, as for a loss: there is no ``mode`` argument, because
    the pipeline monitors ``"loss"`` or ``"val_loss"``.

    Parameters
    ----------
    monitor:
        The key of the epoch's logs to watch: ``"val_loss"`` (default), ``"loss"``,
        or the name of one of ``finetune``'s ``metrics``.
    min_delta:
        How much better an epoch must be to count as an improvement. Defaults to 0.
    patience:
        Epochs without an improvement before training stops. Defaults to 0.
    restore_best_weights:
        Put the weights of the best epoch back when training ends, whether it
        stopped early or ran out of epochs (as Keras does). Defaults to False,
        which leaves the weights of the last epoch.

    Attributes
    ----------
    best:
        The best monitored value seen.
    best_epoch:
        Its epoch, counted from 0.
    stopped_epoch:
        The epoch training stopped at, or None if it ran to the end.

    Examples
    --------
    >>> from dlomix.callbacks import EarlyStopping
    >>> stopping = EarlyStopping(patience=5, restore_best_weights=True)
    >>> history = pipeline.finetune(callbacks=[stopping])
    >>> stopping.best_epoch
    12
    """

    def __init__(
        self,
        monitor: str = "val_loss",
        min_delta: float = 0,
        patience: int = 0,
        restore_best_weights: bool = False,
    ) -> None:
        self.monitor = monitor
        self.min_delta = abs(min_delta)
        self.patience = patience
        self.restore_best_weights = restore_best_weights

        self.model = None
        self.best: Optional[float] = None
        self.best_epoch: Optional[int] = None
        self.stopped_epoch: Optional[int] = None
        self.stop_training = False
        self._best_state = None
        self._wait = 0

    def set_model(self, model) -> None:
        """The model whose weights are kept and restored. Called by the loop."""
        self.model = model

    def on_train_begin(self) -> None:
        self.best = None
        self.best_epoch = None
        self.stopped_epoch = None
        self.stop_training = False
        self._best_state = None
        self._wait = 0

    def on_epoch_end(self, epoch: int, logs: dict) -> None:
        """Judge the epoch and, when the patience is used up, ask the loop to stop."""
        current = logs.get(self.monitor)
        if current is None:
            logger.warning(
                "Early stopping monitors '%s', which this epoch's logs do not have "
                "(they have %s); the epoch is ignored.",
                self.monitor,
                sorted(logs),
            )
            return

        if self.restore_best_weights and self._best_state is None:
            # never set: the current weights are the best so far
            self._best_state = self._weights()
            self.best_epoch = epoch

        self._wait += 1
        if self._is_improvement(current):
            self.best = current
            self.best_epoch = epoch
            if self.restore_best_weights:
                self._best_state = self._weights()
            self._wait = 0
            return

        # as in Keras, the first epoch never stops training
        if self._wait >= self.patience and epoch > 0:
            self.stopped_epoch = epoch
            self.stop_training = True

    def on_train_end(self) -> None:
        """Restore the best epoch's weights, if that was asked for."""
        if self.stopped_epoch is not None:
            logger.info("Epoch %d: early stopping", self.stopped_epoch + 1)
        if self.restore_best_weights and self._best_state is not None:
            logger.info(
                "Restoring model weights from the end of the best epoch: %d.",
                (self.best_epoch or 0) + 1,
            )
            self.model.load_state_dict(self._best_state)

    def _is_improvement(self, current: float) -> bool:
        """Whether ``current`` beats the best so far by more than ``min_delta``.

        The sign is Keras': for a monitor it minimizes, Keras negates ``min_delta``
        and then tests ``current - min_delta < best``, which is this test. Written
        the other way round, ``min_delta`` would make early stopping *more*
        patient, accepting an epoch that comes within ``min_delta`` of the best.

        Asked as "is it better", never negated: a NaN compares False against
        everything, so a diverged epoch must fail this test (as in the kept-model
        rule of FineTunePipeline.finetune).
        """
        return self.best is None or current + self.min_delta < self.best

    def _weights(self) -> dict:
        if self.model is None:
            raise RuntimeError(
                "EarlyStopping(restore_best_weights=True) has no model to take the "
                "weights from. It is set by FineTunePipeline.finetune(); in a loop of "
                "your own, call set_model(model) first."
            )
        return copy.deepcopy(self.model.state_dict())

    def get_config(self) -> dict:
        """The constructor arguments, as the Keras class reports them."""
        return {
            "monitor": self.monitor,
            "min_delta": self.min_delta,
            "patience": self.patience,
            "restore_best_weights": self.restore_best_weights,
        }

    def __repr__(self) -> str:
        settings = ", ".join(f"{k}={v!r}" for k, v in self.get_config().items())
        return f"{type(self).__name__}({settings})"
