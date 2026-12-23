"""The fine-tuning training loop for PyTorch, private to the pipeline.

What ``model.fit`` does on TensorFlow, in the few lines the experiment repository's
own PyTorch loop uses (``experiments/01_base_models_torch.py``, the loop and its
``mean_loss``): batches from the dataset's loaders, Adam with Keras' epsilon, the
spectrum-weighted mean loss per epoch, and the callbacks of ``dlomix.callbacks``.

It stays private: dlomix does not promise a PyTorch trainer in 0.4.3 (the public
PyTorch training story is still "write your own loop", or Lightning through
:class:`~dlomix.training.DlomixLightningModule`); this is the loop
:meth:`~dlomix.pipelines.FineTunePipeline.finetune` runs.
"""

import contextlib
import logging
from typing import Callable, Optional, Sequence

import torch

from ..callbacks import CyclicLR

logger = logging.getLogger(__name__)

#: Keras' default epsilon for Adam, so that a fine-tuning run starts from the same
#: optimizer settings on both backends (PyTorch's own default is 1e-8).
KERAS_ADAM_EPSILON = 1e-7


def train(
    model: torch.nn.Module,
    dataset,
    loss_fn: Callable,
    epochs: int,
    optimizer: Optional[torch.optim.Optimizer] = None,
    learning_rate: float = 1e-4,
    callbacks: Sequence = (),
    metrics: Sequence[Callable] = (),
    after_step: Optional[Callable[[], None]] = None,
) -> dict:
    """Train ``model`` on ``dataset`` and return the history.

    Parameters
    ----------
    model:
        The model to train, on the device it is to train on; it is not moved.
    dataset:
        A processed :class:`~dlomix.data.PeptideDataset` with a train and a val
        split, handing out PyTorch tensors (``dataset_type="pt"``).
    loss_fn:
        Called as ``loss_fn(labels, predictions)``, Keras' argument order, and
        reduced with ``mean()`` to be minimized. It may return one value per
        spectrum, one value for the whole batch (what a Keras ``Loss`` object
        gives) or one per ion: the epoch's reported loss is the mean over every
        axis weighted by the batch, as Keras reports it, either way.
    epochs:
        The most epochs to run; early stopping can end it sooner.
    optimizer:
        A ``torch.optim.Optimizer`` over the model's parameters. Defaults to
        ``Adam(trainable parameters, lr=learning_rate, eps=1e-7)``.
    learning_rate:
        The learning rate of that default optimizer.
    callbacks:
        Objects from :mod:`dlomix.callbacks`: a
        :class:`~dlomix.callbacks.CyclicLR`, whose schedule is bound to the
        optimizer and stepped once per batch, and anything with an
        ``on_epoch_end(epoch, logs)`` method, which is called with the epoch's
        ``{"loss", "val_loss", "learning_rate"}`` and its metrics. A callback may
        also define ``set_model``, ``on_train_begin``, ``on_train_end`` and a
        ``stop_training`` attribute, which ends training after that epoch.
    metrics:
        Callables scored on the validation data per epoch, as
        ``metric(labels, predictions)``, and stored in the history under their
        ``__name__``.
    after_step:
        Called after every optimizer step, inside ``no_grad``: how
        ``trainable="new_tokens"`` puts the rows of the known tokens back.

    Returns
    -------
    dict
        Lists of one value per epoch: ``loss``, ``val_loss``, ``learning_rate``
        and one per metric.

    Raises
    ------
    TypeError
        If a callback is neither a ``CyclicLR`` nor has ``on_epoch_end``.
    """
    input_columns = dataset._get_input_tensor_column_names()
    label_column = dataset.label_column[0]
    device = _model_device(model)

    if optimizer is None:
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(
            trainable, lr=learning_rate, eps=KERAS_ADAM_EPSILON
        )

    scheduler = None
    epoch_callbacks = []
    for callback in callbacks:
        if isinstance(callback, CyclicLR):
            # the pipeline owns the optimizer, so the schedule is bound here
            scheduler = callback.scheduler(optimizer)
        elif callable(getattr(callback, "on_epoch_end", None)):
            epoch_callbacks.append(callback)
        else:
            raise TypeError(
                f"{type(callback).__name__} is not a callback this loop can run. "
                "Pass a dlomix.callbacks object (CyclicLR, EarlyStopping) or an "
                "object with an on_epoch_end(epoch, logs) method."
            )

    for callback in epoch_callbacks:
        if callable(getattr(callback, "set_model", None)):
            callback.set_model(model)
        if callable(getattr(callback, "on_train_begin", None)):
            callback.on_train_begin()

    history = {"loss": [], "val_loss": [], "learning_rate": []}
    for metric in metrics:
        history[_metric_name(metric)] = []

    try:
        for epoch in range(epochs):
            model.train()
            total, count = 0.0, 0
            for batch in dataset.tensor_train_data:
                inputs, labels = _split_batch(
                    batch, input_columns, label_column, device
                )
                optimizer.zero_grad()
                losses = loss_fn(labels, model(inputs))
                losses.mean().backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()  # once per batch, as the Keras callback does
                if after_step is not None:
                    with torch.no_grad():
                        after_step()
                # the spectrum-weighted mean, as Keras reports the epoch's loss
                total += _sum_over_samples(losses.detach(), len(labels))
                count += len(labels)

            val_loss, val_metrics = _evaluate(
                model,
                dataset.tensor_val_data,
                loss_fn,
                metrics,
                input_columns,
                label_column,
                device,
            )
            logs = {
                "loss": total / count if count else float("nan"),
                "val_loss": val_loss,
                # an optimizer of one's own need not have a learning rate (a
                # schedule-free one does not); the history says so rather than
                # ending the run
                "learning_rate": float(
                    optimizer.param_groups[0].get("lr", float("nan"))
                ),
                **val_metrics,
            }
            for key, value in logs.items():
                history[key].append(value)
            logger.info(
                "epoch %d: loss %.6f val_loss %.6f",
                epoch + 1,
                logs["loss"],
                logs["val_loss"],
            )

            for callback in epoch_callbacks:
                callback.on_epoch_end(epoch, dict(logs))
            if any(getattr(c, "stop_training", False) for c in epoch_callbacks):
                break
    finally:
        for callback in epoch_callbacks:
            if callable(getattr(callback, "on_train_end", None)):
                callback.on_train_end()

    return history


class History:
    """What :meth:`~dlomix.pipelines.FineTunePipeline.finetune` returns on PyTorch.

    The attributes of the ``keras.callbacks.History`` the TensorFlow backend
    returns: ``history``, a dict of one list per epoch-wise value, and ``epoch``,
    the epoch numbers. With ``keep_starting_model`` the pipeline also sets
    ``starting_val_loss`` and ``kept_model``.
    """

    def __init__(self, history: dict):
        self.history = history
        self.epoch = list(range(len(next(iter(history.values()), []))))

    def __repr__(self) -> str:
        return f"History(epochs={len(self.epoch)}, values={sorted(self.history)})"


def validation_loss(model, dataset, loss_fn) -> float:
    """The spectrum-weighted mean loss of the validation split, in eval mode.

    What ``model.evaluate(dataset.tensor_val_data)`` reports on TensorFlow, so that
    the kept-model rule compares the same number on both backends.
    """
    return _evaluate(
        model,
        dataset.tensor_val_data,
        loss_fn,
        (),
        dataset._get_input_tensor_column_names(),
        dataset.label_column[0],
        _model_device(model),
    )[0]


def _evaluate(model, loader, loss_fn, metrics, input_columns, label_column, device):
    """The split's spectrum-weighted mean loss and metrics, in eval mode."""
    was_training = [(module, module.training) for module in model.modules()]
    model.eval()
    total, count = 0.0, 0
    metric_totals = {_metric_name(metric): 0.0 for metric in metrics}
    try:
        with torch.no_grad():
            for batch in loader:
                inputs, labels = _split_batch(
                    batch, input_columns, label_column, device
                )
                predictions = model(inputs)
                losses = loss_fn(labels, predictions)
                total += _sum_over_samples(losses, len(labels))
                count += len(labels)
                for metric in metrics:
                    values = metric(labels, predictions)
                    metric_totals[_metric_name(metric)] += float(
                        _sum_over_samples(values, len(labels))
                    )
    finally:
        # per module: model.train() would also switch on submodules kept in eval mode
        for module, training in was_training:
            module.training = training

    if not count:
        return float("nan"), {name: float("nan") for name in metric_totals}
    return total / count, {name: value / count for name, value in metric_totals.items()}


def _sum_over_samples(values, n_samples: int) -> float:
    """A batch's contribution to an epoch mean, whatever shape the callable returned.

    Keras' own rule, so that an epoch's ``loss`` means the same on both backends: a
    loss or metric is reduced to its mean over every axis, and that mean counts once
    per sample of the batch. One value per spectrum, one value for the whole batch
    (what a Keras ``Loss`` object's ``sum_over_batch_size`` reduction gives) and one
    value per ion all come out the same, and the caller divides by the sample count.
    For one value per spectrum this is ``sum()``, as the loop used to compute it.

    ``torch.as_tensor`` rather than NumPy: a metric written with ``keras.ops``
    returns its result on Keras' default device, which on a Mac is the GPU, and such
    a tensor cannot go to NumPy directly.
    """
    result = torch.as_tensor(values).detach()
    if result.numel() == 0:
        return 0.0
    return float(result.mean().cpu()) * n_samples


def _metric_name(metric) -> str:
    return getattr(metric, "__name__", type(metric).__name__)


def _split_batch(batch, input_columns, label_column, device):
    """``(inputs, labels)`` on ``device``, from the dataset's loader of dicts.

    The single-input case is that of
    :meth:`~dlomix.pipelines.InferencePipeline._predict_torch`: a model with one
    input column is called with the tensor, not with a dict of one.
    """
    inputs = {column: batch[column].to(device) for column in input_columns}
    if len(input_columns) == 1:
        inputs = inputs[input_columns[0]]
    return inputs, batch[label_column].to(device)


def _model_device(model: torch.nn.Module) -> torch.device:
    parameter = next(model.parameters(), None)
    return torch.device("cpu") if parameter is None else parameter.device


@contextlib.contextmanager
def embedding_only_training(
    model: torch.nn.Module,
    rows: Optional[Sequence[int]] = None,
    embedding_layer_name: str = "embedding",
):
    """Within this context, only the model's token embedding is trainable.

    The PyTorch :func:`~dlomix.models.model_utils.embedding_only_training`: every
    other parameter has ``requires_grad=False`` for the duration, and the flags are
    the same afterwards, also when the body raises. With ``rows``, only these rows
    of the embedding change: the context yields a callable that puts every other
    row back to its starting value, which the loop calls after each optimizer step
    (what the Keras constraint ``_KeepRows`` does). Doing it after the step, rather
    than masking the gradient, holds for any optimizer the caller passes, weight
    decay and momentum included.

    Yields
    ------
    callable or None
        The row restore, to be called after every optimizer step, or None when
        ``rows`` is None.
    """
    from ..models.model_utils_torch import _get_embedding_layer

    embedding = _get_embedding_layer(model, embedding_layer_name)
    if rows is not None and len(rows) == 0:
        raise ValueError("`rows` is empty: no embedding row would be trained.")

    flags = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
    try:
        for parameter in model.parameters():
            parameter.requires_grad_(parameter is embedding.weight)

        restore = None
        if rows is not None:
            start = embedding.weight.detach().clone()
            keep = torch.ones(start.shape[0], dtype=torch.bool, device=start.device)
            keep[torch.as_tensor(list(rows), device=start.device)] = False

            def restore():
                embedding.weight[keep] = start[keep]

        yield restore
    finally:
        for parameter, requires_grad in flags:
            parameter.requires_grad_(requires_grad)
