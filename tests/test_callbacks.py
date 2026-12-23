"""The Keras callbacks, against the references both backends are tested on.

The PyTorch side of the same contract is tests/test_callbacks_torch.py: the
cyclic schedule (both files assert against cyclic_lr_reference) and, since 0.4.3,
the early stopping rule dlomix restates for PyTorch (early_stopping_reference).
"""

import keras
import numpy as np
import pytest

from tests.cyclic_lr_reference import keras_cyclic_lr
from tests.early_stopping_reference import keras_early_stopping

pytestmark = pytest.mark.skipif(
    keras.backend.backend() != "tensorflow",
    reason="the Keras CyclicLR callback imports TensorFlow",
)

SETTINGS = {"base_lr": 0.001, "max_lr": 0.006, "step_size": 5, "gamma": 0.97}


@pytest.mark.parametrize("mode", ["triangular", "triangular2", "exp_range"])
def test_assigns_the_reference_schedule_batch_for_batch(mode):
    from dlomix.callbacks import CyclicLR

    settings = {**SETTINGS, "mode": mode}
    batches_per_epoch, epochs = 4, 9  # 36 batches: three cycles and a little
    model = keras.Sequential([keras.layers.Dense(1)])
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.123), loss="mse")
    callback = CyclicLR(**settings)

    model.fit(
        np.zeros((batches_per_epoch, 1), dtype="float32"),
        np.zeros((batches_per_epoch, 1), dtype="float32"),
        batch_size=1,
        epochs=epochs,
        verbose=0,
        callbacks=[callback],
    )

    # the callback records the rate it trained each batch with, the first included
    collected = callback.history["lr"]
    assert len(collected) == batches_per_epoch * epochs
    expected = [keras_cyclic_lr(batch, **settings) for batch in range(len(collected))]
    np.testing.assert_allclose(collected, expected, rtol=1e-6)
    assert collected[0] == pytest.approx(settings["base_lr"], rel=1e-6)


# -------------------------------------------- the Keras EarlyStopping rule
#
# dlomix.callbacks.EarlyStopping (PyTorch) restates this rule. Pinning the Keras
# class against the same restatement is what makes the two backends' early
# stopping one documented behaviour instead of two: if a future Keras version
# changes the rule, this test fails here rather than the backends drifting apart.


class _StubModel:
    """What EarlyStopping uses of a model: weights and the stop flag."""

    def __init__(self):
        self.stop_training = False
        self._weights = [np.zeros(1)]

    def get_weights(self):
        return [w.copy() for w in self._weights]

    def set_weights(self, weights):
        self._weights = [w.copy() for w in weights]


def _run_keras_early_stopping(values, **settings):
    stopping = keras.callbacks.EarlyStopping(monitor="val_loss", **settings)
    model = _StubModel()
    stopping.set_model(model)
    stopping.on_train_begin()
    for epoch, value in enumerate(values):
        stopping.on_epoch_end(epoch, {"val_loss": value})
        if model.stop_training:
            break
    stopping.on_train_end()
    # Keras initializes stopped_epoch to 0 and its rule never stops at epoch 0
    stopped = stopping.stopped_epoch or None
    return stopped, stopping.best, stopping.best_epoch


@pytest.mark.parametrize(
    "values",
    [
        [1.0, 0.9, 0.8, 0.7],
        [1.0, 1.1, 1.2, 1.3],
        [1.0, 0.9, 0.95, 0.94, 0.8, 0.81, 0.82],
        [1.0, 1.0, 1.0],
        [0.5, 0.49999, 0.4],
    ],
)
@pytest.mark.parametrize("patience", [0, 1, 2])
@pytest.mark.parametrize("min_delta", [0.0, 1e-3])
def test_keras_early_stopping_follows_the_restated_rule(values, patience, min_delta):
    result = _run_keras_early_stopping(values, patience=patience, min_delta=min_delta)

    assert result == keras_early_stopping(
        values, min_delta=min_delta, patience=patience
    )
