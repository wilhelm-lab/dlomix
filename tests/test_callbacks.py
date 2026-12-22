"""The Keras CyclicLR callback, against the reference both backends are tested on.

The PyTorch side of the same contract is tests/test_callbacks_torch.py.
"""

import keras
import numpy as np
import pytest

from tests.cyclic_lr_reference import keras_cyclic_lr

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
