"""dlomix.callbacks.CyclicLR on PyTorch (the Keras callback: test_callbacks.py)."""

import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from dlomix.callbacks.cyclic_lr_torch import CyclicLR
from tests.cyclic_lr_reference import keras_cyclic_lr

# the oracle's settings (experiments/01_base_models_torch.py), with 2 batches an epoch
STEPS_PER_EPOCH = 2
ORACLE = {
    "base_lr": 1e-5,
    "max_lr": 1e-3,
    "step_size": 4 * STEPS_PER_EPOCH,
    "mode": "exp_range",
    "gamma": 0.95 ** (1 / (2 * 4 * STEPS_PER_EPOCH)),
}


def optimizer(**kwargs):
    return torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.123, **kwargs)


def rates(scheduler, optimizer, batches):
    """The learning rate of each batch, stepped once per batch as documented."""
    collected = []
    for _ in range(batches):
        collected.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    return np.array(collected)


def rates_of(batches, **settings):
    opt = optimizer()
    return rates(CyclicLR(**settings).scheduler(opt), opt, batches)


@pytest.mark.parametrize("mode", ["triangular", "triangular2", "exp_range"])
def test_equals_the_keras_schedule_batch_for_batch(mode):
    settings = {
        "base_lr": 0.001,
        "max_lr": 0.006,
        "step_size": 5,
        "mode": mode,
        "gamma": 0.97,
    }
    batches = 3 * 2 * settings["step_size"] + 2  # three cycles and a little

    collected = rates_of(batches, **settings)

    expected = [keras_cyclic_lr(batch, **settings) for batch in range(batches)]
    np.testing.assert_allclose(collected, expected, rtol=1e-12)

    # the schedule is a cycle and not, say, a constant or a one-way ramp: it starts
    # at base_lr, rises to the first peak in step_size batches and is back at base_lr
    # after another step_size. Only "triangular" peaks at max_lr; the other two scale
    # the amplitude down (by the cycle, by the batch), which the next asserts check.
    step_size = settings["step_size"]
    assert collected[0] == pytest.approx(settings["base_lr"])
    assert collected[2 * step_size] == pytest.approx(settings["base_lr"])
    peaks = [collected[step_size], collected[3 * step_size], collected[5 * step_size]]
    if mode == "triangular":
        assert peaks == pytest.approx([settings["max_lr"]] * 3)
    else:
        assert peaks[0] > peaks[1] > peaks[2] > settings["base_lr"]
    if mode == "triangular2":
        # the amplitude halves each cycle
        amplitudes = [peak - settings["base_lr"] for peak in peaks]
        assert amplitudes[1] == pytest.approx(amplitudes[0] / 2)
        assert amplitudes[2] == pytest.approx(amplitudes[0] / 4)


def test_equals_the_oracles_scheduler_with_the_oracles_settings():
    batches = 3 * 2 * ORACLE["step_size"]

    collected = rates_of(batches, **ORACLE)

    # the oracle builds the PyTorch scheduler itself, with these arguments
    opt = optimizer()
    expected = rates(
        torch.optim.lr_scheduler.CyclicLR(
            opt,
            base_lr=ORACLE["base_lr"],
            max_lr=ORACLE["max_lr"],
            step_size_up=4 * STEPS_PER_EPOCH,
            mode="exp_range",
            gamma=ORACLE["gamma"],
            cycle_momentum=False,
        ),
        opt,
        batches,
    )
    np.testing.assert_array_equal(collected, expected)
    # exp_range decays: the second cycle's peak is below the first one's
    assert collected[3 * ORACLE["step_size"]] < collected[ORACLE["step_size"]]


def test_cycles_the_learning_rate_and_not_the_momentum():
    # PyTorch cycles the momentum of an optimizer that has one unless it is told not
    # to; the Keras callback sets the learning rate and nothing else. Checked for
    # every batch: at the start of a cycle the cycled momentum is back at its
    # maximum, so the value after whole cycles alone would not show the difference.
    opt = optimizer(momentum=0.9)
    scheduler = CyclicLR(**ORACLE).scheduler(opt)

    learning_rates, momenta = [], []
    for _ in range(4 * ORACLE["step_size"]):
        learning_rates.append(opt.param_groups[0]["lr"])
        momenta.append(opt.param_groups[0]["momentum"])
        opt.step()
        scheduler.step()

    assert len(set(learning_rates)) > 1
    assert set(momenta) == {0.9}


def test_scale_fn_replaces_the_mode():
    settings = {"base_lr": 0.0, "max_lr": 1.0, "step_size": 4}

    by_cycle = rates_of(16, scale_fn=lambda cycle: 1 / cycle, **settings)
    by_batch = rates_of(
        16, scale_fn=lambda batch: 0.5, scale_mode="iterations", **settings
    )

    # the peak of cycle n is scaled by 1/n, and a constant factor halves every peak
    np.testing.assert_allclose([by_cycle[4], by_cycle[12]], [1.0, 0.5], rtol=1e-12)
    np.testing.assert_allclose([by_batch[4], by_batch[12]], [0.5, 0.5], rtol=1e-12)


def test_rejects_an_unknown_mode_before_training():
    with pytest.raises(ValueError, match="mode must be one of"):
        CyclicLR(mode="triangular3")
    with pytest.raises(ValueError, match="scale_mode must be one of"):
        CyclicLR(scale_fn=lambda cycle: 1.0, scale_mode="epochs")


def test_the_public_name_is_the_same_line_on_the_torch_backend():
    # the backend is fixed at import time, so check it in a fresh interpreter
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "from dlomix.callbacks import CyclicLR\n"
            "from dlomix.callbacks.cyclic_lr_torch import CyclicLR as Torch\n"
            "assert CyclicLR is Torch, CyclicLR\n"
            "assert 'tensorflow' not in sys.modules, 'imported TensorFlow'\n"
            "CyclicLR(mode='exp_range')\n",
        ],
        env={**os.environ, "DLOMIX_BACKEND": "pytorch"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


# ---------------------------------------------------------------- EarlyStopping
#
# PyTorch has no early stopping of its own, so dlomix.callbacks.EarlyStopping
# restates keras.callbacks.EarlyStopping. These tests assert against
# tests/early_stopping_reference.py, and test_callbacks.py asserts the Keras class
# against the same function in the TensorFlow job, so neither is checked against
# the other's code.

from dlomix.callbacks.early_stopping_torch import EarlyStopping  # noqa: E402
from tests.early_stopping_reference import keras_early_stopping  # noqa: E402


def run_early_stopping(values, **settings):
    """Feed ``values`` to the callback as the loop does, one epoch at a time."""
    stopping = EarlyStopping(**settings)
    stopping.on_train_begin()
    for epoch, value in enumerate(values):
        stopping.on_epoch_end(epoch, {"val_loss": value, "loss": value})
        if stopping.stop_training:
            break
    return stopping


@pytest.mark.parametrize(
    "values",
    [
        [1.0, 0.9, 0.8, 0.7],  # improving throughout
        [1.0, 1.1, 1.2, 1.3],  # worse throughout
        [1.0, 0.9, 0.95, 0.94, 0.8, 0.81, 0.82],  # a plateau, then better
        [1.0, 1.0, 1.0],  # flat: no improvement by the rule
        [0.5, 0.49999, 0.4],  # an improvement smaller than a min_delta
    ],
)
@pytest.mark.parametrize("patience", [0, 1, 2])
@pytest.mark.parametrize("min_delta", [0.0, 1e-3])
def test_stops_where_the_keras_rule_stops(values, patience, min_delta):
    stopping = run_early_stopping(
        values, patience=patience, min_delta=min_delta, monitor="val_loss"
    )

    expected = keras_early_stopping(values, min_delta=min_delta, patience=patience)
    assert (stopping.stopped_epoch, stopping.best, stopping.best_epoch) == expected


def test_the_first_epoch_never_stops_training():
    # patience 0 and an epoch that does not improve on itself: Keras' epoch > 0
    stopping = run_early_stopping([1.0], patience=0)

    assert stopping.stopped_epoch is None
    assert (stopping.best, stopping.best_epoch) == (1.0, 0)


def test_a_nan_epoch_is_not_an_improvement():
    # NaN compares False against everything: a diverged epoch must not become best
    stopping = run_early_stopping([1.0, float("nan"), float("nan")], patience=1)

    assert (stopping.best, stopping.best_epoch) == (1.0, 0)
    # patience 1: the first NaN epoch uses it up
    assert stopping.stopped_epoch == 1


def test_restores_the_best_epochs_weights_at_the_end():
    model = torch.nn.Linear(2, 2)
    chosen = {}

    stopping = EarlyStopping(patience=10, restore_best_weights=True)
    stopping.set_model(model)
    stopping.on_train_begin()
    for epoch, value in enumerate([1.0, 0.5, 2.0]):
        with torch.no_grad():  # the epoch's weights, by the epoch
            model.weight.fill_(float(epoch))
        stopping.on_epoch_end(epoch, {"val_loss": value})
        chosen[epoch] = model.weight.detach().clone()
    stopping.on_train_end()

    assert stopping.best_epoch == 1
    assert torch.equal(model.weight, chosen[1])


def test_restores_even_when_training_was_not_stopped_early():
    """Keras' restore_best_weights restores whether training stopped early or ran
    out of epochs; dlomix pins that for both backends (verified for Keras 3.0.0
    and 3.12)."""
    model = torch.nn.Linear(2, 2)
    stopping = EarlyStopping(patience=100, restore_best_weights=True)
    stopping.set_model(model)
    stopping.on_train_begin()

    for epoch, value in enumerate([1.0, 0.5, 0.6]):
        with torch.no_grad():
            model.weight.fill_(float(epoch))
        stopping.on_epoch_end(epoch, {"val_loss": value})
    stopping.on_train_end()

    assert stopping.stopped_epoch is None  # it ran to the end
    assert stopping.best_epoch == 1
    assert torch.all(model.weight == 1.0)


def test_without_restore_best_weights_the_last_epochs_weights_stay():
    model = torch.nn.Linear(2, 2)
    stopping = EarlyStopping(patience=100)
    stopping.set_model(model)
    stopping.on_train_begin()

    for epoch, value in enumerate([1.0, 0.5, 0.6]):
        with torch.no_grad():
            model.weight.fill_(float(epoch))
        stopping.on_epoch_end(epoch, {"val_loss": value})
    stopping.on_train_end()

    assert torch.all(model.weight == 2.0)


def test_a_missing_monitor_is_warned_about_and_ignored(caplog):
    import logging

    stopping = EarlyStopping(monitor="val_spectral_angle", patience=0)
    stopping.on_train_begin()
    with caplog.at_level(logging.WARNING, logger="dlomix.callbacks"):
        stopping.on_epoch_end(0, {"val_loss": 1.0})
        stopping.on_epoch_end(1, {"val_loss": 2.0})

    assert stopping.stopped_epoch is None
    assert stopping.best is None
    assert any("val_spectral_angle" in r.getMessage() for r in caplog.records)


def test_restore_best_weights_without_a_model_says_so():
    stopping = EarlyStopping(restore_best_weights=True)
    stopping.on_train_begin()

    with pytest.raises(RuntimeError, match="set_model"):
        stopping.on_epoch_end(0, {"val_loss": 1.0})


def test_the_public_name_is_on_the_torch_backend():
    result = subprocess.run(
        [sys.executable, "-c", "from dlomix.callbacks import EarlyStopping"],
        env={**os.environ, "DLOMIX_BACKEND": "pytorch"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
