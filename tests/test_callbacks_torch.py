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
