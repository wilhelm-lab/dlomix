"""One restatement of the Keras ``EarlyStopping`` rule, for both backends' tests.

PyTorch has no early stopping of its own, so ``dlomix.callbacks.EarlyStopping``
restates ``keras.callbacks.EarlyStopping`` for the PyTorch fine-tuning loop. Both
are asserted against this function — the Keras callback in ``test_callbacks.py``
(the TensorFlow job) and the dlomix one in ``test_callbacks_torch.py`` (the PyTorch
job) — so neither is checked against the other's code, as with
``cyclic_lr_reference.py`` for the cyclic schedule.

It is ``keras.callbacks.EarlyStopping.on_epoch_end`` for ``mode="min"`` written
out: the wait grows every epoch and is reset by an improvement, an epoch improves
when it is more than ``min_delta`` below the best so far, and the first epoch never
stops training.

Note the sign: for a monitor it minimizes, Keras negates ``min_delta``
(``_set_monitor_op``) and then tests ``current - min_delta < best``, so the test
is ``current + min_delta < best`` — an epoch must beat the best *by* ``min_delta``,
not come within it. Written the other way round, ``min_delta`` would make early
stopping more patient instead of less.
"""


def keras_early_stopping(values, min_delta=0.0, patience=0):
    """``(stopped_epoch, best, best_epoch)`` for a run of monitored ``values``.

    ``stopped_epoch`` is None when the run was not stopped early.
    """
    best, best_epoch, wait = None, None, 0
    for epoch, current in enumerate(values):
        wait += 1
        if best is None or current + abs(min_delta) < best:
            best, best_epoch, wait = current, epoch, 0
            continue
        if wait >= patience and epoch > 0:
            return epoch, best, best_epoch
    return None, best, best_epoch
