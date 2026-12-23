"""FineTunePipeline on PyTorch (the Keras path: test_finetune_pipeline.py).

New in 0.4.3 and experimental. What is checked here: what each ``trainable`` mode
trains, the kept-starting-model rule, early stopping and the cyclic schedule inside
``finetune``, the loop against the experiment repository's own PyTorch loop, and
``from_pretrained`` against the public steps done by hand.
"""

import copy
import math

import keras
import numpy as np
import pytest
import torch
from datasets import Dataset

# the backend-specific modules, not the dlomix.callbacks / dlomix.models packages:
# those branch on the backend, and the TensorFlow job collects this file too (it
# runs all of tests/), where the import would fail before pytestmark can skip it
from dlomix.callbacks.cyclic_lr_torch import CyclicLR
from dlomix.callbacks.early_stopping_torch import EarlyStopping
from dlomix.data import (
    FragmentIonIntensityDataset,
    PeptidePreprocessor,
    extend_alphabet,
    find_new_tokens,
)
from dlomix.losses import masked_spectral_distance
from dlomix.models.model_utils_torch import adapt_pretrained_model
from dlomix.models.prosit_torch import PrositIntensityPredictor
from dlomix.pipelines import InferencePipeline
from dlomix.pipelines.finetune import FineTunePipeline
from tests.cyclic_lr_reference import keras_cyclic_lr

# finetune() trains with dlomix.losses, which is keras.ops code and follows the
# process-wide KERAS_BACKEND (CLAUDE.md), so the whole module needs PyTorch.
pytestmark = pytest.mark.skipif(
    keras.backend.backend() != "torch",
    reason=f"needs the PyTorch Keras backend (currently '{keras.backend.backend()}')",
)

OLD_VOCAB = {"-": 0, "X": 1, "A": 2, "C": 3, "D": 4, "E": 5, "F": 6}
NEW_TOKEN = "C[UNIMOD:4]"
NEW_VOCAB = {**OLD_VOCAB, NEW_TOKEN: 7}
FEATURES = ["collision_energy", "precursor_charge"]
PREPROCESSOR_SETTINGS = {
    "sequence_column": "sequence",
    "max_seq_len": 10,
    "with_termini": False,
    "model_features": FEATURES,
}


def raw_data(sequences):
    rng = np.random.default_rng(0)
    return Dataset.from_dict(
        {
            "sequence": sequences,
            "collision_energy": [0.3] * len(sequences),
            "precursor_charge": [2.0] * len(sequences),
            "label": rng.random((len(sequences), 54)).tolist(),
        }
    )


def small_dataset(sequences, alphabet=None, **kwargs):
    return FragmentIonIntensityDataset(
        data_format="hf",
        data_source=raw_data(sequences),
        sequence_column="sequence",
        label_column="label",
        model_features=FEATURES,
        alphabet=alphabet or NEW_VOCAB,
        max_seq_len=10,
        with_termini=False,
        val_ratio=0.25,
        batch_size=4,
        num_proc=None,
        dataset_type="pt",
        **kwargs,
    )


def base_model(alphabet=OLD_VOCAB, seed=0):
    """A small Prosit intensity model with its lazy layers created."""
    torch.manual_seed(seed)
    model = PrositIntensityPredictor(
        embedding_output_dim=8,
        seq_length=10,
        alphabet=alphabet,
        with_termini=False,
        dropout_rate=0.0,
        recurrent_layers_sizes=(8, 16),
        regressor_layer_size=16,
        use_meta_data=True,
        meta_data_keys=FEATURES,
    )
    model(
        {
            "sequence": torch.zeros((2, 10), dtype=torch.long),
            "collision_energy": torch.ones((2, 1)),
            "precursor_charge": torch.ones((2, 1)),
        }
    )
    model.eval()
    return model


@pytest.fixture
def new_token_pipeline():
    """A model whose vocabulary gained NEW_TOKEN, and data to fine-tune it on."""
    model = adapt_pretrained_model(
        base_model(), NEW_VOCAB, old_alphabet=OLD_VOCAB, initialization_strategy="mean"
    )
    dataset = small_dataset([f"A{NEW_TOKEN}{rest}" for rest in "ACDEF"] * 4)
    return FineTunePipeline.from_dataset_and_model(
        dataset, model, epochs=2, learning_rate=1e-2, new_tokens=[NEW_TOKEN]
    )


def weights(model):
    """(embedding rows of the known tokens, row of the new token, all other tensors)"""
    state = copy.deepcopy(model.state_dict())
    embedding = state.pop("embedding.weight")
    return embedding[:7], embedding[7], list(state.values())


def changed(before, after):
    if isinstance(before, torch.Tensor):
        return not torch.equal(before, after)
    return not all(torch.equal(b, a) for b, a in zip(before, after, strict=True))


# ------------------------------------------------------- what finetune() trains


class TestTrainable:
    @pytest.mark.parametrize(
        "trainable, changes",  # known tokens' rows, new token's row, other tensors
        [
            ("all", (True, True, True)),
            ("embedding", (True, True, False)),
            ("new_tokens", (False, True, False)),
        ],
    )
    def test_only_the_weights_of_the_mode_change(
        self, new_token_pipeline, trainable, changes
    ):
        model = new_token_pipeline.model
        before = weights(model)
        requires_grad = [p.requires_grad for p in model.parameters()]

        new_token_pipeline.finetune(trainable=trainable, keep_starting_model=False)

        after = weights(model)
        assert tuple(changed(b, a) for b, a in zip(before, after)) == changes
        # the model is not left frozen
        assert [p.requires_grad for p in model.parameters()] == requires_grad

    @pytest.mark.parametrize(
        "optimizer_class, options",
        [
            (torch.optim.AdamW, {"weight_decay": 0.1}),  # decays every weight it sees
            (torch.optim.SGD, {"momentum": 0.9}),
        ],
    )
    def test_new_tokens_holds_for_any_optimizer(
        self, new_token_pipeline, optimizer_class, options
    ):
        """The rows are put back after every step, so no optimizer can move them —
        a gradient mask would not stop weight decay or momentum."""
        model = new_token_pipeline.model
        known_before, new_before, body_before = weights(model)

        new_token_pipeline.finetune(
            trainable="new_tokens",
            optimizer=optimizer_class(model.parameters(), lr=1e-2, **options),
            keep_starting_model=False,
        )

        known_after, new_after, body_after = weights(model)
        assert torch.equal(known_after, known_before)
        assert not changed(body_before, body_after)
        assert not torch.equal(new_after, new_before)

    def test_new_tokens_keeps_predictions_for_known_peptides_after_save_and_load(
        self, new_token_pipeline, tmp_path
    ):
        known_peptides = small_dataset(["ACDEF", "FEDCA", "AACCD", "DDEEF"])
        model = new_token_pipeline.model
        before = predictions(model, known_peptides)

        new_token_pipeline.finetune(trainable="new_tokens", keep_starting_model=False)

        bundle = str(tmp_path / "bundle")
        new_token_pipeline.to_inference_pipeline().save(bundle)
        reloaded = InferencePipeline.load(bundle).model
        for finetuned in (model, reloaded):
            np.testing.assert_allclose(
                predictions(finetuned, known_peptides), before, atol=1e-6
            )
        np.testing.assert_array_equal(
            reloaded.embedding.weight.detach().numpy(),
            model.embedding.weight.detach().cpu().numpy(),
        )

    def test_the_flags_are_restored_when_training_raises(self, new_token_pipeline):
        model = new_token_pipeline.model
        requires_grad = [p.requires_grad for p in model.parameters()]

        def explode(labels, predictions):
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            new_token_pipeline.finetune(loss_fn=explode, trainable="new_tokens")

        assert [p.requires_grad for p in model.parameters()] == requires_grad

    def test_unknown_mode_raises(self, new_token_pipeline):
        with pytest.raises(ValueError, match="trainable"):
            new_token_pipeline.finetune(trainable="body")

    def test_new_tokens_without_new_tokens_raises(self):
        pipeline = FineTunePipeline.from_dataset_and_model(
            small_dataset(["ACDEF"] * 8), base_model(NEW_VOCAB), trainable="new_tokens"
        )
        with pytest.raises(ValueError, match="new_tokens=\\[...\\]"):
            pipeline.finetune()


def predictions(model, dataset):
    """The model's raw predictions for the training split, in its order."""
    model.eval()
    outputs = []
    with torch.no_grad():
        for batch in dataset.tensor_train_data:
            inputs = {column: batch[column] for column in ("sequence", *FEATURES)}
            outputs.append(model(inputs).cpu().numpy())
    return np.concatenate(outputs, axis=0)


# -------------------------------------------------- the kept starting model (C2)


# The rule of keep_starting_model compares the starting model with the model
# training returns, which with EarlyStopping(min_delta > 0) or without
# restore_best_weights need not be the epoch with the lowest validation loss. To
# choose each epoch's weights, the optimizer below does not descend: its step puts
# a chosen set of weights in place, which is what the Keras test's callback does
# after every batch.


def val_loss(pipeline):
    from dlomix.pipelines._torch_training import validation_loss

    return validation_loss(pipeline.model, pipeline.dataset, masked_spectral_distance)


@pytest.fixture
def chosen_weights(new_token_pipeline):
    """Starting weights and three others, by validation loss:
    better < good < start < bad."""
    model = new_token_pipeline.model
    start = copy.deepcopy(model.state_dict())

    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    epochs = new_token_pipeline.epochs
    new_token_pipeline.epochs = 1
    new_token_pipeline.finetune(optimizer=optimizer, keep_starting_model=False)
    good = copy.deepcopy(model.state_dict())
    new_token_pipeline.epochs = 4
    new_token_pipeline.finetune(optimizer=optimizer, keep_starting_model=False)
    better = copy.deepcopy(model.state_dict())
    new_token_pipeline.epochs = epochs

    rng = np.random.default_rng(0)
    bad = {
        key: value
        + torch.as_tensor(rng.normal(0.0, 1.0, tuple(value.shape)), dtype=value.dtype)
        for key, value in start.items()
    }

    sets = {"start": start, "good": good, "better": better, "bad": bad}
    losses = {}
    for name, state in sets.items():
        model.load_state_dict(state)
        losses[name] = val_loss(new_token_pipeline)
    model.load_state_dict(start)
    assert losses["better"] < losses["good"] < losses["start"] < losses["bad"]
    return sets


def finetune_with_epoch_weights(pipeline, per_epoch, early_stopping=None):
    """Run ``finetune`` so that each epoch ends with the chosen weights."""

    class EndEpochWith(torch.optim.Optimizer):
        """Not a descent: its step puts the epoch's chosen weights in place, as the
        Keras test's on_train_batch_end callback does. It is passed as the
        optimizer and as a callback, which is how it learns the epoch."""

        def __init__(self, model, per_epoch):
            super().__init__(model.parameters(), {"lr": 0.0})
            self.model, self.per_epoch, self.index = model, per_epoch, 0

        def step(self, closure=None):
            self.model.load_state_dict(self.per_epoch[self.index])

        def on_epoch_end(self, epoch, logs):
            self.index = min(epoch + 1, len(self.per_epoch) - 1)

    pipeline.epochs = len(per_epoch)
    optimizer = EndEpochWith(pipeline.model, per_epoch)
    callbacks = [optimizer] + ([early_stopping] if early_stopping else [])
    return pipeline.finetune(optimizer=optimizer, callbacks=callbacks)


def restoring_the_first_epoch():
    # no later epoch beats the first by min_delta: the first is restored
    return EarlyStopping(
        monitor="val_loss", min_delta=1e9, patience=10, restore_best_weights=True
    )


class TestKeepStartingModel:
    def test_the_starting_weights_return_when_no_epoch_beats_them(
        self, new_token_pipeline
    ):
        model = new_token_pipeline.model
        before = copy.deepcopy(model.state_dict())

        # maximize=True is gradient ascent: every epoch is worse than the last.
        # (PyTorch refuses a negative learning rate, which is how the Keras test
        # makes the same run.)
        history = new_token_pipeline.finetune(
            optimizer=torch.optim.SGD(model.parameters(), lr=1e-2, maximize=True)
        )

        assert history.kept_model == "starting"
        assert min(history.history["val_loss"]) > history.starting_val_loss
        assert not changed(list(before.values()), list(model.state_dict().values()))

    def test_the_trained_weights_stay_when_an_epoch_beats_them(
        self, new_token_pipeline
    ):
        model = new_token_pipeline.model
        before = copy.deepcopy(model.state_dict())

        history = new_token_pipeline.finetune(
            optimizer=torch.optim.SGD(model.parameters(), lr=1e-2)
        )

        assert history.history["val_loss"][-1] < history.starting_val_loss
        assert history.kept_model == "trained"
        assert changed(list(before.values()), list(model.state_dict().values()))

    def test_can_be_turned_off(self, new_token_pipeline):
        model = new_token_pipeline.model
        before = copy.deepcopy(model.state_dict())

        history = new_token_pipeline.finetune(
            optimizer=torch.optim.SGD(model.parameters(), lr=1e-2, maximize=True),
            keep_starting_model=False,
        )

        assert not hasattr(history, "kept_model")
        assert changed(list(before.values()), list(model.state_dict().values()))

    def test_restored_epoch_worse_than_the_start(
        self, new_token_pipeline, chosen_weights
    ):
        """Early stopping restores an epoch worse than the start although a later
        epoch was better: the starting model is kept."""
        model = new_token_pipeline.model
        stopping = restoring_the_first_epoch()

        history = finetune_with_epoch_weights(
            new_token_pipeline,
            [chosen_weights["bad"], chosen_weights["better"], chosen_weights["better"]],
            stopping,
        )

        assert stopping.best_epoch == 0
        assert min(history.history["val_loss"]) < history.starting_val_loss
        assert history.kept_model == "starting"
        assert not changed(
            list(chosen_weights["start"].values()),
            list(model.state_dict().values()),
        )

    def test_restored_epoch_better_than_the_start(
        self, new_token_pipeline, chosen_weights
    ):
        """Early stopping restores an epoch better than the start, though not the
        lowest: the restored epoch is kept."""
        model = new_token_pipeline.model
        stopping = restoring_the_first_epoch()

        history = finetune_with_epoch_weights(
            new_token_pipeline,
            [chosen_weights["good"], chosen_weights["better"], chosen_weights["bad"]],
            stopping,
        )

        val_loss = history.history["val_loss"]
        assert stopping.best_epoch == 0 != int(np.argmin(val_loss))
        assert history.kept_model == "trained"
        assert not changed(
            list(chosen_weights["good"].values()), list(model.state_dict().values())
        )

    def test_last_epoch_worse_than_the_start(self, new_token_pipeline, chosen_weights):
        """Without early stopping training returns the last epoch: when it is worse
        than the start, the starting model is kept, although an earlier epoch was
        better."""
        model = new_token_pipeline.model

        history = finetune_with_epoch_weights(
            new_token_pipeline, [chosen_weights["better"], chosen_weights["bad"]]
        )

        assert min(history.history["val_loss"]) < history.starting_val_loss
        assert history.kept_model == "starting"
        assert not changed(
            list(chosen_weights["start"].values()), list(model.state_dict().values())
        )

    def test_nan_loss_keeps_the_start(self, new_token_pipeline, chosen_weights):
        model = new_token_pipeline.model
        nan = {
            key: torch.full_like(value, float("nan"))
            for key, value in chosen_weights["start"].items()
        }

        history = finetune_with_epoch_weights(new_token_pipeline, [nan])

        assert math.isnan(history.history["val_loss"][-1])
        assert history.kept_model == "starting"
        assert not changed(
            list(chosen_weights["start"].values()), list(model.state_dict().values())
        )


# ------------------------------------------------------ callbacks in the loop


class TestCallbacksInFinetune:
    def test_early_stopping_stops_and_restores_the_best_epoch(
        self, new_token_pipeline, chosen_weights
    ):
        """Driven by chosen weights, as above: epoch 1 is the best, and once the
        patience is used up the run stops and epoch 1's weights come back."""
        model = new_token_pipeline.model
        stopping = EarlyStopping(patience=1, restore_best_weights=True)

        chosen = chosen_weights
        history = finetune_with_epoch_weights(
            new_token_pipeline,
            [chosen["start"], chosen["better"], chosen["bad"], chosen["bad"]],
            stopping,
        )

        assert stopping.best_epoch == 1
        assert stopping.stopped_epoch == 2  # patience 1: one worse epoch is allowed
        assert len(history.history["val_loss"]) == 3  # it did not run all four
        assert not changed(
            list(chosen["better"].values()), list(model.state_dict().values())
        )

    def test_the_cyclic_schedule_assigns_the_keras_rates(self, new_token_pipeline):
        """The learning rate per batch inside finetune() is phase 2's sequence."""
        settings = {
            "base_lr": 1e-4,
            "max_lr": 1e-2,
            "step_size": 3,
            "mode": "triangular2",
        }
        model = new_token_pipeline.model
        seen = []

        class RecordEachBatch(torch.optim.Adam):
            def step(self, closure=None):
                seen.append(self.param_groups[0]["lr"])
                super().step(closure)

        new_token_pipeline.epochs = 3
        history = new_token_pipeline.finetune(
            optimizer=RecordEachBatch(model.parameters(), lr=1.0),
            callbacks=[CyclicLR(**settings)],
            keep_starting_model=False,
        )

        expected = [keras_cyclic_lr(batch, **settings) for batch in range(len(seen))]
        np.testing.assert_allclose(seen, expected, rtol=1e-12)
        # and the history reports the rate after the last batch of each epoch
        batches_per_epoch = len(seen) // 3
        np.testing.assert_allclose(
            history.history["learning_rate"],
            [
                keras_cyclic_lr((epoch + 1) * batches_per_epoch, **settings)
                for epoch in range(3)
            ],
            rtol=1e-12,
        )

    def test_an_object_with_on_epoch_end_is_called_with_the_epochs_logs(
        self, new_token_pipeline
    ):
        seen = []

        class Logger:
            def on_epoch_end(self, epoch, logs):
                seen.append((epoch, dict(logs)))

        new_token_pipeline.finetune(callbacks=[Logger()], keep_starting_model=False)

        assert [epoch for epoch, _ in seen] == [0, 1]
        for _, logs in seen:
            assert set(logs) == {"loss", "val_loss", "learning_rate"}

    def test_metrics_are_scored_per_epoch(self, new_token_pipeline):
        def half_the_distance(labels, predictions):
            return masked_spectral_distance(labels, predictions) / 2

        history = new_token_pipeline.finetune(
            metrics=[half_the_distance], keep_starting_model=False
        )

        assert len(history.history["half_the_distance"]) == 2
        np.testing.assert_allclose(
            history.history["half_the_distance"],
            np.asarray(history.history["val_loss"]) / 2,
            rtol=1e-5,
        )

    def test_a_metric_that_returns_one_value_per_batch_is_weighted_by_it(
        self, new_token_pipeline
    ):
        """A metric need not return one value per spectrum: a single value is
        weighted by the batch, so both forms give the same epoch value."""

        def per_spectrum(labels, predictions):
            return masked_spectral_distance(labels, predictions)

        def per_batch(labels, predictions):
            return masked_spectral_distance(labels, predictions).mean()

        history = new_token_pipeline.finetune(
            metrics=[per_spectrum, per_batch], keep_starting_model=False
        )

        # the validation split is one batch here, so the two agree exactly
        np.testing.assert_allclose(
            history.history["per_batch"], history.history["per_spectrum"], rtol=1e-6
        )

    def test_an_unknown_callback_raises(self, new_token_pipeline):
        with pytest.raises(TypeError, match="on_epoch_end"):
            new_token_pipeline.finetune(callbacks=[object()])


# --------------------------------------------------------- what the loss may return


@pytest.mark.parametrize("split", ["loss", "val_loss"])
def test_a_batch_reduced_loss_reports_the_same_epoch_loss(split):
    """A loss need not return one value per spectrum.

    A Keras ``Loss`` object reduces with ``sum_over_batch_size`` and returns one
    value for the whole batch; ``finetune``'s own documentation invites one. Such a
    loss trains identically (the loop minimizes ``losses.mean()`` either way), so
    the epoch's reported loss must come out the same as the per-spectrum form's.
    Both splits here end in a short batch -- 15 training and 5 validation spectra
    in batches of 4 -- which is what a sum divided by the spectrum count gets wrong
    unevenly.
    """
    from dlomix.pipelines._torch_training import train

    # one dataset for both runs: a second one would split train/val differently
    dataset = small_dataset(
        [f"A{NEW_TOKEN}{rest}" for rest in "ACDEF"] * 4, shuffle=False
    )

    def per_spectrum(labels, predictions):
        return masked_spectral_distance(labels, predictions)

    def per_batch(labels, predictions):
        return masked_spectral_distance(labels, predictions).mean()

    histories = [
        train(
            base_model(NEW_VOCAB),  # the same seed, so the same starting weights
            dataset,
            loss_fn=loss_fn,
            epochs=2,
            learning_rate=1e-3,
        )
        for loss_fn in (per_spectrum, per_batch)
    ]

    assert len(histories[0][split]) == 2
    np.testing.assert_allclose(histories[1][split], histories[0][split], rtol=1e-6)


# ------------------------------------------------- the loop against the oracle


def test_the_loop_equals_the_experiments_own_loop():
    """The history of the private loop equals a restatement of the experiment
    repository's PyTorch loop (experiments/01_base_models_torch.py, the loop and
    its mean_loss, without W&B, SWA and --keras-adam)."""
    from dlomix.pipelines._torch_training import train

    dataset = small_dataset(
        [f"A{NEW_TOKEN}{rest}" for rest in "ACDEF"] * 4, shuffle=False
    )
    epochs, learning_rate = 3, 1e-3

    ours = train(
        base_model(NEW_VOCAB),
        dataset,
        loss_fn=masked_spectral_distance,
        epochs=epochs,
        learning_rate=learning_rate,
    )

    # --- the oracle's loop, restated -------------------------------------------
    model = base_model(NEW_VOCAB)  # same seed, so the same starting weights
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, eps=1e-7)

    def batches(loader):
        for batch in loader:
            inputs = {"sequence": batch["sequence"].to(torch.long)}
            inputs.update({f: batch[f].to(torch.float32) for f in FEATURES})
            yield inputs, batch["label"].to(torch.float32)

    def mean_loss(loader):
        model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for inputs, labels in batches(loader):
                losses = masked_spectral_distance(labels, model(inputs))
                total, count = total + float(losses.sum()), count + len(labels)
        return total / count

    theirs = {"loss": [], "val_loss": []}
    for _ in range(epochs):
        model.train()
        total, count = 0.0, 0
        for inputs, labels in batches(dataset.tensor_train_data):
            model.zero_grad()
            losses = masked_spectral_distance(labels, model(inputs))
            losses.mean().backward()
            optimizer.step()
            total, count = total + float(losses.detach().sum()), count + len(labels)
        theirs["loss"].append(total / count)
        theirs["val_loss"].append(mean_loss(dataset.tensor_val_data))
    # ---------------------------------------------------------------------------

    np.testing.assert_allclose(ours["loss"], theirs["loss"], rtol=1e-6)
    np.testing.assert_allclose(ours["val_loss"], theirs["val_loss"], rtol=1e-6)


# ----------------------------------------------------------- from_pretrained


class TestFromPretrained:
    """A pipeline from a pretrained PyTorch bundle and raw data, and the same by hand."""

    DATASET_KWARGS = {"val_ratio": 0.25, "num_proc": None}

    @pytest.fixture
    def base(self):
        preprocessor = PeptidePreprocessor(alphabet=OLD_VOCAB, **PREPROCESSOR_SETTINGS)
        return InferencePipeline(base_model(), preprocessor)

    @pytest.fixture
    def saved_base(self, base, tmp_path):
        base.save(str(tmp_path / "base"))
        return str(tmp_path / "base")

    @pytest.mark.parametrize("strategy", ["mean", "unmodified", "best-fit"])
    def test_equals_the_public_steps_done_by_hand(self, base, saved_base, strategy):
        data = raw_data([f"A{NEW_TOKEN}{rest}" for rest in "ACDEF"] * 4)

        pipeline = FineTunePipeline.from_pretrained(
            saved_base,
            data,
            label_column="label",
            initialization_strategy=strategy,
            trainable="new_tokens",
            seed=0,
            epochs=1,
            batch_size=4,
            dataset_kwargs=self.DATASET_KWARGS,
        )

        settings = base.preprocessor.dataset_settings
        alphabet = extend_alphabet(
            OLD_VOCAB, find_new_tokens(data["sequence"], OLD_VOCAB, with_termini=False)
        )
        by_hand = adapt_pretrained_model(
            InferencePipeline.load(saved_base).model,
            alphabet,
            initialization_strategy=strategy,
            random_seed=0,
            best_fit_kwargs={
                "new_hf_data": data,
                "sequence_column": "sequence",
                "label_column": "label",
                "dataset_kwargs": {
                    k: v for k, v in settings.items() if k != "sequence_column"
                },
            },
        )

        assert pipeline.new_tokens == [NEW_TOKEN]
        assert pipeline.dataset.extended_alphabet == alphabet == NEW_VOCAB
        ours, theirs = pipeline.model.state_dict(), by_hand.state_dict()
        assert ours.keys() == theirs.keys()
        for key in ours:
            np.testing.assert_allclose(
                ours[key].numpy(), theirs[key].numpy(), atol=1e-6, err_msg=key
            )
        if strategy == "best-fit":
            assert pipeline.best_fit_info[NEW_TOKEN]["old_token"] in OLD_VOCAB
        # the pretrained model is left as it was
        assert base.model.alphabet == OLD_VOCAB
        assert base.model.embedding.weight.shape[0] == len(OLD_VOCAB)

        # ready to train, and the new tokens are known without naming them
        known, new, body = weights(pipeline.model)
        pipeline.finetune(keep_starting_model=False)
        known_after, new_after, body_after = weights(pipeline.model)
        assert torch.equal(known_after, known)
        assert not changed(body, body_after)
        assert not torch.equal(new_after, new)

    def test_save_writes_a_bundle_that_loads_and_predicts(self, saved_base, tmp_path):
        data = raw_data([f"A{NEW_TOKEN}{rest}" for rest in "ACDEF"] * 4)
        pipeline = FineTunePipeline.from_pretrained(
            saved_base,
            data,
            label_column="label",
            epochs=1,
            batch_size=4,
            dataset_kwargs=self.DATASET_KWARGS,
        )
        pipeline.finetune(keep_starting_model=False)

        # save() writes the model as a directory, with no .keras suffix appended
        destination = pipeline.save(str(tmp_path / "finetuned"))
        assert destination == str(tmp_path / "finetuned")
        assert (tmp_path / "finetuned" / "model_config.json").exists()
        assert (tmp_path / "finetuned" / "model.safetensors").exists()
        with pytest.raises(FileExistsError):
            pipeline.save(str(tmp_path / "finetuned"))
        pipeline.save(str(tmp_path / "finetuned"), overwrite=True)

        from dlomix.models.serialization_torch import load_torch_model

        reloaded = load_torch_model(tmp_path / "finetuned")
        assert reloaded.alphabet == NEW_VOCAB

        # and the whole fine-tuned bundle loads in an InferencePipeline and predicts
        bundle = str(tmp_path / "bundle")
        pipeline.to_inference_pipeline().save(bundle)
        loaded = InferencePipeline.load(bundle)
        predicted = loaded.predict(
            {
                "sequence": [f"A{NEW_TOKEN}CDE"],
                "collision_energy": [0.3],
                "precursor_charge": [2.0],
            }
        )
        assert np.asarray(predicted).shape == (1, 54)

    def test_a_hub_repo_id_is_forwarded_with_the_subfolder(self, monkeypatch):
        calls = []

        class Downloaded(Exception):
            """Stops the pipeline at the download, which is what is tested."""

        def from_pretrained(repo_id, **kwargs):
            calls.append((repo_id, kwargs))
            raise Downloaded

        monkeypatch.setattr(InferencePipeline, "from_pretrained", from_pretrained)

        with pytest.raises(Downloaded):
            FineTunePipeline.from_pretrained(
                "user/study", raw_data(["ACD"]), revision="v1", subfolder="models/a"
            )

        assert calls == [("user/study", {"revision": "v1", "subfolder": "models/a"})]

    def test_subfolder_with_a_local_base_raises(self, base, saved_base):
        data = raw_data(["ACD"])

        for local in (base, saved_base):
            with pytest.raises(ValueError, match="folder itself"):
                FineTunePipeline.from_pretrained(local, data, subfolder="a")


# ---------------------------------------------------------------- the guards


class TestBackendGuards:
    def test_setup_still_raises_and_points_to_from_pretrained(self):
        pipeline = FineTunePipeline(
            finetune_dataset_path="data.parquet", base_model_name="my-org/model"
        )

        with pytest.raises(NotImplementedError, match="from_pretrained"):
            pipeline.setup()

    def test_the_tensorflow_only_helpers_are_not_exported(self):
        import dlomix.models as models

        assert not hasattr(models, "load_and_adapt_pretrained_model")
        assert not hasattr(models, "download_remote_model_weights")
        assert "adapt_pretrained_model" in models.__all__
