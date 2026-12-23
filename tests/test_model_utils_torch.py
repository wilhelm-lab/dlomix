"""Vocabulary expansion for PyTorch models (the Keras path: test_model_utils.py).

The shared NumPy code is in ``dlomix.models._vocabulary`` and is checked against
the released TensorFlow rows in test_model_utils.py; what is checked here is the
PyTorch side: that the rebuilt model keeps every pretrained tensor, that the new
rows are the ones the shared code produces, and that the best-fit search runs the
PyTorch model correctly.
"""

import logging

import keras
import numpy as np
import pytest
import torch
from datasets import Dataset

from dlomix.data import FragmentIonIntensityDataset
from dlomix.data.processing.processors import unmodified_token
from dlomix.models._vocabulary import _create_expanded_embedding_weights
from dlomix.models.model_utils_torch import (
    adapt_pretrained_model,
    get_alphabet_from_model,
)
from dlomix.models.prosit_torch import PrositIntensityPredictor

# The best-fit search and anything else that scores with dlomix.losses runs on
# whichever backend Keras resolved at import time, so the whole module needs the
# PyTorch Keras backend (CLAUDE.md: one KERAS_BACKEND per process).
pytestmark = pytest.mark.skipif(
    keras.backend.backend() != "torch",
    reason=f"needs the PyTorch Keras backend (currently '{keras.backend.backend()}')",
)

OLD_VOCAB = {"-": 0, "X": 1, "A": 2, "C": 3, "D": 4, "E": 5, "F": 6}
NEW_TOKEN = "M[UNIMOD:1]"
NEW_VOCAB = {**OLD_VOCAB, NEW_TOKEN: 7}
FEATURES = ["collision_energy", "precursor_charge"]
DATASET_KWARGS = {
    "encoding_scheme": "naive-mods",
    "max_seq_len": 10,
    "with_termini": False,
    "num_proc": None,
    "model_features": FEATURES,
    "dataset_type": "pt",
}

# the three shapes a modification can take, as in test_model_utils.py
TERMINI_OLD_VOCAB = {**OLD_VOCAB, "M": 7, "[]-": 8, "-[]": 9}
TERMINI_NEW_TOKENS = ("M[UNIMOD:35]", "[UNIMOD:1]-", "-[UNIMOD:2]")
TERMINI_NEW_VOCAB = {
    **TERMINI_OLD_VOCAB,
    **{token: 10 + i for i, token in enumerate(TERMINI_NEW_TOKENS)},
}


def build_model(alphabet, seed=0, **kwargs):
    """A small Prosit intensity model with its lazy layers created."""
    torch.manual_seed(seed)
    model = PrositIntensityPredictor(
        embedding_output_dim=8,
        seq_length=10,
        alphabet=alphabet,
        # with_termini=False keeps the padded width at max_seq_len=10, the width
        # of the dummy batch and of the datasets below (DATASET_KWARGS)
        with_termini=False,
        dropout_rate=0.0,
        recurrent_layers_sizes=(8, 16),
        regressor_layer_size=16,
        use_meta_data=True,
        meta_data_keys=FEATURES,
        **kwargs,
    )
    model(dummy_input(len(alphabet)))
    model.eval()
    return model


def dummy_input(vocab_size, rows=2):
    return {
        "sequence": torch.zeros((rows, 10), dtype=torch.long),
        "collision_energy": torch.ones((rows, 1)),
        "precursor_charge": torch.ones((rows, 1)),
    }


def one_sequence(tokens, alphabet, length=10):
    """One batch holding a single sequence, padded with the alphabet's pad row."""
    row = [alphabet[token] for token in tokens]
    row += [alphabet["-"]] * (length - len(row))
    return {
        "sequence": torch.tensor([row], dtype=torch.long),
        "collision_energy": torch.ones((1, 1)),
        "precursor_charge": torch.ones((1, 1)),
    }


def embedding_rows(model):
    return model.embedding.weight.detach().cpu().numpy()


def raw_data(sequences, labels=None):
    rng = np.random.default_rng(0)
    return Dataset.from_dict(
        {
            "sequence": sequences,
            "collision_energy": [0.3] * len(sequences),
            "precursor_charge": [2.0] * len(sequences),
            "label": (
                rng.random((len(sequences), 54)).tolist()
                if labels is None
                else np.asarray(labels).tolist()
            ),
        }
    )


def expected_rows(model, strategy, old_alphabet, new_alphabet, random_seed=None):
    """The rows the shared NumPy code produces for this pretrained embedding."""
    return _create_expanded_embedding_weights(
        old_weights=embedding_rows(model),
        old_alphabet=old_alphabet,
        new_alphabet=new_alphabet,
        initialization_strategy=strategy,
        random_seed=random_seed,
        target_vocab_size=len(new_alphabet),
    )


# --------------------------------- expansion ----------------------------------


class TestExpansion:
    @pytest.mark.parametrize("strategy", ["random", "mean", "unmodified"])
    def test_new_rows_are_the_shared_codes_rows(self, strategy):
        model = build_model(OLD_VOCAB)
        before = embedding_rows(model).copy()

        adapted = adapt_pretrained_model(
            model,
            NEW_VOCAB,
            old_alphabet=OLD_VOCAB,
            initialization_strategy=strategy,
            random_seed=42,
        )

        np.testing.assert_array_equal(
            embedding_rows(adapted),
            expected_rows(model, strategy, OLD_VOCAB, NEW_VOCAB, random_seed=42),
        )
        # the pretrained model is untouched
        np.testing.assert_array_equal(embedding_rows(model), before)
        assert model.alphabet == OLD_VOCAB
        assert embedding_rows(model).shape[0] == len(OLD_VOCAB)

    def test_known_rows_and_every_other_tensor_are_the_pretrained_ones(self):
        model = build_model(OLD_VOCAB)

        adapted = adapt_pretrained_model(
            model, NEW_VOCAB, old_alphabet=OLD_VOCAB, initialization_strategy="mean"
        )

        old_state, new_state = model.state_dict(), adapted.state_dict()
        assert old_state.keys() == new_state.keys()
        for key, old_tensor in old_state.items():
            if key == "embedding.weight":
                continue
            assert torch.equal(old_tensor, new_state[key]), key
        for token, old_idx in OLD_VOCAB.items():
            assert torch.equal(
                new_state["embedding.weight"][NEW_VOCAB[token]],
                old_state["embedding.weight"][old_idx],
            ), token

    def test_the_adapted_model_is_in_eval_mode_and_predicts(self):
        model = build_model(OLD_VOCAB)
        model.train()

        adapted = adapt_pretrained_model(model, NEW_VOCAB, old_alphabet=OLD_VOCAB)

        assert not adapted.training
        assert adapted.alphabet == NEW_VOCAB
        with torch.no_grad():
            out = adapted(one_sequence(["A", NEW_TOKEN, "C"], NEW_VOCAB))
        assert out.shape == (1, 54)  # (10 - 1) positions x 2 ion types x 3 charges

    def test_alphabet_is_taken_from_the_model_when_not_given(self):
        model = build_model(OLD_VOCAB)

        adapted = adapt_pretrained_model(
            model, NEW_VOCAB, initialization_strategy="mean"
        )

        np.testing.assert_array_equal(
            embedding_rows(adapted),
            expected_rows(model, "mean", OLD_VOCAB, NEW_VOCAB),
        )

    def test_get_alphabet_from_model(self):
        assert get_alphabet_from_model(build_model(OLD_VOCAB)) == OLD_VOCAB
        assert get_alphabet_from_model(torch.nn.Linear(2, 2)) is None

    def test_a_model_that_has_not_run_a_batch_raises(self):
        torch.manual_seed(0)
        model = PrositIntensityPredictor(
            embedding_output_dim=8, seq_length=10, alphabet=OLD_VOCAB
        )

        with pytest.raises(ValueError, match="must have run a batch"):
            adapt_pretrained_model(model, NEW_VOCAB, old_alphabet=OLD_VOCAB)

    def test_unknown_initialization_strategy_raises(self):
        model = build_model(OLD_VOCAB)

        with pytest.raises(ValueError, match="Unknown initialization_strategy"):
            adapt_pretrained_model(
                model,
                NEW_VOCAB,
                old_alphabet=OLD_VOCAB,
                initialization_strategy="nearest",
            )

    def test_unknown_embedding_layer_name_raises(self):
        model = build_model(OLD_VOCAB)

        with pytest.raises(AttributeError, match="not found in model"):
            adapt_pretrained_model(
                model,
                NEW_VOCAB,
                old_alphabet=OLD_VOCAB,
                embedding_layer_name="embeddings",
            )


# -------------------------------- unmodified ----------------------------------


class TestUnmodifiedInitialization:
    """Phase 1's rows and prediction tests, on PyTorch."""

    def test_rows_equal_the_oracles_two_steps(self):
        model = build_model(TERMINI_OLD_VOCAB)

        adapted = adapt_pretrained_model(
            model,
            TERMINI_NEW_VOCAB,
            old_alphabet=TERMINI_OLD_VOCAB,
            initialization_strategy="unmodified",
        )

        with_mean = adapt_pretrained_model(
            model,
            TERMINI_NEW_VOCAB,
            old_alphabet=TERMINI_OLD_VOCAB,
            initialization_strategy="mean",
        )
        by_hand = embedding_rows(with_mean).copy()
        for token in TERMINI_NEW_TOKENS:
            by_hand[TERMINI_NEW_VOCAB[token]] = by_hand[
                TERMINI_NEW_VOCAB[unmodified_token(token)]
            ]

        np.testing.assert_array_equal(embedding_rows(adapted), by_hand)

    def test_predicts_what_the_base_model_predicts_for_the_residues(self):
        """Decision 37's assert: before any training the expanded model reads a new
        token as the pretrained model reads its unmodified token."""
        model = build_model(TERMINI_OLD_VOCAB)

        adapted = adapt_pretrained_model(
            model,
            TERMINI_NEW_VOCAB,
            old_alphabet=TERMINI_OLD_VOCAB,
            initialization_strategy="unmodified",
        )

        with_new_tokens = ["[UNIMOD:1]-", "A", "M[UNIMOD:35]", "C", "-[UNIMOD:2]"]
        as_residues = [unmodified_token(token) for token in with_new_tokens]
        assert as_residues == ["[]-", "A", "M", "C", "-[]"]

        with torch.no_grad():
            ours = adapted(one_sequence(with_new_tokens, TERMINI_NEW_VOCAB))
            theirs = model(one_sequence(as_residues, TERMINI_OLD_VOCAB))

        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(ours),
            keras.ops.convert_to_numpy(theirs),
            atol=1e-6,
        )

    def test_unknown_unmodified_token_keeps_the_mean_and_warns(self, caplog):
        model = build_model(TERMINI_OLD_VOCAB)
        new_alphabet = {**TERMINI_OLD_VOCAB, "W[UNIMOD:1]": 10}
        old_weights = embedding_rows(model)

        with caplog.at_level(logging.WARNING, logger="dlomix.models._vocabulary"):
            adapted = adapt_pretrained_model(
                model,
                new_alphabet,
                old_alphabet=TERMINI_OLD_VOCAB,
                initialization_strategy="unmodified",
            )

        residue_rows = [idx for token, idx in TERMINI_OLD_VOCAB.items() if idx > 1]
        np.testing.assert_allclose(
            embedding_rows(adapted)[10], old_weights[residue_rows].mean(axis=0)
        )
        warnings_about_the_token = [
            record
            for record in caplog.records
            if record.levelno == logging.WARNING
            and "W[UNIMOD:1]" in record.getMessage()
        ]
        assert len(warnings_about_the_token) == 1
        assert "'W'" in warnings_about_the_token[0].getMessage()


# --------------------------------- best-fit -----------------------------------


def predicted_spectra(model, sequences, alphabet):
    """The model's own predictions for ``sequences``, as observed intensities."""
    data = FragmentIonIntensityDataset(
        data_format="hf",
        test_data_source=raw_data(sequences),
        sequence_column="sequence",
        label_column="label",
        alphabet=alphabet,
        **DATASET_KWARGS,
    )
    outputs = []
    with torch.no_grad():
        for batch in data.tensor_test_data:
            inputs = {column: batch[column] for column in ("sequence", *FEATURES)}
            outputs.append(model(inputs).cpu().numpy())
    return np.concatenate(outputs, axis=0)


class TestBestFit:
    """One candidate is the right answer by construction: the new token's observed
    spectra *are* what the pretrained model predicts for the same peptides with the
    token written as that candidate, so substituting it scores a perfect fit."""

    SEQUENCES = ["ADCEF", "EDCAF", "FDCEA", "ADCEA"]
    ANSWER = "D"

    @pytest.fixture
    def search(self):
        model = build_model(OLD_VOCAB)
        as_answer = [s.replace("D", self.ANSWER) for s in self.SEQUENCES]
        with_token = [s.replace("D", NEW_TOKEN) for s in self.SEQUENCES]
        labels = predicted_spectra(model, as_answer, OLD_VOCAB)
        data = raw_data(with_token, labels)

        adapted, fit_info = adapt_pretrained_model(
            model,
            NEW_VOCAB,
            old_alphabet=OLD_VOCAB,
            initialization_strategy="best-fit",
            random_seed=42,
            best_fit_kwargs={
                "new_hf_data": data,
                "sequence_column": "sequence",
                "label_column": "label",
                "return_fit_info": True,
                "dataset_kwargs": DATASET_KWARGS,
            },
        )
        return model, adapted, fit_info[NEW_TOKEN]

    def test_finds_the_token_the_spectra_were_made_from(self, search):
        model, adapted, info = search

        assert info["old_token"] == self.ANSWER
        assert info["eval"] == pytest.approx(1.0, abs=1e-4)  # a perfect fit
        assert info["eval"] == max(info["scores"].values())
        # and the new token's row is that token's row
        np.testing.assert_array_equal(
            embedding_rows(adapted)[NEW_VOCAB[NEW_TOKEN]],
            embedding_rows(model)[OLD_VOCAB[self.ANSWER]],
        )

    def test_fit_info_has_the_keys_of_the_tensorflow_search(self, search):
        _, _, info = search

        assert set(info) == {
            "old_token",
            "old_token_idx",
            "eval",
            "initialization",
            "scores",
            "examples",
            "n_with_token",
            "n_left_out",
            "n_searched",
        }
        assert (info["initialization"], info["examples"]) == ("best-fit", "sole-token")
        assert (info["n_with_token"], info["n_left_out"]) == (4, 0)
        assert info["n_searched"] == 4
        assert info["old_token_idx"] == OLD_VOCAB[self.ANSWER]
        assert set(info["scores"]) == OLD_VOCAB.keys() - {"-", "X"}

    def test_the_known_rows_are_untouched_by_the_search(self, search):
        model, adapted, _ = search

        for token, old_idx in OLD_VOCAB.items():
            np.testing.assert_array_equal(
                embedding_rows(adapted)[NEW_VOCAB[token]],
                embedding_rows(model)[old_idx],
                err_msg=token,
            )

    def test_the_seeded_sample_is_the_rows_a_numpy_restatement_picks(self):
        """With more spectra than the search looks at, the sample is the one
        ``np.random.default_rng(seed).permutation`` gives — the same rows the
        TensorFlow search takes, because it is the same code."""
        model = build_model(OLD_VOCAB)
        sequences = [
            f"{first}{NEW_TOKEN}CD{last}" for first in "ACDEF" for last in "AF"
        ]
        data = raw_data(sequences)

        def searched(seed, n):
            _, fit_info = adapt_pretrained_model(
                model,
                NEW_VOCAB,
                old_alphabet=OLD_VOCAB,
                initialization_strategy="best-fit",
                random_seed=seed,
                best_fit_kwargs={
                    "new_hf_data": data,
                    "sequence_column": "sequence",
                    "label_column": "label",
                    "n_examples_for_eval": n,
                    "return_fit_info": True,
                    "dataset_kwargs": DATASET_KWARGS,
                },
            )
            return fit_info[NEW_TOKEN]

        info = searched(seed=0, n=3)
        assert (info["n_with_token"], info["n_searched"]) == (len(sequences), 3)

        # the rows the search scored, recomputed here: sorted(permutation[:3])
        order = np.random.default_rng(0).permutation(len(sequences))
        rows = sorted(int(i) for i in order[:3])
        expected = data.select(rows)
        _, by_hand = adapt_pretrained_model(
            model,
            NEW_VOCAB,
            old_alphabet=OLD_VOCAB,
            initialization_strategy="best-fit",
            best_fit_kwargs={
                "new_hf_data": expected,
                "sequence_column": "sequence",
                "label_column": "label",
                "return_fit_info": True,
                "dataset_kwargs": DATASET_KWARGS,
            },
        )
        assert info["scores"] == pytest.approx(by_hand[NEW_TOKEN]["scores"], abs=1e-6)
        # and a different seed scores different spectra
        assert any(searched(seed, 3)["scores"] != info["scores"] for seed in (1, 2, 3))

    def test_a_token_without_examples_keeps_the_mean(self):
        model = build_model(OLD_VOCAB)
        unseen = "T[UNIMOD:3]"
        new_alphabet = {**NEW_VOCAB, unseen: 8}
        data = raw_data([f"A{NEW_TOKEN}CDEF"])

        adapted, fit_info = adapt_pretrained_model(
            model,
            new_alphabet,
            old_alphabet=OLD_VOCAB,
            initialization_strategy="best-fit",
            best_fit_kwargs={
                "new_hf_data": data,
                "sequence_column": "sequence",
                "label_column": "label",
                "return_fit_info": True,
                "dataset_kwargs": DATASET_KWARGS,
            },
        )

        info = fit_info[unseen]
        assert (info["initialization"], info["old_token"]) == ("mean", None)
        assert (info["scores"], info["n_searched"]) == ({}, 0)
        np.testing.assert_allclose(
            embedding_rows(adapted)[8],
            embedding_rows(model)[2:].mean(axis=0),
            rtol=1e-6,
        )

    def test_the_model_is_left_in_the_mode_it_was_in(self):
        model = build_model(OLD_VOCAB)
        model.train()
        data = raw_data([f"A{NEW_TOKEN}CDEF", f"E{NEW_TOKEN}CDEF"])

        adapt_pretrained_model(
            model,
            NEW_VOCAB,
            old_alphabet=OLD_VOCAB,
            initialization_strategy="best-fit",
            best_fit_kwargs={
                "new_hf_data": data,
                "sequence_column": "sequence",
                "label_column": "label",
                "dataset_kwargs": DATASET_KWARGS,
            },
        )

        assert model.training
        assert all(module.training for module in model.modules())
