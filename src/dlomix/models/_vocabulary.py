"""Vocabulary expansion, written once for both backends.

The parts of :mod:`dlomix.models.model_utils` that do not touch a model's
framework: building the expanded embedding matrix (NumPy) and searching, per new
token, the pretrained token that predicts its spectra best. The search needs
predictions, which it asks for through a ``predict`` callable the backend's own
module supplies, so nothing here imports TensorFlow or PyTorch.

Both ``model_utils`` (TensorFlow) and ``model_utils_torch`` (PyTorch) import from
here, which is what makes the two backends' expansions the same function: the rows
of ``random`` with one seed, of ``mean`` and of ``unmodified`` are the same arrays
on both, and the search picks the same token from the same spectra.
"""

import logging
import warnings
from typing import Dict, Optional

import numpy as np

from dlomix.data import FragmentIonIntensityDataset, sequence_tokens
from dlomix.data.processing.processors import unmodified_token

logger = logging.getLogger(__name__)


# The padding and unknown tokens carry no residue information, and their embeddings
# are not trained like a residue's: they never initialize a new token, neither as a
# best-fit candidate nor as part of the mean.
_NON_RESIDUE_TOKENS = ("-", "X")


def _create_expanded_embedding_weights(
    old_weights: np.ndarray,
    old_alphabet: Dict[str, int],
    new_alphabet: Dict[str, int],
    initialization_strategy: str,
    random_seed: Optional[int],
    target_vocab_size: Optional[int] = None,
) -> np.ndarray:
    """Create expanded embedding weights matrix with transferred and initialized embeddings.

    ``target_vocab_size`` is the number of rows the matrix must have. It defaults
    to ``len(new_alphabet)``, but models that reserve extra slots (e.g. for
    padding or termini tokens) size their embedding larger than the alphabet.
    """

    embedding_dim = old_weights.shape[1]
    new_vocab_size = (
        len(new_alphabet) if target_vocab_size is None else target_vocab_size
    )

    max_index = max(new_alphabet.values(), default=-1)
    if max_index >= new_vocab_size:
        raise ValueError(
            f"Alphabet index {max_index} is out of range for an embedding with "
            f"{new_vocab_size} rows. The alphabet indices must fit the embedding size."
        )

    if random_seed is not None:
        np.random.seed(random_seed)

    # Initialize new embeddings ("unmodified" starts from the mean rows; the rows of
    # the new tokens are copied below, once the known rows are in place)
    if initialization_strategy in ("mean", "unmodified"):
        residue_rows = [
            idx
            for token, idx in old_alphabet.items()
            if token not in _NON_RESIDUE_TOKENS
        ]
        if not residue_rows:
            raise ValueError(
                f"initialization_strategy='{initialization_strategy}' needs at least "
                "one token other than "
                f"{_NON_RESIDUE_TOKENS} in the old alphabet to average."
            )
        mean_embedding = np.mean(old_weights[residue_rows], axis=0)
        new_weights = np.tile(mean_embedding, (new_vocab_size, 1))
        logger.info(
            "Initialized new embeddings with the mean of the residue embeddings"
        )
    elif initialization_strategy == "random":
        limit = np.sqrt(6.0 / (new_vocab_size + embedding_dim))
        new_weights = np.random.uniform(
            -limit, limit, size=(new_vocab_size, embedding_dim)
        ).astype(np.float32)
        logger.info("Initialized new embeddings with random Xavier uniform")
    else:
        raise ValueError(f"Unknown initialization_strategy: {initialization_strategy}")

    # Transfer common embeddings
    transferred_count = 0
    new_token_count = 0

    for token, new_idx in new_alphabet.items():
        if token in old_alphabet:
            old_idx = old_alphabet[token]
            new_weights[new_idx] = old_weights[old_idx]
            transferred_count += 1
        else:
            new_token_count += 1

    logger.info(
        f"Transfer complete: {transferred_count} common embeddings transferred, "
        f"{new_token_count} new tokens initialized"
    )

    if initialization_strategy == "unmodified":
        for token, new_idx in new_alphabet.items():
            if token in old_alphabet:
                continue
            residue = unmodified_token(token)
            if residue in old_alphabet:
                new_weights[new_idx] = old_weights[old_alphabet[residue]]
            else:
                logger.warning(
                    "The unmodified token '%s' of new token '%s' is not in the old "
                    "alphabet; the new token keeps the mean initialization.",
                    residue,
                    token,
                )

    return new_weights


def _as_numpy(values):
    """A metric's result as NumPy, whatever kind of tensor it returned.

    ``dlomix.losses`` is ``keras.ops`` code, and on PyTorch ``keras.ops`` returns its
    result on Keras' default device, which on a Mac is the GPU (MPS). Such a tensor
    cannot go to NumPy directly, so it is converted through Keras rather than with
    ``np.asarray``. Anything that is already NumPy or plain Python is left to NumPy,
    because a user's ``eval_metric`` need not return a tensor at all.
    """
    if isinstance(values, (np.ndarray, np.generic, list, tuple, float, int)):
        return np.asarray(values)

    import keras

    return np.asarray(keras.ops.convert_to_numpy(values))


def _find_best_fit_tokens_for_new_tokens(
    new_hf_data,
    alphabet_old,
    alphabet_new,
    predict,
    sequence_column="modified_sequence",
    label_column="intensities_raw",
    n_examples_for_eval=100,
    min_examples_for_eval=20,
    eval_metric=None,
    random_seed=None,
    **dataset_kwargs,
):
    """Search, for every new token, the pretrained token that predicts its spectra best.

    A candidate is scored by encoding the new token as the candidate and taking
    ``1 - median(eval_metric)`` of the pretrained model over the token's examples.
    Every pretrained token but padding and unknown is a candidate; the first of
    equal scores wins.

    ``predict`` is how the pretrained model is run, so that this search is the same
    code on both backends: it takes the throwaway
    :class:`~dlomix.data.FragmentIonIntensityDataset` the search just built and
    yields one ``(labels, predictions)`` pair per batch of its test split. Each
    backend's model utilities pass their own (``model.predict`` for Keras, a
    ``no_grad`` loop for PyTorch).

    Two numbers decide which spectra a new token is searched on:

    - ``n_examples_for_eval`` is the most spectra searched; of more, a random sample
      (``random_seed``) is taken.
    - ``min_examples_for_eval`` is how many spectra with the token as their only new
      token are enough (at most ``n_examples_for_eval``, which is all the search
      would use). With that many, only such spectra are searched, so that no
      candidate is scored on inputs with other, still unknown tokens. With fewer,
      all of them are kept and spectra that also carry other new tokens fill up to
      ``n_examples_for_eval``, the other new tokens encoded as their unmodified
      residue (as the inference preprocessor encodes unseen modifications).

    Returns one dict per new token:

    - ``old_token``, ``old_token_idx``, ``eval``: the pick and its score, or None
      when the token has no examples; it then keeps its mean initialization.
    - ``initialization``: ``"best-fit"`` or ``"mean"``.
    - ``scores``: every candidate's score.
    - ``examples``: ``"sole-token"``, ``"unmodified-fallback"`` or None.
    - ``n_with_token``: spectra containing the token; ``n_left_out``: those of them
      excluded for carrying other new tokens; ``n_searched``: spectra scored.
    """
    import datasets

    if not isinstance(new_hf_data, datasets.Dataset):
        raise ValueError("new_hf_data must be a Hugging Face Dataset object.")
    if n_examples_for_eval < 1 or min_examples_for_eval < 0:
        raise ValueError(
            "n_examples_for_eval must be at least 1 and min_examples_for_eval at "
            f"least 0, got {n_examples_for_eval} and {min_examples_for_eval}."
        )
    enough_sole_token = min(min_examples_for_eval, n_examples_for_eval)

    def sample(rows, size):
        # the rows Dataset.shuffle(seed=random_seed) would put first
        if len(rows) <= size:
            return rows
        order = np.random.default_rng(random_seed).permutation(len(rows))
        return [rows[i] for i in order[:size]]

    if eval_metric is None:
        from dlomix.losses import masked_spectral_distance

        eval_metric = masked_spectral_distance

    new_tokens = list(alphabet_new.keys() - alphabet_old.keys())
    candidates = {
        token: idx
        for token, idx in alphabet_old.items()
        if token not in _NON_RESIDUE_TOKENS
    }

    # the other new tokens as their unmodified residue, where the model knows it
    unmodified_fallback = {
        token: alphabet_old[unmodified_token(token)]
        for token in new_tokens
        if unmodified_token(token) in alphabet_old
    }

    new_tokens_per_row = [
        set(sequence_tokens(sequence)) & set(new_tokens)
        for sequence in new_hf_data[sequence_column]
    ]

    # The search builds one throwaway dataset per candidate, in a process that has
    # usually just trained a model. Hugging Face's multiprocessing forks that process,
    # and a forked TensorFlow runtime hangs or crashes, so these datasets are always
    # built in this process, whatever the caller asked for the fine-tuning dataset.
    search_dataset_kwargs = {**dataset_kwargs, "num_proc": None}

    def score(examples, alphabet):
        # throwaway dataset, built once per candidate: its warnings only repeat noise
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            data = FragmentIonIntensityDataset(
                data_format="hf",
                test_data_source=examples,
                sequence_column=sequence_column,
                label_column=label_column,
                alphabet=alphabet,
                **search_dataset_kwargs,
            )
        per_spectrum = [
            1 - _as_numpy(eval_metric(labels, predictions))
            for labels, predictions in predict(data)
        ]
        return float(np.median(np.concatenate([s.reshape(-1) for s in per_spectrum])))

    datasets.disable_progress_bar()
    try:
        fit_info = {}
        for new in new_tokens:
            with_token = [i for i, row in enumerate(new_tokens_per_row) if new in row]
            sole_token = [i for i in with_token if new_tokens_per_row[i] == {new}]
            with_others = [i for i in with_token if new_tokens_per_row[i] != {new}]

            use_fallback = bool(with_others) and len(sole_token) < enough_sole_token
            base_alphabet = dict(alphabet_old)
            if use_fallback:
                # every spectrum with the token alone, filled up with the others
                rows = sole_token + sample(
                    with_others, n_examples_for_eval - len(sole_token)
                )
                base_alphabet.update(unmodified_fallback)
            else:
                rows = sample(sole_token, n_examples_for_eval)
            examples = new_hf_data.select(sorted(rows))

            scores = {}
            if len(examples) > 0:
                scores = {
                    candidate: score(examples, {**base_alphabet, new: candidate_idx})
                    for candidate, candidate_idx in candidates.items()
                }
            # max returns the first of equal scores
            best = max(scores, key=scores.get) if scores else None

            fit_info[new] = {
                "old_token": best,
                "old_token_idx": candidates[best] if best else None,
                "eval": scores[best] if best else None,
                "initialization": "best-fit" if best else "mean",
                "scores": scores,
                "examples": (
                    None
                    if not scores
                    else "unmodified-fallback" if use_fallback else "sole-token"
                ),
                "n_with_token": len(with_token),
                "n_left_out": 0 if use_fallback else len(with_others),
                "n_searched": len(examples),
            }
    finally:
        datasets.enable_progress_bar()

    return fit_info
