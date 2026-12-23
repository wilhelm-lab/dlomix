"""Model utilities for transferring embeddings for fine-tuning, for PyTorch.

The PyTorch side of :mod:`dlomix.models.model_utils`, which imports TensorFlow and
is therefore unavailable here. What the two have in common — the expanded embedding
matrix and the best-fit search — is in :mod:`dlomix.models._vocabulary` and is run
by both, so ``random`` with one seed, ``mean`` and ``unmodified`` produce the same
rows on both backends.

New in 0.4.3 and experimental: tested for the Prosit intensity model.
"""

import logging
from typing import Dict, Literal, Optional, Sequence

import numpy as np
import torch
from torch.nn.parameter import is_lazy

from ._vocabulary import (
    _create_expanded_embedding_weights,
    _find_best_fit_tokens_for_new_tokens,
)

logger = logging.getLogger(__name__)


def adapt_pretrained_model(
    model: torch.nn.Module,
    new_alphabet: Dict[str, int],
    old_alphabet: Optional[Dict[str, int]] = None,
    embedding_layer_name: str = "embedding",
    initialization_strategy: Literal[
        "random", "mean", "unmodified", "best-fit"
    ] = "random",
    random_seed: Optional[int] = None,
    best_fit_kwargs: Optional[Dict] = None,
) -> torch.nn.Module:
    """Adapt a pretrained PyTorch model to a new vocabulary.

    The PyTorch :func:`~dlomix.models.model_utils.adapt_pretrained_model`: same
    arguments, same return value. ``model`` is left unchanged — a new model of the
    same class is built from its config with ``new_alphabet``, every weight but the
    token embedding is copied across, and the embedding is the pretrained one
    expanded by ``initialization_strategy``. The new model is on ``model``'s device
    and in ``eval()`` mode.

    Parameters
    ----------
    model : torch.nn.Module
        A dlomix PyTorch model whose ``get_config`` carries an ``alphabet``. It must
        have run at least one batch, so that its lazy layers exist.
    new_alphabet : Dict[str, int]
        Token to index in the new vocabulary. It must contain the old one's tokens
        (new tokens after them), as :func:`~dlomix.data.extend_alphabet` writes it.
    old_alphabet : Dict[str, int], optional
        The pretrained vocabulary. Taken from the model when None.
    embedding_layer_name : str, optional
        Attribute name of the token embedding. Defaults to ``"embedding"``.
    initialization_strategy : {'random', 'mean', 'unmodified', 'best-fit'}, optional
        How the new tokens' rows start, as described in
        :func:`~dlomix.models.model_utils.load_and_adapt_pretrained_model`.
    random_seed : int, optional
        Seed of ``'random'`` and of the best-fit sample.
    best_fit_kwargs : Dict, optional
        Options of the best-fit search, as on TensorFlow; ``new_hf_data`` is
        required for that strategy. With ``return_fit_info=True`` the return value
        is ``(model, fit_info)``.

    Returns
    -------
    torch.nn.Module
        The adapted model, or ``(model, fit_info)`` with ``return_fit_info``.

    Raises
    ------
    ValueError
        If the model has not run a batch yet, if its config has no ``alphabet``, or
        if a weight other than the embedding changes shape.
    AttributeError
        If the model has no ``embedding_layer_name`` attribute.
    """
    if old_alphabet is None:
        old_alphabet = get_alphabet_from_model(model)
        if old_alphabet is None:
            raise ValueError(
                "Could not extract alphabet from the model and old_alphabet was not "
                "provided. Please provide old_alphabet explicitly."
            )
        logger.info(f"Extracted alphabet from model: {len(old_alphabet)} tokens")

    first_initialization_strategy = initialization_strategy
    if initialization_strategy == "best-fit":
        if best_fit_kwargs is None:
            best_fit_kwargs = {}
        logger.info("Using best-fit initialization strategy for new embeddings")
        first_initialization_strategy = "mean"  # Fallback to mean for new tokens

    adapted = _expand_embedding_vocabulary(
        model=model,
        new_alphabet=new_alphabet,
        old_alphabet=old_alphabet,
        embedding_layer_name=embedding_layer_name,
        initialization_strategy=first_initialization_strategy,
        random_seed=random_seed,
    )

    if initialization_strategy == "best-fit":
        old_model = model  # unchanged: the expansion builds a new model

        # forward only the options given, so the search's defaults apply otherwise
        search_kwargs = {
            key: best_fit_kwargs[key]
            for key in (
                "sequence_column",
                "label_column",
                "n_examples_for_eval",
                "min_examples_for_eval",
                "eval_metric",
            )
            if best_fit_kwargs.get(key) is not None
        }
        best_fit_dict = _find_best_fit_tokens_for_new_tokens(
            new_hf_data=best_fit_kwargs.get("new_hf_data"),
            alphabet_old=old_alphabet,
            alphabet_new=new_alphabet,
            predict=_torch_predict(old_model),
            random_seed=random_seed,
            **search_kwargs,
            # the search's throwaway datasets must hand out PyTorch tensors even
            # when the process runs under the TensorFlow backend, which is what
            # dataset_type would otherwise follow
            **{**best_fit_kwargs.get("dataset_kwargs", {}), "dataset_type": "pt"},
        )

        old_weights = _embedding_weights(old_model, embedding_layer_name)
        new_weights = _embedding_weights(adapted, embedding_layer_name).copy()

        for new_token, fit_info in best_fit_dict.items():
            if fit_info["old_token"] is None:  # no examples: keep the mean fallback
                logger.warning(
                    "No evaluation examples found for new token '%s'; "
                    "keeping mean-initialization fallback.",
                    new_token,
                )
                continue
            new_idx = new_alphabet[new_token]
            old_idx = fit_info["old_token_idx"]

            new_weights[new_idx] = old_weights[old_idx]

            logger.info(
                f"Best-fit transferred embedding for new token '{new_token}' from old "
                f"token '{fit_info['old_token']}' with eval={fit_info['eval']:.4f}"
            )

        # set the embedding weights one final time to apply all updates
        embedding = _get_embedding_layer(adapted, embedding_layer_name)
        with torch.no_grad():
            embedding.weight.copy_(
                torch.as_tensor(new_weights, dtype=embedding.weight.dtype)
            )

        if best_fit_kwargs.get("return_fit_info", False):
            return adapted, best_fit_dict

    return adapted


def _expand_embedding_vocabulary(
    model: torch.nn.Module,
    new_alphabet: Dict[str, int],
    old_alphabet: Dict[str, int],
    embedding_layer_name: str,
    initialization_strategy: str,
    random_seed: Optional[int],
) -> torch.nn.Module:
    """Rebuild ``model`` with ``new_alphabet`` and carry its weights across."""
    device = _model_device(model)
    old_weights = _embedding_weights(model, embedding_layer_name)

    new_model = _rebuild_model_with_alphabet(model, new_alphabet)

    # Each model applies its own vocabulary convention when sizing the embedding
    # (len(alphabet), or len(alphabet) + 1 / + 2), so take the row count from the
    # layer that will actually hold the weights rather than assuming it.
    new_embedding = _get_embedding_layer(new_model, embedding_layer_name)
    target_vocab_size = int(new_embedding.num_embeddings)

    logger.info(
        f"Expanding vocabulary: old_vocab={old_weights.shape[0]}, "
        f"new_vocab={target_vocab_size}, embedding_dim={old_weights.shape[1]}"
    )

    new_embedding_weights = _create_expanded_embedding_weights(
        old_weights=old_weights,
        old_alphabet=old_alphabet,
        new_alphabet=new_alphabet,
        initialization_strategy=initialization_strategy,
        random_seed=random_seed,
        target_vocab_size=target_vocab_size,
    )

    _transfer_weights(
        old_model=model,
        new_model=new_model,
        embedding_layer_name=embedding_layer_name,
        new_embedding_weights=new_embedding_weights,
    )

    new_model.to(device)
    new_model.eval()
    logger.info("Vocabulary expansion completed successfully")
    return new_model


def _rebuild_model_with_alphabet(
    model: torch.nn.Module, new_alphabet: Dict[str, int]
) -> torch.nn.Module:
    """Recreate ``model`` from its config with ``new_alphabet``.

    The returned model has freshly initialized weights, and the lazy parameters of
    its layers are given the pretrained model's shapes, so that they can be filled;
    the caller transfers the values.
    """
    if _lazy_tensor_names(model):
        raise ValueError(
            "The model must have run a batch before its vocabulary can be expanded: "
            f"{type(model).__name__} creates some of its parameters on the first "
            "forward pass. Run one batch through the model first."
        )

    config = model.get_config()
    if "alphabet" not in config:
        raise ValueError(
            f"{type(model).__name__}.get_config() does not expose an 'alphabet' entry, "
            "so its vocabulary cannot be expanded. Vocabulary expansion requires a model "
            "that serializes its alphabet (PrositIntensityPredictor, "
            "PrositRetentionTimePredictor, ChargeStatePredictor, ...)."
        )
    config["alphabet"] = dict(new_alphabet)
    new_model = type(model).from_config(config)

    # The rebuilt model's lazy parameters do not exist yet and cannot be loaded
    # into. They are given the shapes the pretrained model's have, rather than
    # created by a forward pass, because no input data is available here;
    # ``serialization_torch`` materializes them from a weights file the same way.
    old_state = model.state_dict()
    for name, tensor in _lazy_tensor_names(new_model).items():
        if name not in old_state:
            raise ValueError(
                f"The rebuilt model has a parameter '{name}' that the pretrained model "
                "does not have. This usually means get_config() omits a parameter that "
                "changes the architecture."
            )
        tensor.materialize(tuple(old_state[name].shape))
    return new_model


def _transfer_weights(
    old_model: torch.nn.Module,
    new_model: torch.nn.Module,
    embedding_layer_name: str,
    new_embedding_weights: np.ndarray,
) -> None:
    """Copy every tensor from ``old_model`` to ``new_model`` except the embedding.

    The two models are the same class built from the same config apart from the
    alphabet, so their ``state_dict`` keys are the same; every pair is shape-checked
    and the load is strict, so a key on either side alone is an error. The embedding
    receives ``new_embedding_weights`` instead of a copy.
    """
    old_state, new_state = old_model.state_dict(), new_model.state_dict()
    if extra := sorted(old_state.keys() - new_state.keys()):
        raise ValueError(
            f"The pretrained model has tensors the rebuilt one does not: {extra}. "
            "This usually means get_config() omits a parameter that changes the "
            "architecture."
        )

    embedding = _get_embedding_layer(new_model, embedding_layer_name)
    embedding_keys = {
        name
        for name, module in new_model.named_modules()
        if module is embedding
        for name in (f"{name}.{key}" for key in module.state_dict())
    }

    transferred = {}
    for key, new_tensor in new_state.items():
        if key in embedding_keys:
            continue
        if key not in old_state:
            raise ValueError(
                f"The rebuilt model has a tensor '{key}' that the pretrained model "
                "does not have. This usually means get_config() omits a parameter "
                "that changes the architecture."
            )
        old_tensor = old_state[key]
        if tuple(old_tensor.shape) != tuple(new_tensor.shape):
            raise ValueError(
                f"Shape mismatch while transferring '{key}': the pretrained tensor is "
                f"{tuple(old_tensor.shape)} but the rebuilt one is "
                f"{tuple(new_tensor.shape)}. Only the embedding is expected to change "
                "shape during vocabulary expansion."
            )
        transferred[key] = old_tensor

    for key in embedding_keys:
        transferred[key] = torch.as_tensor(
            new_embedding_weights, dtype=new_state[key].dtype
        )

    new_model.load_state_dict(transferred, strict=True)
    logger.info(
        f"Transferred {len(transferred) - len(embedding_keys)} non-embedding tensors "
        "to the rebuilt model"
    )


def get_alphabet_from_model(model: torch.nn.Module) -> Optional[Dict[str, int]]:
    """The model's alphabet, from ``model.alphabet`` or its config, or None.

    The PyTorch :func:`~dlomix.models.model_utils.get_alphabet_from_model`.
    """
    if hasattr(model, "alphabet"):
        return dict(model.alphabet)

    if hasattr(model, "get_config"):
        try:
            config = model.get_config()
            if "alphabet" in config:
                return dict(config["alphabet"])
        except Exception as e:
            logger.warning(f"Could not extract alphabet from model config: {e}")

    return None


def _get_embedding_layer(
    model: torch.nn.Module, embedding_layer_name: str
) -> torch.nn.Module:
    """The model's token embedding, by attribute name."""
    layer = getattr(model, embedding_layer_name, None)
    if layer is None:
        raise AttributeError(
            f"Embedding layer '{embedding_layer_name}' not found in model. "
            f"Available submodules: {[name for name, _ in model.named_children()]}"
        )
    return layer


def _embedding_weights(model: torch.nn.Module, embedding_layer_name: str) -> np.ndarray:
    """The embedding matrix as NumPy, so that both backends expand the same array."""
    weight = _get_embedding_layer(model, embedding_layer_name).weight
    return weight.detach().cpu().numpy()


def _model_device(model: torch.nn.Module) -> torch.device:
    parameter = next(model.parameters(), None)
    return torch.device("cpu") if parameter is None else parameter.device


def _lazy_tensor_names(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    """The model's parameters and buffers that the first forward pass still creates."""
    return {
        name: tensor
        for name, tensor in [*model.named_parameters(), *model.named_buffers()]
        if is_lazy(tensor)
    }


def _torch_predict(model: torch.nn.Module):
    """How :func:`~dlomix.models._vocabulary._find_best_fit_tokens_for_new_tokens`
    runs a PyTorch model: one ``(labels, predictions)`` pair per batch of the
    throwaway dataset's test split, in ``eval()`` mode under ``no_grad``, on the
    model's device. The model is left in the mode it was in."""

    def predict(data):
        input_columns: Sequence[str] = data._get_input_tensor_column_names()
        label_column = data.label_column[0]
        device = _model_device(model)
        training_modes = [(module, module.training) for module in model.modules()]

        model.eval()
        try:
            with torch.no_grad():
                for batch in data.tensor_test_data:
                    inputs = {
                        column: batch[column].to(device) for column in input_columns
                    }
                    if len(input_columns) == 1:
                        inputs = inputs[input_columns[0]]
                    yield batch[label_column].to(device), model(inputs)
        finally:
            # per module: model.train() would also switch on submodules in eval mode
            for module, training in training_modes:
                module.training = training

    return predict
