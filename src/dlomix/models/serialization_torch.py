"""
Save and load dlomix PyTorch models without pickle.

A model is stored as two files:

- ``model_config.json``: ``{"class": <registered name>, "config": model.get_config()}``
- ``model.safetensors``: the ``state_dict``, tensors only.

Loading looks the class name up in :data:`TORCH_MODELS`, a fixed registry of the six
dlomix PyTorch models, rebuilds the model with ``from_config`` and loads the weights
strictly, on the CPU. Nothing is unpickled and no module path is read from the files,
so a bundle cannot make the loader import or run code. A model class of your own is
loaded only after you register it with :func:`register_torch_model`.
"""

import copy
import json
from pathlib import Path

import torch
from torch.nn.parameter import is_lazy

from .chargestate_torch import ChargeStatePredictor
from .deepLC_torch import DeepLCRetentionTimePredictor
from .detectability_torch import DetectabilityModel
from .ionmob_torch import Ionmob
from .prosit_torch import PrositIntensityPredictor, PrositRetentionTimePredictor

TORCH_CONFIG_FILE = "model_config.json"
TORCH_WEIGHTS_FILE = "model.safetensors"

#: The model classes :func:`load_torch_model` can build, by name. Only top-level
#: models: their sublayers are rebuilt by the model's ``__init__``.
TORCH_MODELS = {
    cls.__name__: cls
    for cls in (
        PrositRetentionTimePredictor,
        PrositIntensityPredictor,
        ChargeStatePredictor,
        DeepLCRetentionTimePredictor,
        DetectabilityModel,
        Ionmob,
    )
}


def register_torch_model(cls, name=None):
    """Allow :func:`load_torch_model` to build ``cls``.

    Register your own model class (for example a subclass of a dlomix model) to save
    and load it like a dlomix model. ``cls`` must be a ``torch.nn.Module`` with
    ``get_config()`` and a ``from_config(config)`` classmethod, where ``get_config``
    returns every constructor argument as JSON-serialisable values.

    Parameters
    ----------
    cls : type
        The model class.
    name : str, optional
        The name stored in ``model_config.json``. Defaults to ``cls.__name__``.

    Returns
    -------
    type
        ``cls``, so the function also works as a class decorator.

    Raises
    ------
    TypeError
        If ``cls`` is not a ``torch.nn.Module`` subclass or lacks ``get_config`` or
        ``from_config``.
    ValueError
        If ``name`` is already registered.
    """
    if not (isinstance(cls, type) and issubclass(cls, torch.nn.Module)):
        raise TypeError(f"{cls!r} is not a torch.nn.Module subclass.")
    missing = [
        method
        for method in ("get_config", "from_config")
        if not callable(getattr(cls, method, None))
    ]
    if missing:
        raise TypeError(
            f"{cls.__name__} cannot be registered: it has no {' or '.join(missing)}."
        )

    name = cls.__name__ if name is None else name
    if not isinstance(name, str) or not name:
        raise TypeError(f"The name must be a non-empty string, got {name!r}.")
    if name in TORCH_MODELS:
        raise ValueError(
            f"The name {name!r} is already registered for "
            f"{TORCH_MODELS[name].__module__}.{TORCH_MODELS[name].__qualname__}."
        )
    TORCH_MODELS[name] = cls
    return cls


def _registered_name(model):
    for name, cls in TORCH_MODELS.items():
        if type(model) is cls:
            return name
    raise TypeError(
        f"{type(model).__module__}.{type(model).__qualname__} is not a registered "
        f"model class, so it cannot be saved in a form that loads without pickle. "
        f"Registered: {', '.join(sorted(TORCH_MODELS))}. Register your own class "
        f"with dlomix.models.serialization_torch.register_torch_model."
    )


def save_torch_model(model, directory):
    """Save a registered PyTorch model as ``model_config.json`` + ``model.safetensors``.

    The weights are written from a CPU copy when the model is on another device, so
    the model passed in is not moved.

    Parameters
    ----------
    model : torch.nn.Module
        A model whose exact class is registered in :data:`TORCH_MODELS`.
    directory : str or Path
        An existing directory to write the two files into.

    Raises
    ------
    TypeError
        If the model's class is not registered.
    ValueError
        If the model still has uninitialized (lazy) parameters.
    """
    from safetensors.torch import save_model

    name = _registered_name(model)

    tensors = [*model.parameters(), *model.buffers()]
    if any(is_lazy(tensor) for tensor in tensors):
        raise ValueError(
            f"{type(model).__name__} has parameters that are created on the first "
            "forward pass; run one batch through the model before saving it."
        )

    directory = Path(directory)
    spec = {"class": name, "config": model.get_config()}
    (directory / TORCH_CONFIG_FILE).write_text(
        json.dumps(spec, indent=2), encoding="utf-8"
    )

    if any(tensor.device.type != "cpu" for tensor in tensors):
        model = copy.deepcopy(model).cpu()
    save_model(model, str(directory / TORCH_WEIGHTS_FILE))


def _materialize_lazy_tensors(model, weights_path):
    """Give the model's lazy parameters the shapes stored in the weights file.

    The dlomix models create some parameters on the first forward pass (as Keras
    layers do when they are built). ``safetensors.torch.load_model`` cannot handle
    such parameters, so they are materialized first; ``load_model`` then fills them.
    """
    from safetensors import safe_open

    lazy = {
        name: tensor
        for name, tensor in [*model.named_parameters(), *model.named_buffers()]
        if is_lazy(tensor)
    }
    if not lazy:
        return

    with safe_open(str(weights_path), framework="pt", device="cpu") as weights:
        stored = set(weights.keys())
        missing = sorted(name for name in lazy if name not in stored)
        if missing:
            raise RuntimeError(
                f"Error(s) in loading the weights of {type(model).__name__}: "
                f"missing key(s) {missing} in {weights_path}."
            )
        for name, tensor in lazy.items():
            tensor.materialize(tuple(weights.get_slice(name).get_shape()))


def load_torch_model(directory):
    """Load a model saved with :func:`save_torch_model`, on the CPU, in eval mode.

    Parameters
    ----------
    directory : str or Path
        The directory holding ``model_config.json`` and ``model.safetensors``.

    Returns
    -------
    torch.nn.Module

    Raises
    ------
    ValueError
        If ``model_config.json`` names a class that is not registered.
    RuntimeError
        If the weights file misses a key of the model or has one the model lacks.
    """
    from safetensors.torch import load_model

    directory = Path(directory)
    spec = json.loads((directory / TORCH_CONFIG_FILE).read_text(encoding="utf-8"))
    name = spec.get("class") if isinstance(spec, dict) else None
    if not isinstance(name, str) or name not in TORCH_MODELS:
        raise ValueError(
            f"{directory / TORCH_CONFIG_FILE} names the model class {name!r}, which "
            f"is not registered. Registered: {', '.join(sorted(TORCH_MODELS))}. A "
            f"class of your own loads after register_torch_model."
        )

    # the constructor initializes like Keras; the stored weights overwrite all of it
    model = TORCH_MODELS[name].from_config(spec.get("config", {}))

    weights_path = directory / TORCH_WEIGHTS_FILE
    _materialize_lazy_tensors(model, weights_path)
    load_model(model, str(weights_path), strict=True, device="cpu")
    model.eval()
    return model
