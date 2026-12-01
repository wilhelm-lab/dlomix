"""Pickle-free save/load of the PyTorch models (``dlomix.models.serialization_torch``).

The models are pure PyTorch, so these tests run under either ``DLOMIX_BACKEND``. The
``InferencePipeline`` side (bundle layout, legacy ``model.pt``, Hub) is tested in
``tests/test_inference_pipeline.py``.
"""

import json
import pickle
import sys

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from dlomix.models import serialization_torch
from dlomix.models.chargestate_torch import ChargeStatePredictor
from dlomix.models.deepLC_torch import DeepLCRetentionTimePredictor
from dlomix.models.detectability_torch import DetectabilityModel
from dlomix.models.ionmob_torch import Ionmob
from dlomix.models.prosit_torch import (
    PrositIntensityPredictor,
    PrositRetentionTimePredictor,
)
from dlomix.models.serialization_torch import (
    TORCH_CONFIG_FILE,
    TORCH_MODELS,
    TORCH_WEIGHTS_FILE,
    load_torch_model,
    register_torch_model,
    save_torch_model,
)

ALPHABET = {token: index for index, token in enumerate("-XACDEFGHIKL")}  # 12 tokens
BATCH = 4


def _sequences(width, high=len(ALPHABET), seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(1, high, (BATCH, width), generator=generator)


def _floats(*shape, scale=1.0, offset=0.0, seed=1):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(*shape, generator=generator) * scale + offset


# every model with non-default constructor arguments, and a fixed batch for it
CASES = {
    "PrositRetentionTimePredictor": (
        lambda: PrositRetentionTimePredictor(
            embedding_output_dim=8,
            seq_length=20,
            alphabet=ALPHABET,
            dropout_rate=0.3,
            latent_dropout_rate=0.2,
            recurrent_layers_sizes=(16, 32),
            regressor_layer_size=24,
        ),
        lambda: (_sequences(22),),
    ),
    "PrositIntensityPredictor": (
        lambda: PrositIntensityPredictor(
            input_keys={"SEQUENCE_KEY": "peptide"},
            meta_data_keys={"COLLISION_ENERGY_KEY": "ce", "PRECURSOR_CHARGE_KEY": "z"},
            alphabet=ALPHABET,
            with_termini=False,
            embedding_output_dim=8,
            seq_length=20,
            len_fragment_ion=4,
            dropout_rate=0.1,
            recurrent_layers_sizes=(16, 32),
            regressor_layer_size=24,
            use_meta_data=True,
        ),
        lambda: (
            {
                "peptide": _sequences(20),
                "ce": _floats(BATCH, 1, scale=0.2, offset=0.2),
                "z": torch.eye(6)[torch.tensor([0, 1, 2, 1])],
            },
        ),
    ),
    "ChargeStatePredictor": (
        lambda: ChargeStatePredictor(
            embedding_output_dim=8,
            seq_length=20,
            alphabet=ALPHABET,
            dropout_rate=0.3,
            latent_dropout_rate=0.2,
            recurrent_layers_sizes=(16, 32),
            regressor_layer_size=24,
            num_classes=5,
            model_flavour="dominant",
        ),
        lambda: (_sequences(22),),
    ),
    "DeepLCRetentionTimePredictor": (
        lambda: DeepLCRetentionTimePredictor(
            seq_length=40,
            use_global_features=True,
            alphabet=ALPHABET,
            sequence_input_key="s",
            counts_input_key="c",
            di_counts_input_key="d",
            global_features_input_key="g",
        ),
        lambda: (
            {
                "s": _sequences(40),
                "c": _floats(BATCH, 40, 6, scale=30),
                "d": _floats(BATCH, 20, 6, scale=60, seed=2),
                "g": _floats(BATCH, 10, scale=300, seed=3),
            },
        ),
    ),
    "DetectabilityModel": (
        lambda: DetectabilityModel(
            num_units=8, alphabet_size=12, num_classes=3, padding_idx=0
        ),
        lambda: (_sequences(15),),
    ),
    "Ionmob": (
        lambda: Ionmob(
            num_tokens=12,
            initial_weights=np.array([10.0, 12.0, 14.0]),
            initial_bias=np.array([-50.0, 2.0, 90.0]),
            max_charge=3,
            max_peptide_length=30,
            emb_dim=8,
            gru_1=8,
            gru_2=4,
            do=0.1,
        ),
        lambda: (
            _sequences(20),
            _floats(BATCH, 1, scale=1000, offset=400),
            torch.tensor([1, 2, 3, 2]),
        ),
    ),
}


def _outputs(model, inputs):
    model.eval()
    with torch.no_grad():
        out = model(*inputs)
    return out if isinstance(out, (tuple, list)) else (out,)


def _built_model(name):
    """A model of the case ``name``, run once so that its lazy layers exist."""
    build, make_inputs = CASES[name]
    model = build()
    inputs = make_inputs()
    return model, inputs, _outputs(model, inputs)


def test_cases_cover_the_registry():
    assert set(CASES) == set(TORCH_MODELS)
    assert TORCH_MODELS["Ionmob"] is Ionmob


# ------------------------------------------------------------------- get_config


@pytest.mark.parametrize("name", sorted(CASES))
def test_config_round_trips_through_json(name):
    model = CASES[name][0]()
    config = model.get_config()

    restored = json.loads(json.dumps(config))  # raises if not JSON-serialisable
    rebuilt = type(model).from_config(restored)

    assert rebuilt.get_config() == config
    # same architecture: the same parameter names (lazy ones included)
    assert list(dict(rebuilt.named_parameters())) == list(
        dict(model.named_parameters())
    )


def test_from_config_does_not_change_the_config_passed_in():
    config = json.loads(json.dumps(CASES["Ionmob"][0]().get_config()))
    snapshot = json.loads(json.dumps(config))
    Ionmob.from_config(config)
    assert config == snapshot


def test_ionmob_config_turns_the_initial_fit_back_into_arrays():
    model = Ionmob.from_config(
        json.loads(json.dumps(CASES["Ionmob"][0]().get_config()))
    )
    assert isinstance(model.initial_weights, np.ndarray)
    np.testing.assert_array_equal(model.initial_weights, [10.0, 12.0, 14.0])
    np.testing.assert_array_equal(model.initial_bias, [-50.0, 2.0, 90.0])


def test_prosit_intensity_rejects_unknown_keyword_arguments():
    # **kwargs goes to nn.Module, which accepts none: nothing to store in the config
    with pytest.raises(TypeError):
        PrositIntensityPredictor(name="model")


# --------------------------------------------------------------- 1. round trip


@pytest.mark.parametrize("name", sorted(CASES))
def test_round_trip_keeps_config_weights_and_outputs(name, tmp_path):
    model, inputs, before = _built_model(name)

    save_torch_model(model, tmp_path)
    loaded = load_torch_model(tmp_path)

    assert type(loaded) is type(model)
    assert not loaded.training
    assert loaded.get_config() == model.get_config()

    state, loaded_state = model.state_dict(), loaded.state_dict()
    assert list(loaded_state) == list(state)
    for key, tensor in state.items():
        assert loaded_state[key].device.type == "cpu"
        assert torch.equal(loaded_state[key], tensor), key

    after = _outputs(loaded, inputs)
    assert len(after) == len(before)
    for expected, actual in zip(before, after):
        assert torch.equal(actual, expected)


def test_saved_files_hold_no_pickle_and_name_no_module(tmp_path):
    model, _, _ = _built_model("PrositRetentionTimePredictor")
    save_torch_model(model, tmp_path)

    assert {p.name for p in tmp_path.iterdir()} == {
        TORCH_CONFIG_FILE,
        TORCH_WEIGHTS_FILE,
    }
    spec = json.loads((tmp_path / TORCH_CONFIG_FILE).read_text())
    assert spec == {
        "class": "PrositRetentionTimePredictor",
        "config": model.get_config(),
    }
    assert "dlomix" not in (tmp_path / TORCH_CONFIG_FILE).read_text()
    # a safetensors file starts with the 8-byte length of its JSON header
    assert (tmp_path / TORCH_WEIGHTS_FILE).read_bytes()[8:9] == b"{"


# ------------------------------------------------------------- 2. no pickle


def _forbid_pickle(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("pickle must not be used to load a model")

    monkeypatch.setattr(pickle, "load", refuse)
    monkeypatch.setattr(pickle, "loads", refuse)
    monkeypatch.setattr(pickle, "Unpickler", refuse)
    monkeypatch.setattr(torch, "load", refuse)


@pytest.mark.parametrize("name", sorted(CASES))
def test_load_never_unpickles(name, tmp_path, monkeypatch):
    model, inputs, before = _built_model(name)
    save_torch_model(model, tmp_path)

    _forbid_pickle(monkeypatch)
    loaded = load_torch_model(tmp_path)

    assert torch.equal(_outputs(loaded, inputs)[0], before[0])


# ------------------------------------------------------------- 5. unknown class


@pytest.mark.parametrize(
    "class_name",
    ["dlomix_payload_module.Model", "dlomix_payload_module", "Encoder", None, ["x"]],
)
def test_unknown_class_is_refused_and_nothing_is_imported(class_name, tmp_path):
    model, _, _ = _built_model("PrositRetentionTimePredictor")
    save_torch_model(model, tmp_path)
    spec = json.loads((tmp_path / TORCH_CONFIG_FILE).read_text())
    spec["class"] = class_name
    (tmp_path / TORCH_CONFIG_FILE).write_text(json.dumps(spec))
    modules_before = set(sys.modules)

    with pytest.raises(ValueError, match="not registered") as error:
        load_torch_model(tmp_path)

    assert "PrositRetentionTimePredictor" in str(error.value)  # lists the registry
    assert "dlomix_payload_module" not in sys.modules
    assert set(sys.modules) == modules_before


# ------------------------------------------------------------ 6. strict weights


def _rewrite_weights(directory, change):
    path = directory / TORCH_WEIGHTS_FILE
    tensors = load_file(str(path))
    change(tensors)
    save_file(tensors, str(path))


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda t: t.pop("output_layer.weight"), id="missing-key"),
        # created on the first forward pass, so materialized from the file
        pytest.param(lambda t: t.pop("attention.b"), id="missing-lazy-key"),
        pytest.param(lambda t: t.update(extra=torch.zeros(3)), id="unexpected-key"),
    ],
)
def test_load_is_strict(change, tmp_path):
    model, _, _ = _built_model("PrositRetentionTimePredictor")
    save_torch_model(model, tmp_path)
    _rewrite_weights(tmp_path, change)

    with pytest.raises(RuntimeError, match="(?i)missing|unexpected"):
        load_torch_model(tmp_path)


def test_load_rejects_weights_of_the_wrong_shape(tmp_path):
    model, _, _ = _built_model("PrositRetentionTimePredictor")
    save_torch_model(model, tmp_path)
    _rewrite_weights(
        tmp_path, lambda t: t.update({"output_layer.weight": torch.zeros(2, 24)})
    )

    with pytest.raises(RuntimeError, match="size mismatch"):
        load_torch_model(tmp_path)


# --------------------------------------------------------------- save guards


def test_save_refuses_an_unbuilt_model_with_lazy_layers(tmp_path):
    with pytest.raises(ValueError, match="run one batch"):
        save_torch_model(PrositRetentionTimePredictor(alphabet=ALPHABET), tmp_path)
    assert not (tmp_path / TORCH_WEIGHTS_FILE).exists()


_ACCELERATOR = (
    "cuda"
    if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available() else None
)


@pytest.mark.skipif(_ACCELERATOR is None, reason="needs a CUDA or MPS device")
def test_save_from_an_accelerator_does_not_move_the_model(tmp_path):
    model, inputs, _ = _built_model("PrositRetentionTimePredictor")
    model.to(_ACCELERATOR)

    save_torch_model(model, tmp_path)

    assert {p.device.type for p in model.parameters()} == {_ACCELERATOR}
    loaded = load_torch_model(tmp_path)
    for key, tensor in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], tensor.cpu()), key


# --------------------------------------------------------------- 7. registration


@pytest.fixture
def registry(monkeypatch):
    """A copy of the registry, so that a test's registrations do not leak."""
    copy = dict(TORCH_MODELS)
    monkeypatch.setattr(serialization_torch, "TORCH_MODELS", copy)
    return copy


class ScaledRetentionTimePredictor(PrositRetentionTimePredictor):
    """A user's own model: a dlomix model with an extra constructor argument."""

    def __init__(self, scale=2.0, **kwargs):
        super().__init__(**kwargs)
        self.scale = scale

    def forward(self, inputs, **kwargs):
        return super().forward(inputs, **kwargs) * self.scale

    def get_config(self):
        return {**super().get_config(), "scale": self.scale}


def _user_model():
    model = ScaledRetentionTimePredictor(
        scale=3.0, alphabet=ALPHABET, recurrent_layers_sizes=(16, 32)
    )
    inputs = (_sequences(22),)
    return model, inputs, _outputs(model, inputs)


def test_user_subclass_is_refused_until_registered(registry, tmp_path):
    model, inputs, before = _user_model()

    with pytest.raises(TypeError, match="ScaledRetentionTimePredictor"):
        save_torch_model(model, tmp_path)

    register_torch_model(ScaledRetentionTimePredictor)
    save_torch_model(model, tmp_path)
    loaded = load_torch_model(tmp_path)

    assert type(loaded) is ScaledRetentionTimePredictor
    assert loaded.scale == 3.0
    assert torch.equal(_outputs(loaded, inputs)[0], before[0])


def test_bundle_of_an_unregistered_class_does_not_load(registry, tmp_path):
    model, _, _ = _user_model()
    register_torch_model(ScaledRetentionTimePredictor, name="Scaled")
    save_torch_model(model, tmp_path)
    del registry["Scaled"]  # as in a fresh process that did not register it

    with pytest.raises(ValueError, match="'Scaled'.*not registered"):
        load_torch_model(tmp_path)


def test_register_works_as_a_decorator(registry):
    @register_torch_model
    class Decorated(ScaledRetentionTimePredictor):
        pass

    assert registry["Decorated"] is Decorated


def test_class_without_from_config_cannot_be_registered(registry):
    class NoFromConfig(torch.nn.Module):
        def get_config(self):
            return {}

    class NoGetConfig(torch.nn.Module):
        @classmethod
        def from_config(cls, config):
            return cls()

    with pytest.raises(TypeError, match="from_config"):
        register_torch_model(NoFromConfig)
    with pytest.raises(TypeError, match="get_config"):
        register_torch_model(NoGetConfig)
    with pytest.raises(TypeError, match="nn.Module"):
        register_torch_model(dict)
    assert "NoFromConfig" not in registry and "NoGetConfig" not in registry


def test_registering_a_taken_name_raises(registry):
    with pytest.raises(ValueError, match="already registered"):
        register_torch_model(ScaledRetentionTimePredictor, name="Ionmob")

    register_torch_model(ScaledRetentionTimePredictor)
    with pytest.raises(ValueError, match="already registered"):
        register_torch_model(ScaledRetentionTimePredictor)

    assert registry["Ionmob"] is Ionmob
