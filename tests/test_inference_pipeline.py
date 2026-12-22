"""Tests for InferencePipeline (model + preprocessor bundling)."""

import warnings
from pathlib import Path

import numpy as np
import pytest
from datasets import Dataset

from dlomix.config import _BACKEND, PYTORCH_BACKEND
from dlomix.data import (
    FragmentIonIntensityDataset,
    PeptidePreprocessor,
    RetentionTimeDataset,
)
from dlomix.models import PrositIntensityPredictor, PrositRetentionTimePredictor
from dlomix.pipelines import InferencePipeline

DATASET_TYPE = "pt" if _BACKEND in PYTORCH_BACKEND else "tf"

_CARD_ALPHABET = {
    "-": 0,
    "X": 1,
    "A": 2,
    "C": 3,
    "D": 4,
    "E": 5,
    "K": 6,
    "P": 7,
    "M": 8,
}


class _FakeModel:
    """Stand-in model with no embedding (consistency check is skipped)."""


class _FakeSeqLenModel:
    """Stand-in model exposing only raw_seq_length/with_termini."""

    def __init__(self, raw_seq_length, with_termini):
        self.raw_seq_length = raw_seq_length
        self.with_termini = with_termini


def _make_card(tmp_path, **prep_kwargs) -> str:
    prep = PeptidePreprocessor(
        alphabet=_CARD_ALPHABET,
        sequence_column="modified_sequence",
        max_seq_len=30,
        dataset_type=DATASET_TYPE,
        **prep_kwargs,
    )
    pipe = InferencePipeline(_FakeModel(), prep)
    pipe._write_model_card(str(tmp_path), "omsh/test-model")
    return (tmp_path / "README.md").read_text()


RAW_SEQUENCES = [
    "ACDEFGHIK",
    "PEPTIDEK",
    "MKLVAAR",
    "GGGGSSSK",
    "ACDEFGHIKLMN",
    "PEPK",
    "MMMKL",
    "AAACCCDDD",
    "KKLLMMNN",
    "PPQQRRSS",
]


@pytest.fixture(scope="module")  # read-only in every test
def rt_dataset():
    seqs = RAW_SEQUENCES * 4
    data = {
        "modified_sequence": seqs,
        "indexed_retention_time": [float(len(s)) for s in seqs],
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return RetentionTimeDataset(
            data_source=Dataset.from_dict(data),
            data_format="hf",
            sequence_column="modified_sequence",
            label_column="indexed_retention_time",
            val_ratio=0.2,
            max_seq_len=20,
            batch_size=8,
            dataset_type=DATASET_TYPE,
        )


def _built_rt_model(rt_dataset):
    """A new retention time model, its parameters built on real tensors."""
    model = PrositRetentionTimePredictor(
        seq_length=22, alphabet=rt_dataset.extended_alphabet
    )
    if DATASET_TYPE == "pt":
        import torch

        batch = next(iter(rt_dataset.tensor_train_data))
        with torch.no_grad():
            model(batch["modified_sequence"])
    else:
        model.predict(rt_dataset.tensor_train_data, verbose=0)
    return model


@pytest.fixture(scope="module")  # read-only in every test
def rt_model(rt_dataset):
    return _built_rt_model(rt_dataset)


def test_predict_on_raw_sequences(rt_dataset, rt_model):
    pipe = InferencePipeline.from_model_and_dataset(rt_model, rt_dataset)
    preds = pipe.predict(["ACDEFGHIK", "PEPTIDEK"])
    assert preds.shape[0] == 2
    assert np.isfinite(preds).all()


def test_consistency_check_rejects_mismatched_model(rt_dataset):
    # model built with a deliberately different (smaller) vocabulary
    small_alphabet = {"-": 0, "X": 1, "A": 2, "C": 3}
    bad_model = PrositRetentionTimePredictor(seq_length=22, alphabet=small_alphabet)
    with pytest.raises(ValueError, match="Model/preprocessor mismatch"):
        InferencePipeline.from_model_and_dataset(bad_model, rt_dataset)


def test_consistency_check_rejects_mismatched_seq_len(rt_dataset):
    # rt_dataset is max_seq_len=20 with termini, so it produces width 22.
    # A model built for 30 residues expects 32 and must be rejected.
    bad_model = _FakeSeqLenModel(raw_seq_length=30, with_termini=True)
    with pytest.raises(ValueError, match="Model/preprocessor mismatch"):
        InferencePipeline.from_model_and_dataset(bad_model, rt_dataset)


def test_consistency_check_accepts_model_that_accounts_for_termini(rt_dataset):
    """Regression: a correct with_termini pair used to be rejected.

    The check compared the model's *padded* width against the preprocessor's
    *configured* ``max_seq_len``, which omits the two terminal positions the
    preprocessor adds itself. Both sides here produce 22, so this must pass.
    """
    assert rt_dataset.with_termini is True
    assert rt_dataset.max_seq_len == 20

    good_model = _FakeSeqLenModel(raw_seq_length=20, with_termini=True)
    pipeline = InferencePipeline.from_model_and_dataset(good_model, rt_dataset)

    assert pipeline.preprocessor.padded_seq_len == 22


def test_padded_seq_len_matches_the_emitted_tensor_width(rt_dataset):
    """``padded_seq_len`` must describe what the preprocessor actually emits."""
    preprocessor = rt_dataset.get_preprocessor()

    batch = next(iter(preprocessor(["ACDEFGHIK", "PEPTIDEK"])))
    # A sequence-only model gets the bare tensor; a metadata model gets a dict.
    sequences = (
        batch[preprocessor.sequence_column] if isinstance(batch, dict) else batch
    )
    emitted_width = np.asarray(sequences).shape[-1]

    assert emitted_width == preprocessor.padded_seq_len
    assert emitted_width != preprocessor.max_seq_len  # termini add two positions


@pytest.mark.parametrize("with_termini", [True, False])
def test_prosit_intensity_pipeline_builds_for_both_termini_settings(with_termini):
    """End-to-end regression for the failure seen in run_prosit_intensity.py.

    ``PrositIntensityPredictor`` is the only model exposing ``raw_seq_length``, so it
    is the only one the sequence-length check applies to. With ``with_termini=True``
    -- the default on both the dataset and the model -- building the pipeline used to
    raise ``Model/preprocessor mismatch``.
    """
    sequences = [f"{seq}K" for seq in RAW_SEQUENCES] * 4
    data = {
        "modified_sequence": sequences,
        "intensities_raw": [[0.1] * 174 for _ in sequences],
        "precursor_charge_onehot": [[1, 0, 0, 0, 0, 0] for _ in sequences],
        "collision_energy_aligned_normed": [0.25 for _ in sequences],
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dataset = FragmentIonIntensityDataset(
            data_source=Dataset.from_dict(data),
            data_format="hf",
            sequence_column="modified_sequence",
            label_column="intensities_raw",
            model_features=[
                "precursor_charge_onehot",
                "collision_energy_aligned_normed",
            ],
            max_seq_len=30,
            batch_size=8,
            val_ratio=0.2,
            with_termini=with_termini,
            dataset_type=DATASET_TYPE,
        )

    model = PrositIntensityPredictor(
        seq_length=30,
        input_keys={"SEQUENCE_KEY": "modified_sequence"},
        meta_data_keys={
            "COLLISION_ENERGY_KEY": "collision_energy_aligned_normed",
            "PRECURSOR_CHARGE_KEY": "precursor_charge_onehot",
        },
        with_termini=with_termini,
        alphabet=dataset.extended_alphabet,
        use_meta_data=True,
    )

    pipeline = InferencePipeline.from_model_and_dataset(model, dataset)

    expected_width = 32 if with_termini else 30
    assert pipeline.preprocessor.padded_seq_len == expected_width
    assert model.seq_length == expected_width
    # the width the training data actually carries, which both must agree with
    assert len(dataset["train"][0]["modified_sequence"]) == expected_width


def test_save_load_reproduces_predictions(rt_dataset, rt_model, tmp_path):
    pipe = InferencePipeline.from_model_and_dataset(rt_model, rt_dataset)
    seqs = ["ACDEFGHIK", "PEPTIDEK", "MKLVAAR"]
    before = pipe.predict(seqs)

    save_dir = str(tmp_path / "bundle")
    pipe.save(save_dir)

    loaded = InferencePipeline.load(save_dir)
    after = loaded.predict(seqs)

    assert before.shape == after.shape
    np.testing.assert_allclose(before, after, rtol=1e-4, atol=1e-4)


def test_intensity_pipeline_with_metadata_save_load_reproduces_predictions(tmp_path):
    """Prosit intensity with metadata (charge, CE and a fragmentation one-hot)
    survives save/load, and every metadata input reaches the model."""
    sequences = [f"{seq}K" for seq in RAW_SEQUENCES] * 4
    rng = np.random.default_rng(0)
    data = {
        "modified_sequence": sequences,
        "intensities_raw": rng.random((len(sequences), 174)).tolist(),
        "precursor_charge_onehot": [
            list(np.eye(6, dtype=int)[i % 3]) for i in range(len(sequences))
        ],
        "collision_energy_aligned_normed": [0.25 for _ in sequences],
        "method_onehot": [[1, 0] if i % 2 else [0, 1] for i in range(len(sequences))],
    }
    model_features = [
        "precursor_charge_onehot",
        "collision_energy_aligned_normed",
        "method_onehot",
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dataset = FragmentIonIntensityDataset(
            data_source=Dataset.from_dict(data),
            data_format="hf",
            model_features=model_features,
            max_seq_len=30,
            batch_size=8,
            val_ratio=0.2,
            num_proc=None,
            dataset_type=DATASET_TYPE,
        )
    model = PrositIntensityPredictor(
        seq_length=30,
        input_keys={"SEQUENCE_KEY": "modified_sequence"},
        meta_data_keys=model_features,
        alphabet=dataset.extended_alphabet,
        use_meta_data=True,
    )
    pipe = InferencePipeline.from_model_and_dataset(model, dataset)

    inputs = {key: data[key][:6] for key in ["modified_sequence", *model_features]}
    before = pipe.predict(inputs)
    assert before.shape == (6, 174)

    flipped = dict(
        inputs, method_onehot=[[1 - a, 1 - b] for a, b in inputs["method_onehot"]]
    )
    assert not np.allclose(
        pipe.predict(flipped), before
    ), "the fragmentation one-hot must reach the model"

    save_dir = str(tmp_path / "bundle")
    pipe.save(save_dir)
    loaded = InferencePipeline.load(save_dir)

    assert loaded.preprocessor.model_features == model_features
    np.testing.assert_allclose(loaded.predict(inputs), before, rtol=1e-5, atol=1e-6)


def test_save_refuses_existing_nonempty_dir(rt_dataset, rt_model, tmp_path):
    pipe = InferencePipeline.from_model_and_dataset(rt_model, rt_dataset)
    save_dir = tmp_path / "bundle"
    save_dir.mkdir()
    (save_dir / "sentinel.txt").write_text("x")
    with pytest.raises(FileExistsError):
        pipe.save(str(save_dir))
    # overwrite=True succeeds
    assert pipe.save(str(save_dir), overwrite=True)


def test_push_to_hub_uploads_bundle(rt_dataset, rt_model, tmp_path, monkeypatch):
    """push_to_hub writes the full bundle + model card and uploads the folder."""
    import huggingface_hub

    pipe = InferencePipeline.from_model_and_dataset(rt_model, rt_dataset)
    captured = {}

    def fake_create_repo(repo_id, **kwargs):
        captured["repo_id"] = repo_id

    class FakeApi:
        def __init__(self, token=None):
            captured["token"] = token

        def upload_folder(self, repo_id, folder_path, commit_message=None, **kwargs):
            captured["folder"] = folder_path
            captured["delete_patterns"] = kwargs.get("delete_patterns")
            captured["files"] = sorted(p.name for p in Path(folder_path).iterdir())

    monkeypatch.setattr(huggingface_hub, "create_repo", fake_create_repo)
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)

    pipe.push_to_hub("user/rt-model", token="hf_dummy")

    assert captured["repo_id"] == "user/rt-model"
    assert "README.md" in captured["files"]
    assert "dlomix_inference_pipeline.json" in captured["files"]
    assert "dlomix_preprocessor.json" in captured["files"]
    assert any(f.startswith("model.") for f in captured["files"])
    # mirrors the repo to the bundle (drops stale files from prior pushes)
    assert captured["delete_patterns"] == "*"


def test_from_pretrained_delegates_to_load(rt_dataset, rt_model, tmp_path, monkeypatch):
    """from_pretrained downloads the snapshot then reuses load()."""
    import huggingface_hub

    pipe = InferencePipeline.from_model_and_dataset(rt_model, rt_dataset)
    save_dir = str(tmp_path / "snapshot")
    pipe.save(save_dir)

    monkeypatch.setattr(
        huggingface_hub, "snapshot_download", lambda repo_id, **kwargs: save_dir
    )

    loaded = InferencePipeline.from_pretrained("user/rt-model")
    preds = loaded.predict(["ACDEFGHIK", "PEPTIDEK"])
    assert preds.shape[0] == 2


def test_model_card_seq_only_uses_plain_list(tmp_path):
    card = _make_card(tmp_path)
    assert 'pipeline.predict(["PEPTIDEK"' in card
    assert "predict({" not in card  # no dict form for a sequence-only model
    assert "requires the feature column" not in card


def test_model_card_with_model_features_uses_dict(tmp_path):
    card = _make_card(
        tmp_path,
        model_features=["collision_energy_aligned_normed", "precursor_charge_onehot"],
    )
    assert "predict({" in card
    assert '"modified_sequence":' in card
    assert '"collision_energy_aligned_normed": [...]' in card
    assert '"precursor_charge_onehot": [...]' in card
    assert "requires the feature column(s)" in card


def test_model_card_notes_extracted_ptm_features(tmp_path):
    card = _make_card(
        tmp_path,
        model_features=["collision_energy_aligned_normed"],
        features_to_extract=["mod_loss", "delta_mass"],
    )
    # extracted features are computed, not supplied -> not in the predict() dict
    assert '"mod_loss"' not in card
    assert '"delta_mass"' not in card
    assert "computed from the sequence automatically" in card
    assert "`mod_loss`, `delta_mass`" in card


def test_load_warning_names_the_changed_preprocessing_settings(
    rt_dataset, rt_model, tmp_path
):
    import json

    save_dir = tmp_path / "bundle"
    InferencePipeline.from_model_and_dataset(rt_model, rt_dataset).save(str(save_dir))
    artifact = save_dir / "dlomix_preprocessor.json"
    settings = json.loads(artifact.read_text())
    settings["sequence_column"] = "peptide"
    artifact.write_text(json.dumps(settings))

    with pytest.warns(UserWarning, match="changed settings: sequence_column"):
        InferencePipeline.load(str(save_dir))


# ------------------------------------------- bundle formats (dlomix 0.4.1 and later)

requires_torch_backend = pytest.mark.skipif(
    DATASET_TYPE != "pt", reason="the PyTorch bundle needs DLOMIX_BACKEND=pytorch"
)
requires_tensorflow_backend = pytest.mark.skipif(
    DATASET_TYPE != "tf", reason="the TensorFlow bundle needs the TensorFlow backend"
)

# the metadata keys dlomix 0.4.0 wrote, on both backends
_META_KEYS_0_4_0 = {"backend", "model_class", "fingerprint", "recipe", "vocab_size"}
_SEQS = ["ACDEFGHIK", "PEPTIDEK", "MKLVAAR"]


def _read_meta(directory):
    import json

    return json.loads((Path(directory) / "dlomix_inference_pipeline.json").read_text())


def _forbid_pickle(monkeypatch):
    import pickle

    import torch

    def refuse(*args, **kwargs):
        raise AssertionError("loading a safetensors bundle must not unpickle")

    for module, name in [
        (pickle, "load"),
        (pickle, "loads"),
        (pickle, "Unpickler"),
        (torch, "load"),
    ]:
        monkeypatch.setattr(module, name, refuse)


def _write_legacy_torch_bundle(pipe, directory):
    """A bundle as dlomix 0.4.0 saved it: the whole module pickled to model.pt."""
    import json

    import torch

    pipe.save(str(directory))
    (directory / "model.safetensors").unlink()
    (directory / "model_config.json").unlink()
    torch.save(pipe.model, str(directory / "model.pt"))
    meta = {k: v for k, v in _read_meta(directory).items() if k in _META_KEYS_0_4_0}
    (directory / "dlomix_inference_pipeline.json").write_text(json.dumps(meta))
    return str(directory)


@requires_torch_backend
def test_torch_bundle_is_safetensors_and_json(rt_dataset, rt_model, tmp_path):
    save_dir = tmp_path / "bundle"
    InferencePipeline.from_model_and_dataset(rt_model, rt_dataset).save(str(save_dir))

    files = {p.name for p in save_dir.iterdir()}
    assert {"model.safetensors", "model_config.json"} <= files
    assert "model.pt" not in files
    meta = _read_meta(save_dir)
    assert meta["format_version"] == 2
    assert meta["model_file"] == "model.safetensors"
    assert set(meta) == _META_KEYS_0_4_0 | {"format_version", "model_file"}


@requires_torch_backend
def test_torch_bundle_loads_without_pickle(rt_dataset, rt_model, tmp_path, monkeypatch):
    pipe = InferencePipeline.from_model_and_dataset(rt_model, rt_dataset)
    before = pipe.predict(_SEQS)
    save_dir = str(tmp_path / "bundle")
    pipe.save(save_dir)

    _forbid_pickle(monkeypatch)
    loaded = InferencePipeline.load(save_dir)

    np.testing.assert_array_equal(loaded.predict(_SEQS), before)


@requires_torch_backend
def test_legacy_torch_bundle_is_refused_by_default(rt_dataset, rt_model, tmp_path):
    pipe = InferencePipeline.from_model_and_dataset(rt_model, rt_dataset)
    legacy_dir = _write_legacy_torch_bundle(pipe, tmp_path / "legacy")

    with pytest.raises(ValueError, match="allow_pickle") as error:
        InferencePipeline.load(legacy_dir)

    message = str(error.value)
    assert "0.4.0" in message and "runs code" in message
    assert f"InferencePipeline.load({legacy_dir!r}, allow_pickle=True)" in message
    assert ".save(new_path)" in message


@requires_torch_backend
def test_legacy_torch_bundle_converts_with_allow_pickle(
    rt_dataset, rt_model, tmp_path, monkeypatch
):
    pipe = InferencePipeline.from_model_and_dataset(rt_model, rt_dataset)
    before = pipe.predict(_SEQS)
    legacy_dir = _write_legacy_torch_bundle(pipe, tmp_path / "legacy")
    new_dir = str(tmp_path / "converted")

    # the two lines of the error message
    with pytest.warns(UserWarning, match="loads a pickle, which can run code"):
        InferencePipeline.load(legacy_dir, allow_pickle=True).save(new_dir)

    assert "model.pt" not in {p.name for p in Path(new_dir).iterdir()}
    assert _read_meta(new_dir)["format_version"] == 2
    _forbid_pickle(monkeypatch)
    np.testing.assert_array_equal(
        InferencePipeline.load(new_dir).predict(_SEQS), before
    )


@requires_torch_backend
def test_torch_save_over_a_legacy_bundle_removes_the_pickle(
    rt_dataset, rt_model, tmp_path
):
    pipe = InferencePipeline.from_model_and_dataset(rt_model, rt_dataset)
    legacy_dir = _write_legacy_torch_bundle(pipe, tmp_path / "legacy")

    pipe.save(legacy_dir, overwrite=True)

    files = {p.name for p in Path(legacy_dir).iterdir()}
    assert "model.pt" not in files and "model.safetensors" in files


@requires_torch_backend
def test_torch_bundle_without_a_model_file_raises(rt_dataset, rt_model, tmp_path):
    save_dir = tmp_path / "bundle"
    InferencePipeline.from_model_and_dataset(rt_model, rt_dataset).save(str(save_dir))
    (save_dir / "model.safetensors").unlink()

    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        InferencePipeline.load(str(save_dir), allow_pickle=True)


@requires_torch_backend
def test_from_pretrained_refuses_a_legacy_snapshot(
    rt_dataset, rt_model, tmp_path, monkeypatch
):
    import huggingface_hub

    pipe = InferencePipeline.from_model_and_dataset(rt_model, rt_dataset)
    legacy_dir = _write_legacy_torch_bundle(pipe, tmp_path / "snapshot")
    monkeypatch.setattr(
        huggingface_hub, "snapshot_download", lambda repo_id, **kwargs: legacy_dir
    )

    with pytest.raises(ValueError, match="allow_pickle"):
        InferencePipeline.from_pretrained("user/rt-model")

    with pytest.warns(UserWarning, match="loads a pickle"):
        loaded = InferencePipeline.from_pretrained("user/rt-model", allow_pickle=True)
    np.testing.assert_array_equal(loaded.predict(_SEQS), pipe.predict(_SEQS))


@requires_torch_backend
def test_from_pretrained_loads_a_safetensors_snapshot_without_pickle(
    rt_dataset, rt_model, tmp_path, monkeypatch
):
    import huggingface_hub

    pipe = InferencePipeline.from_model_and_dataset(rt_model, rt_dataset)
    save_dir = str(tmp_path / "snapshot")
    pipe.save(save_dir)
    monkeypatch.setattr(
        huggingface_hub, "snapshot_download", lambda repo_id, **kwargs: save_dir
    )

    _forbid_pickle(monkeypatch)
    loaded = InferencePipeline.from_pretrained("user/rt-model")

    np.testing.assert_array_equal(loaded.predict(_SEQS), pipe.predict(_SEQS))


@requires_torch_backend
def test_push_to_hub_uploads_the_safetensors_layout(rt_dataset, rt_model, monkeypatch):
    import huggingface_hub

    captured = {}

    class FakeApi:
        def __init__(self, token=None):
            pass

        def upload_folder(self, repo_id, folder_path, commit_message=None, **kwargs):
            captured["files"] = {p.name for p in Path(folder_path).iterdir()}
            captured["card"] = (Path(folder_path) / "README.md").read_text()

    monkeypatch.setattr(huggingface_hub, "create_repo", lambda repo_id, **kw: None)
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)

    InferencePipeline.from_model_and_dataset(rt_model, rt_dataset).push_to_hub("u/m")

    assert {"model.safetensors", "model_config.json"} <= captured["files"]
    assert "model.pt" not in captured["files"]
    assert "Model format: safetensors" in captured["card"]


def test_model_card_names_the_model_format(tmp_path):
    card = _make_card(tmp_path)
    expected = "safetensors" if DATASET_TYPE == "pt" else "Keras (`model.keras`)"
    assert f"- Model format: {expected}" in card


@requires_tensorflow_backend
def test_tensorflow_bundle_is_unchanged(rt_dataset, rt_model, tmp_path):
    save_dir = tmp_path / "bundle"
    pipe = InferencePipeline.from_model_and_dataset(rt_model, rt_dataset)
    pipe.save(str(save_dir))

    files = {p.name for p in save_dir.iterdir()}
    assert "model.keras" in files
    assert not files & {"model.safetensors", "model_config.json", "model.pt"}
    assert set(_read_meta(save_dir)) == _META_KEYS_0_4_0

    # the same signature on both backends: accepted, and ignored
    loaded = InferencePipeline.load(str(save_dir), allow_pickle=True)
    np.testing.assert_allclose(loaded.predict(_SEQS), pipe.predict(_SEQS), atol=1e-5)


# ---------------------------------------------------------------------------
# subfolder: several bundles in one Hub repository
# ---------------------------------------------------------------------------


class _FakeHub:
    """An in-memory Hub repository store, standing in for the network only.

    ``huggingface_hub``'s own ``upload_folder`` runs: it decides which files are
    added and which are deleted. This fake answers its two network calls, the
    listing of a repo's files and the commit, and the model card's YAML check.
    ``hf_xet`` is switched off so that the upload commits through ``create_commit``;
    the deletions are computed before that branch, the same on both paths.
    """

    def __init__(self, tmp_path):
        self.repos = {}
        self.downloads = []
        self._tmp = tmp_path
        self._snapshots = 0

    def install(self, monkeypatch):
        import huggingface_hub
        import huggingface_hub.hf_api
        from huggingface_hub import CommitOperationDelete

        hub = self

        class FakeApi(huggingface_hub.HfApi):
            def list_repo_files(self, repo_id, **kwargs):
                return sorted(hub.repos[repo_id])

            def _validate_yaml(self, content, **kwargs):
                pass

            def create_commit(self, repo_id, operations, **kwargs):
                files = hub.repos[repo_id]
                for operation in operations:
                    if isinstance(operation, CommitOperationDelete):
                        del files[operation.path_in_repo]
                    else:
                        files[operation.path_in_repo] = Path(
                            operation.path_or_fileobj
                        ).read_bytes()

        def create_repo(repo_id, **kwargs):
            # a new Hub repo starts with its .gitattributes
            hub.repos.setdefault(repo_id, {".gitattributes": b"*.keras filter=lfs"})

        monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
        monkeypatch.setattr(huggingface_hub, "create_repo", create_repo)
        monkeypatch.setattr(huggingface_hub, "snapshot_download", self.snapshot)
        monkeypatch.setattr(
            huggingface_hub.hf_api, "is_xet_available", lambda: False, raising=False
        )
        return self

    def snapshot(self, repo_id, revision=None, allow_patterns=None, **kwargs):
        """The files matching ``allow_patterns``, filtered as huggingface_hub does."""
        from huggingface_hub.utils import filter_repo_objects

        self.downloads.append({"revision": revision, "allow_patterns": allow_patterns})
        self._snapshots += 1
        local_dir = self._tmp / f"snapshot-{self._snapshots}"
        files = self.repos[repo_id]
        for name in filter_repo_objects(files, allow_patterns=allow_patterns):
            (local_dir / name).parent.mkdir(parents=True, exist_ok=True)
            (local_dir / name).write_bytes(files[name])
        local_dir.mkdir(exist_ok=True)
        return str(local_dir)


@pytest.fixture
def fake_hub(tmp_path, monkeypatch):
    return _FakeHub(tmp_path).install(monkeypatch)


def test_subfolder_round_trip_of_two_bundles_in_one_repo(
    rt_dataset, rt_model, fake_hub
):
    pipelines = {
        "models/a": InferencePipeline.from_model_and_dataset(rt_model, rt_dataset),
        "models/b": InferencePipeline.from_model_and_dataset(
            _built_rt_model(rt_dataset), rt_dataset
        ),
    }
    expected = {
        folder: pipeline.predict(RAW_SEQUENCES)
        for folder, pipeline in pipelines.items()
    }
    # two different models, so loading the wrong folder cannot pass
    assert not np.allclose(expected["models/a"], expected["models/b"])

    for folder, pipeline in pipelines.items():
        pipeline.push_to_hub("user/study", subfolder=folder)

    for folder in pipelines:
        loaded = InferencePipeline.from_pretrained(
            "user/study", revision="v1", subfolder=folder
        )
        np.testing.assert_allclose(
            loaded.predict(RAW_SEQUENCES), expected[folder], rtol=1e-6, atol=1e-6
        )
    # only the folder is downloaded, at the revision asked for
    assert fake_hub.downloads[-1] == {"revision": "v1", "allow_patterns": "models/b/*"}


def test_push_to_a_folder_changes_only_that_folder(rt_dataset, rt_model, fake_hub):
    pipeline = InferencePipeline.from_model_and_dataset(rt_model, rt_dataset)
    pipeline.push_to_hub("user/study", subfolder="b")
    repo = fake_hub.repos["user/study"]
    repo["README.md"] = b"# The study's own card"
    repo["ab/notes.txt"] = b"a folder whose name starts like 'a'"
    outside = dict(repo)

    pipeline.push_to_hub("user/study", subfolder="a")
    repo["a/stale.txt"] = b"left by an earlier push"
    pipeline.push_to_hub("user/study", subfolder="a/")  # a trailing / is dropped

    assert "a/stale.txt" not in repo
    assert {name: repo[name] for name in outside} == outside
    assert "a/dlomix_inference_pipeline.json" in repo
    card = repo["a/README.md"].decode()
    assert "# user/study / a" in card
    assert 'InferencePipeline.from_pretrained("user/study", subfolder="a")' in card


def test_push_without_subfolder_still_mirrors_the_whole_repo(
    rt_dataset, rt_model, fake_hub
):
    pipeline = InferencePipeline.from_model_and_dataset(rt_model, rt_dataset)
    pipeline.push_to_hub("user/rt-model", subfolder="b")
    fake_hub.repos["user/rt-model"]["stale.txt"] = b"left by an earlier push"

    pipeline.push_to_hub("user/rt-model")

    repo = fake_hub.repos["user/rt-model"]
    assert not any(name.startswith("b/") for name in repo)
    assert "stale.txt" not in repo
    assert ".gitattributes" in repo  # huggingface_hub never deletes it
    assert 'InferencePipeline.from_pretrained("user/rt-model")' in (
        repo["README.md"].decode()
    )


def test_from_pretrained_names_a_folder_without_a_bundle(
    rt_dataset, rt_model, fake_hub
):
    InferencePipeline.from_model_and_dataset(rt_model, rt_dataset).push_to_hub(
        "user/study", subfolder="a"
    )

    with pytest.raises(FileNotFoundError, match=r"'b'.*'user/study'.*'v2'"):
        InferencePipeline.from_pretrained("user/study", revision="v2", subfolder="b")


def test_from_pretrained_refuses_subfolder_with_allow_patterns(fake_hub):
    with pytest.raises(ValueError, match="either subfolder or allow_patterns"):
        InferencePipeline.from_pretrained(
            "user/study", subfolder="a", allow_patterns="*.json"
        )
    assert fake_hub.downloads == []


@pytest.mark.parametrize(
    "subfolder, expected",
    [
        (None, None),
        ("a", "a"),
        ("a/", "a"),
        ("models/rt/", "models/rt"),
        ("a.b-c_1", "a.b-c_1"),
    ],
)
def test_validated_subfolder_accepts_a_relative_folder(subfolder, expected):
    from dlomix._hub import validated_subfolder

    assert validated_subfolder(subfolder) == expected


@pytest.mark.parametrize(
    "subfolder",
    ["", "/", "/a", "../a", "a/../b", "a//b", "./a", "a\\b", "a*", "a?", "a[1]", 3],
)
def test_validated_subfolder_refuses_anything_else(subfolder):
    from dlomix._hub import validated_subfolder

    error = TypeError if not isinstance(subfolder, str) else ValueError
    with pytest.raises(error, match="subfolder must be"):
        validated_subfolder(subfolder)


def test_an_invalid_subfolder_raises_before_any_transfer(
    fake_hub, rt_dataset, rt_model
):
    # each entry point validates first; the names themselves are tested above
    with pytest.raises(ValueError, match="subfolder must be"):
        InferencePipeline.from_pretrained("user/study", subfolder="../a")
    with pytest.raises(ValueError, match="subfolder must be"):
        InferencePipeline.from_model_and_dataset(rt_model, rt_dataset).push_to_hub(
            "user/study", subfolder="../a"
        )
    assert fake_hub.downloads == []
    assert fake_hub.repos == {}
