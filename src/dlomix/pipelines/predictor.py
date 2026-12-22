"""
Bundle a trained model with its preprocessor for one-call inference (HF-style).

``InferencePipeline`` ties a model together with the
:class:`~dlomix.data.inference.PeptidePreprocessor` that reproduces its training-time
preprocessing, so users can ``predict`` directly on raw sequences and ``save``/``load``
both as a single artifact. Backend (TensorFlow/PyTorch) is selected at import time via
``DLOMIX_BACKEND`` (see :mod:`dlomix.config`).

A PyTorch model is stored without pickle, as ``model_config.json`` + ``model.safetensors``
(see :mod:`dlomix.models.serialization_torch`); a TensorFlow model as ``model.keras``.
"""

import json
import warnings
from pathlib import Path

import numpy as np

from .._hub import validated_subfolder
from ..config import _BACKEND, PYTORCH_BACKEND
from ..data.inference import PeptidePreprocessor
from ..data.processing.chain import padded_sequence_length

_IS_TORCH = _BACKEND in PYTORCH_BACKEND

PIPELINE_META_NAME = "dlomix_inference_pipeline.json"
TF_MODEL_FILE = "model.keras"
TORCH_MODEL_FILE = "model.safetensors"
# the whole pickled module, as dlomix 0.4.0 and earlier saved it
LEGACY_TORCH_MODEL_FILE = "model.pt"
# version of the PyTorch bundle layout: 2 is safetensors + model_config.json
TORCH_FORMAT_VERSION = 2

_PICKLE_WARNING = (
    "InferencePipeline.load(allow_pickle=True) loads a pickle, which can run code: "
    "only for bundles you trust."
)


def _model_vocab_size(model):
    """Best-effort read of a model's embedding vocab size (None if unavailable)."""
    embedding = getattr(model, "embedding", None)
    if embedding is None:
        return None
    if hasattr(embedding, "input_dim"):  # tf.keras.layers.Embedding
        return embedding.input_dim
    if hasattr(embedding, "num_embeddings"):  # torch.nn.Embedding
        return embedding.num_embeddings
    return None


def _model_expected_seq_len(model):
    """Best-effort read of a model's expected input width (None if unavailable).

    Returns the *padded* width, so it is directly comparable with
    ``PeptidePreprocessor.padded_seq_len``. Models that do not expose
    ``raw_seq_length`` (everything but the Prosit intensity predictors) are not
    checked.
    """
    raw_seq_length = getattr(model, "raw_seq_length", None)
    if raw_seq_length is None:
        return None
    with_termini = getattr(model, "with_termini", False)
    return padded_sequence_length(raw_seq_length, with_termini)


class InferencePipeline:
    """A model + its preprocessor, with a single ``predict`` and combined save/load.

    Parameters
    ----------
    model :
        A trained dlomix model (TensorFlow or PyTorch, matching the active backend).
    preprocessor : PeptidePreprocessor
        The preprocessor reproducing the model's training-time preprocessing.
    """

    def __init__(self, model, preprocessor: PeptidePreprocessor):
        self.model = model
        self.preprocessor = preprocessor
        self._check_model_consistency()

    @classmethod
    def from_model_and_dataset(cls, model, dataset) -> "InferencePipeline":
        """Bundle a model with the preprocessor derived from a processed dataset."""
        return cls(model, dataset.get_preprocessor())

    def _check_model_consistency(self) -> None:
        model_vocab = _model_vocab_size(self.model)
        if model_vocab is not None and model_vocab != self.preprocessor.vocab_size:
            raise ValueError(
                f"Model/preprocessor mismatch: the model's embedding vocabulary size is "
                f"{model_vocab}, but the preprocessor alphabet has "
                f"{self.preprocessor.vocab_size} tokens. They were likely not trained "
                f"together."
            )

        # Both sides must be *padded* widths. Comparing against the preprocessor's
        # configured `max_seq_len` instead rejected every correct with_termini=True
        # pipeline, because the preprocessor adds the two terminal positions itself.
        expected_seq_len = _model_expected_seq_len(self.model)
        produced_seq_len = self.preprocessor.padded_seq_len
        if expected_seq_len is not None and expected_seq_len != produced_seq_len:
            raise ValueError(
                f"Model/preprocessor mismatch: the model expects sequences of length "
                f"{expected_seq_len}, but the preprocessor produces {produced_seq_len} "
                f"(max_seq_len={self.preprocessor.max_seq_len}, "
                f"with_termini={self.preprocessor.with_termini}). They were likely not "
                f"trained together."
            )

    def predict(self, inputs, **predict_kwargs) -> np.ndarray:
        """Preprocess raw inputs and run the model, returning a numpy array."""
        tensors = self.preprocessor(inputs)

        if _IS_TORCH:
            return self._predict_torch(tensors)
        return np.asarray(self.model.predict(tensors, **predict_kwargs))

    def _predict_torch(self, loader) -> np.ndarray:
        import torch

        single_input = len(self.preprocessor.input_columns) == 1
        seq_column = self.preprocessor.input_columns[0]

        self.model.eval()
        outputs = []
        with torch.no_grad():
            for batch in loader:
                model_input = batch[seq_column] if single_input else batch
                out = self.model(model_input)
                outputs.append(out.detach().cpu().numpy())
        return np.concatenate(outputs, axis=0)

    def save(self, path: str, overwrite: bool = False) -> str:
        """Save the preprocessor + model + pipeline metadata to a directory.

        On PyTorch the model is stored as ``model_config.json`` + ``model.safetensors``,
        which load without pickle; its class must be one of the six dlomix models or
        registered with :func:`dlomix.models.register_torch_model`. Run one batch
        through a new model before saving it, so that its lazy layers exist. On
        TensorFlow the model is stored as ``model.keras``.

        Parameters
        ----------
        path : str
            The directory to write the bundle into.
        overwrite : bool, optional
            Write into a directory that is not empty. Defaults to False. On PyTorch a
            ``model.pt`` left there by dlomix 0.4.0 or earlier is removed.

        Returns
        -------
        str
            ``path``.
        """
        path_obj = Path(path)
        if path_obj.exists() and any(path_obj.iterdir()) and not overwrite:
            raise FileExistsError(
                f"Directory {path} already exists and is not empty. "
                f"Set overwrite=True to replace it."
            )
        path_obj.mkdir(parents=True, exist_ok=True)

        self.preprocessor.save(str(path_obj))

        if _IS_TORCH:
            from ..models.serialization_torch import save_torch_model

            save_torch_model(self.model, path_obj)
            # a pickle from an older bundle must not stay next to the new files
            (path_obj / LEGACY_TORCH_MODEL_FILE).unlink(missing_ok=True)
        else:
            # .keras format reloads registered models as their original class
            self.model.save(str(path_obj / TF_MODEL_FILE))

        meta = {
            "backend": "pytorch" if _IS_TORCH else "tensorflow",
            "model_class": type(self.model).__name__,
            "fingerprint": self.preprocessor.fingerprint,
            # the settings behind the fingerprint, to name what changed on a mismatch
            "recipe": self.preprocessor.recipe,
            "vocab_size": self.preprocessor.vocab_size,
        }
        if _IS_TORCH:
            meta["format_version"] = TORCH_FORMAT_VERSION
            meta["model_file"] = TORCH_MODEL_FILE
        (path_obj / PIPELINE_META_NAME).write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        return str(path_obj)

    @classmethod
    def load(cls, path: str, allow_pickle: bool = False) -> "InferencePipeline":
        """Load a bundled model + preprocessor saved with :meth:`save`.

        A PyTorch bundle from dlomix 0.4.1 or later (``model.safetensors``) loads
        without pickle, onto the CPU. A bundle from dlomix 0.4.0 or earlier holds a
        pickled model (``model.pt``): unpickling it can run any code the file
        contains, so it is refused unless ``allow_pickle=True``. Convert a bundle
        from a trusted source once with
        ``InferencePipeline.load(path, allow_pickle=True).save(new_path)``.

        Parameters
        ----------
        path : str
            The bundle directory.
        allow_pickle : bool, optional
            Load a PyTorch ``model.pt`` bundle, which runs code from the file. Only
            for bundles you trust. Defaults to False. Ignored on TensorFlow.

        Returns
        -------
        InferencePipeline
        """
        path_obj = Path(path)
        meta = json.loads((path_obj / PIPELINE_META_NAME).read_text(encoding="utf-8"))

        saved_backend = meta.get("backend")
        current_backend = "pytorch" if _IS_TORCH else "tensorflow"
        if saved_backend and saved_backend != current_backend:
            raise ValueError(
                f"Pipeline was saved with the '{saved_backend}' backend but the active "
                f"backend is '{current_backend}'. Set DLOMIX_BACKEND={saved_backend} "
                f"before importing dlomix."
            )

        preprocessor = PeptidePreprocessor.load(str(path_obj))

        if meta.get("fingerprint") and meta["fingerprint"] != preprocessor.fingerprint:
            saved, loaded = meta.get("recipe"), preprocessor.recipe
            if saved is None:  # bundles saved before the recipe was recorded
                changed = "which settings changed is not recorded in this bundle"
            else:
                keys = sorted(
                    key
                    for key in saved.keys() | loaded.keys()
                    if saved.get(key) != loaded.get(key)
                )
                changed = f"changed settings: {', '.join(keys)}"
            warnings.warn(
                "Loaded preprocessor fingerprint does not match the one recorded when "
                "the pipeline was saved; preprocessing may differ from training "
                f"({changed})."
            )

        if _IS_TORCH:
            model = cls._load_torch_model(path_obj, allow_pickle)
        else:
            import tensorflow as tf

            model = tf.keras.models.load_model(str(path_obj / TF_MODEL_FILE))

        return cls(model, preprocessor)

    @staticmethod
    def _load_torch_model(path_obj: Path, allow_pickle: bool):
        if (path_obj / TORCH_MODEL_FILE).exists():
            from ..models.serialization_torch import load_torch_model

            return load_torch_model(path_obj)

        legacy_file = path_obj / LEGACY_TORCH_MODEL_FILE
        if not legacy_file.exists():
            raise FileNotFoundError(
                f"No PyTorch model in {path_obj}: expected {TORCH_MODEL_FILE}."
            )
        if not allow_pickle:
            raise ValueError(
                f"{legacy_file} is a pickled model, saved by dlomix 0.4.0 or earlier. "
                "Loading it runs code from the file, so it is refused by default. "
                "If the bundle comes from a source you trust, convert it once with\n"
                f"    InferencePipeline.load({str(path_obj)!r}, allow_pickle=True)"
                ".save(new_path)\n"
                "and load new_path from then on."
            )

        import torch

        warnings.warn(_PICKLE_WARNING, UserWarning, stacklevel=3)
        return torch.load(str(legacy_file), weights_only=False)

    # ----------------------------------------------------------- HuggingFace Hub

    def push_to_hub(
        self,
        repo_id: str,
        token: str = None,
        private: bool = False,
        commit_message: str = "Upload dlomix inference pipeline",
        subfolder: str = None,
    ) -> str:
        """Push the bundled model + preprocessor to a HuggingFace Hub repo.

        The repo holds the same files as :meth:`save` (preprocessor, model, metadata)
        plus an auto-generated model card. Returns the repo id.

        Without ``subfolder`` the repo is one bundle: every push mirrors it, and files
        of earlier pushes that the bundle does not have are deleted.

        With ``subfolder`` (e.g. ``"models/rt"``) the bundle goes into that folder of
        the repo, so one repo can hold several, as for the models of one study. The
        push mirrors only that folder: files outside it, the repo's own
        ``README.md`` included, are never changed or deleted. The model card is
        written into the folder and shows how to load it with
        :meth:`from_pretrained`'s ``subfolder``.
        """
        import tempfile

        from huggingface_hub import HfApi, create_repo

        subfolder = validated_subfolder(subfolder)
        # deletions apply inside path_in_repo only (huggingface_hub >= 0.20)
        folder = {} if subfolder is None else {"path_in_repo": subfolder}

        create_repo(repo_id, token=token, private=private, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            self.save(tmp, overwrite=True)
            self._write_model_card(tmp, repo_id, subfolder=subfolder)
            HfApi(token=token).upload_folder(
                repo_id=repo_id,
                folder_path=tmp,
                commit_message=commit_message,
                # mirror the bundle's folder: drop any stale files from prior pushes
                delete_patterns="*",
                **folder,
            )
        return repo_id

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str,
        token: str = None,
        revision: str = None,
        allow_pickle: bool = False,
        subfolder: str = None,
        **snapshot_kwargs,
    ) -> "InferencePipeline":
        """Load a pipeline previously pushed with :meth:`push_to_hub`.

        The repo's files are written by whoever pushed it: load repos from sources you
        trust, and pin ``revision`` to a commit hash for a repo you depend on.

        ``subfolder`` loads the bundle in that folder of the repo (e.g.
        ``"models/rt"``), as pushed with :meth:`push_to_hub`'s ``subfolder``; only
        that folder is downloaded. It cannot be combined with ``allow_patterns``.
        Without it, the bundle at the repo's root is loaded.

        ``allow_pickle`` is passed to :meth:`load`: a PyTorch repo pushed with dlomix
        0.4.0 or earlier holds a pickle, which is refused unless it is True. Only set
        it for a repo you trust; better, ask its owner to push it again. On TensorFlow,
        ``model.keras`` is loaded in Keras' safe mode; keep Keras up to date, as older
        Keras 3 releases have known ways around it.
        """
        from huggingface_hub import snapshot_download

        subfolder = validated_subfolder(subfolder)
        if subfolder is not None:
            if "allow_patterns" in snapshot_kwargs:
                raise ValueError(
                    "subfolder downloads only that folder of the repository; pass "
                    "either subfolder or allow_patterns, not both."
                )
            snapshot_kwargs["allow_patterns"] = f"{subfolder}/*"

        local_dir = snapshot_download(
            repo_id=repo_id, token=token, revision=revision, **snapshot_kwargs
        )
        if subfolder is None:
            return cls.load(local_dir, allow_pickle=allow_pickle)

        bundle = Path(local_dir) / subfolder
        if not (bundle / PIPELINE_META_NAME).is_file():
            raise FileNotFoundError(
                f"The folder '{subfolder}' of the Hugging Face Hub repository "
                f"'{repo_id}' (revision {revision or 'main'!r}) holds no dlomix "
                f"inference pipeline: it has no {PIPELINE_META_NAME}. Check the "
                "folder name, or push the pipeline there with "
                "push_to_hub(..., subfolder=...)."
            )
        return cls.load(str(bundle), allow_pickle=allow_pickle)

    def _write_model_card(
        self, directory: str, repo_id: str, subfolder: str = None
    ) -> None:
        backend = "pytorch" if _IS_TORCH else "tensorflow"
        model_format = (
            f"safetensors (`{TORCH_MODEL_FILE}` + `model_config.json`)"
            if _IS_TORCH
            else f"Keras (`{TF_MODEL_FILE}`)"
        )
        prep = self.preprocessor
        predict_block = self._usage_predict_block(prep)

        notes = []
        if prep.model_features:
            cols = ", ".join(f"`{f}`" for f in prep.model_features)
            notes.append(
                f"This model requires the feature column(s) {cols} to be provided "
                f"alongside the sequences at inference time."
            )
        if prep.extracted_feature_names:
            cols = ", ".join(f"`{f}`" for f in prep.extracted_feature_names)
            notes.append(
                f"The feature(s) {cols} are computed from the sequence automatically — "
                f"you do not supply them."
            )
        features_note = ("\n\n" + "\n\n".join(notes)) if notes else ""
        title = repo_id if subfolder is None else f"{repo_id} / {subfolder}"
        load_arguments = (
            f'"{repo_id}"'
            if subfolder is None
            else f'"{repo_id}", subfolder="{subfolder}"'
        )

        card = f"""---
tags:
- dlomix
- proteomics
library_name: dlomix
---

# {title}

A [DLOmix](https://github.com/wilhelm-lab/dlomix) inference pipeline bundling a
`{type(self.model).__name__}` model with its `PeptidePreprocessor`.

- Backend: **{backend}**
- Model format: {model_format}
- Vocabulary size: {prep.vocab_size}
- Preprocessor fingerprint: `{prep.fingerprint}`{features_note}

## Usage

```python
from dlomix.pipelines import InferencePipeline

pipeline = InferencePipeline.from_pretrained({load_arguments})
predictions = {predict_block}
```

> Load under the same `DLOMIX_BACKEND` ({backend}) used when the pipeline was saved.
"""
        (Path(directory) / "README.md").write_text(card, encoding="utf-8")

    @staticmethod
    def _usage_predict_block(prep) -> str:
        """Build a predict() example matching the model's required inputs."""
        example_seqs = '["PEPTIDEK", "ACDEM[UNIMOD:35]K"]'
        if not prep.model_features:
            # sequence-only model: a plain list of sequences is enough
            return f"pipeline.predict({example_seqs})"

        # metadata model: inputs must be a dict of sequence + feature columns
        lines = [f'    "{prep.sequence_column}": {example_seqs},']
        for feat in prep.model_features:
            lines.append(f'    "{feat}": [...],  # one entry per sequence')
        return "pipeline.predict({\n" + "\n".join(lines) + "\n})"
