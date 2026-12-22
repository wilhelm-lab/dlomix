"""Evaluate a model, or predictions made elsewhere, on a split of a dataset."""

import sys
from typing import List, Optional

import numpy as np
import pandas as pd

from ..data.processing.processors import SequenceParsingProcessor
from ..data.tensor_conversion import to_tf_tensor_dataset, to_torch_dataloader
from .postprocessing import normalize_intensity_predictions

PREDICTIONS_COLUMN = "intensities_pred"


def evaluate_intensity(
    model,
    dataset,
    split: str = "test",
    precursor_charge_column: str = "precursor_charge_onehot",
    columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Predict the spectra of a split and score them against the observed ones.

    The predictions are post-processed as Prosit does (see
    :func:`~dlomix.reports.postprocessing.normalize_intensity_predictions`): negative
    intensities are clipped, the ions a peptide cannot produce are set to -1, and
    each spectrum is normalized to its base peak. The spectral angle is computed
    between the post-processed prediction and the observed intensities.

    Parameters
    ----------
    model:
        A fragment ion intensity model, e.g.
        :class:`~dlomix.models.PrositIntensityPredictor`: a Keras model or a PyTorch
        module. A PyTorch module predicts on the device it is on, in evaluation mode,
        and is left in the mode it was in.
    dataset:
        The :class:`~dlomix.data.FragmentIonIntensityDataset` the model's inputs come
        from.
    split:
        The split to evaluate: ``"train"``, ``"val"`` or ``"test"`` (default).
    precursor_charge_column:
        Column with the one-hot precursor charge, needed to mask the fragment
        charges a precursor cannot produce.
    columns:
        Further columns of the split to return, e.g. identifiers. Defaults to the
        dataset's ``dataset_columns_to_keep``.

    Returns
    -------
    pandas.DataFrame
        One row per spectrum, in the order of the split (also for a shuffled
        training split), with the parsed sequence, the observed intensities, the
        precursor charge, ``columns``, the post-processed prediction
        (``intensities_pred``) and the ``spectral_angle``.
    """
    is_keras = hasattr(model, "predict")
    if not is_keras and not _is_torch_module(model):
        raise TypeError(
            "evaluate_intensity needs a Keras model (with a predict method) or a "
            f"PyTorch module, got {type(model).__name__}. Predict the split yourself "
            "and pass the result to score_intensity_predictions."
        )
    dataset._check_if_split_exists(split)

    # inputs only and never shuffled, so that predictions line up with the rows
    to_inputs = to_tf_tensor_dataset if is_keras else to_torch_dataloader
    input_columns = dataset._get_input_tensor_column_names()
    inputs = to_inputs(
        dataset.hf_dataset[split],
        input_columns=input_columns,
        batch_size=dataset.batch_size,
    )
    if is_keras:
        predictions = model.predict(inputs, verbose=0)
    else:
        predictions = _predict_torch(model, inputs, input_columns)

    return score_intensity_predictions(
        predictions,
        dataset,
        split=split,
        precursor_charge_column=precursor_charge_column,
        columns=columns,
    )


def _is_torch_module(model) -> bool:
    # a PyTorch module exists only once torch is imported, so this never imports it
    torch = sys.modules.get("torch")
    return torch is not None and isinstance(model, torch.nn.Module)


def _predict_torch(model, loader, input_columns: List[str]) -> np.ndarray:
    """Predict the batches of an input-only loader on the model's device."""
    import torch

    parameter = next(model.parameters(), None)
    device = torch.device("cpu") if parameter is None else parameter.device
    training_modes = [(module, module.training) for module in model.modules()]

    outputs = []
    model.eval()
    try:
        with torch.no_grad():
            for batch in loader:
                inputs = {column: batch[column].to(device) for column in input_columns}
                if len(input_columns) == 1:
                    inputs = inputs[input_columns[0]]
                outputs.append(model(inputs).cpu().numpy())
    finally:
        # per module: model.train() would also switch on submodules kept in eval mode
        for module, training in training_modes:
            module.training = training
    return np.concatenate(outputs, axis=0)


def score_intensity_predictions(
    predictions,
    dataset,
    split: str = "test",
    precursor_charge_column: str = "precursor_charge_onehot",
    columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Score predicted spectra of a split against the observed ones.

    The scoring of :func:`evaluate_intensity` for predictions made elsewhere: by an
    :class:`~dlomix.pipelines.InferencePipeline` from the raw rows, or by another
    tool. They are post-processed and scored in the same way, so the spectral angles
    are comparable.

    Parameters
    ----------
    predictions:
        One predicted spectrum per row of the split, in the split's row order:
        an array of shape ``(rows, ions)`` or a sequence of such rows.
    dataset:
        The :class:`~dlomix.data.FragmentIonIntensityDataset` holding the split.
    split:
        The split the predictions belong to: ``"train"``, ``"val"`` or ``"test"``
        (default).
    precursor_charge_column:
        Column with the one-hot precursor charge, needed to mask the fragment
        charges a precursor cannot produce.
    columns:
        Further columns of the split to return, e.g. identifiers. Defaults to the
        dataset's ``dataset_columns_to_keep``.

    Returns
    -------
    pandas.DataFrame
        As :func:`evaluate_intensity`: one row per spectrum, in the order of the
        split, with the post-processed prediction (``intensities_pred``) and the
        ``spectral_angle``.
    """
    dataset._check_if_split_exists(split)
    hf_split = dataset.hf_dataset[split]
    if len(predictions) != len(hf_split):
        raise ValueError(
            f"{len(predictions)} predictions for the {len(hf_split)} rows of the "
            f"'{split}' split: pass one prediction per row, in the split's order."
        )

    sequence_column = SequenceParsingProcessor.PARSED_COL_NAMES["seq"]
    label_column = dataset.label_column[0]
    if columns is None:
        columns = [c for c in dataset.dataset_columns_to_keep if c in hf_split.features]
    selected = [sequence_column, label_column, precursor_charge_column, *columns]
    result = hf_split.select_columns(list(dict.fromkeys(selected))).to_pandas()
    result[PREDICTIONS_COLUMN] = list(np.asarray(predictions))

    return normalize_intensity_predictions(
        result,
        sequence_column_name=sequence_column,
        labels_column_name=label_column,
        predictions_column_name=PREDICTIONS_COLUMN,
        precursor_charge_column_name=precursor_charge_column,
    )
