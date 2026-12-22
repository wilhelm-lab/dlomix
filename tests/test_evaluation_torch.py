"""evaluate_intensity for PyTorch models (the Keras path: test_evaluation.py)."""

from os.path import join

import numpy as np
import pandas as pd
import pytest
import torch

from dlomix.data import FragmentIonIntensityDataset
from dlomix.models.prosit_torch import PrositIntensityPredictor
from dlomix.reports import evaluate_intensity, score_intensity_predictions

FEATURES = ["precursor_charge_onehot", "collision_energy_aligned_normed"]


def build_dataset(assets, **kwargs):
    return FragmentIonIntensityDataset(
        data_format="parquet",
        data_source=join(assets, "file_3.parquet"),
        sequence_column="sequence",
        label_column="intensities",
        with_termini=False,
        val_ratio=0.1,
        batch_size=8,
        shuffle=True,  # the training split's batches are shuffled; the result is not
        dataset_type="pt",
        **kwargs,
    )


def build_model(dataset, **kwargs):
    return PrositIntensityPredictor(
        seq_length=30,
        alphabet=dataset.extended_alphabet,
        with_termini=False,
        recurrent_layers_sizes=(8, 16),
        regressor_layer_size=16,
        **kwargs,
    )


@pytest.fixture(scope="module")
def dataset(download_path_for_assets):
    return build_dataset(download_path_for_assets, model_features=FEATURES)


@pytest.fixture(scope="module")
def model(dataset):
    return build_model(dataset, use_meta_data=True, meta_data_keys=FEATURES)


def predict_by_hand(model, split, columns):
    """The split's rows fed to the model directly, in their order, in one batch."""
    rows = split.with_format("numpy", columns=columns)[:]
    inputs = {"sequence": torch.as_tensor(rows["sequence"], dtype=torch.long)}
    for column in columns[1:]:
        inputs[column] = torch.as_tensor(rows[column], dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        return model(inputs if len(columns) > 1 else inputs["sequence"]).numpy()


def assert_same_scores(result, expected):
    assert list(result.columns) == list(expected.columns)
    np.testing.assert_allclose(
        np.stack(result["intensities_pred"]),
        np.stack(expected["intensities_pred"]),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        result["spectral_angle"], expected["spectral_angle"], atol=1e-5
    )
    others = [c for c in expected if c not in ("intensities_pred", "spectral_angle")]
    pd.testing.assert_frame_equal(result[others], expected[others])


def test_equals_scoring_predictions_made_by_hand_in_split_order(dataset, model):
    # the training split is the shuffled one, so the case where order can go wrong
    rows = dataset.hf_dataset["train"]
    assert len(rows) > dataset.batch_size  # several batches, so an order to get wrong

    result = evaluate_intensity(model, dataset, split="train")

    by_hand = predict_by_hand(model, rows, ["sequence", *FEATURES])
    assert_same_scores(result, score_intensity_predictions(by_hand, dataset, "train"))
    assert result["_parsed_sequence"].map(list).tolist() == rows["_parsed_sequence"]


def test_sequence_only_model(download_path_for_assets):
    # the charge is kept for the masking, but is not a model input
    dataset = build_dataset(
        download_path_for_assets, dataset_columns_to_keep=["precursor_charge_onehot"]
    )
    model = build_model(dataset, use_meta_data=False)

    result = evaluate_intensity(model, dataset, split="val")

    by_hand = predict_by_hand(model, dataset.hf_dataset["val"], ["sequence"])
    assert_same_scores(result, score_intensity_predictions(by_hand, dataset, "val"))


def test_predicts_in_eval_mode_and_restores_the_modes(dataset, model):
    seen = []
    hook = model.register_forward_hook(
        lambda module, args, output: seen.append(
            (module.training, torch.is_grad_enabled())
        )
    )
    model.train()
    model.embedding.eval()  # a submodule the user keeps in evaluation mode
    before = [module.training for module in model.modules()]
    try:
        evaluate_intensity(model, dataset, split="val")
        after = [module.training for module in model.modules()]
    finally:
        hook.remove()
        model.eval()

    assert set(seen) == {(False, False)}
    assert after == before


def test_rejects_an_object_that_is_no_model(dataset):
    with pytest.raises(TypeError, match="score_intensity_predictions"):
        evaluate_intensity(lambda inputs: inputs, dataset, split="val")
