"""
Check that fine-tuning agrees between the TensorFlow and the PyTorch backend.

Fine-tuning exists on both backends since dlomix 0.4.3 (on PyTorch: experimental).
This script is its acceptance check, next to ``check_backend_parity.py``, whose
helpers it reuses (the data splits, the Keras-to-PyTorch weight transfer, one NumPy
spectral angle). As there, each backend runs in its own subprocess, because dlomix
fixes the backend at import time.

One small base model is trained on TensorFlow on data **without** a chosen token,
and its weights are copied into the PyTorch model, so both backends fine-tune the
same pretrained model. The fine-tuning data is the same data with that token
written into the sequences, so the vocabulary expansion has exactly one new token.

Six comparisons, the plan's table:

1. expansion     The expanded embedding per strategy (``random`` with seed 42,
                 ``mean``, ``unmodified``): equal to 1e-6.
2. best-fit      The token the search picks, and every candidate's score: the same
                 token, scores within 1e-4.
3. starting      The validation loss of the starting (adapted, untrained) model:
                 within 1e-4.
4. new_tokens    Every tensor but the new token's embedding row, before and after
                 fine-tuning with ``trainable="new_tokens"``: exactly equal, on
                 each backend.
5. training      The median spectral angle on the test split after fine-tuning
                 (``all`` and ``new_tokens``, several runs each): the gap between
                 the backends must be within the spread of the runs of each
                 backend, the rule ``check_backend_parity.py`` uses for training.
6. kept_model    With a learning rate of 0 no epoch improves on the starting model,
                 so the pipeline must keep it: ``"starting"`` on both.

Usage, from the repository root:

    python scripts/check_finetune_parity.py                  # all comparisons
    python scripts/check_finetune_parity.py --checks expansion best-fit starting
    python scripts/check_finetune_parity.py --repeats 3 --epochs 10

On macOS, hide the GPU from TensorFlow (as ``check_backend_parity.py`` does): the
standard Keras GRU kernel is much slower on an Apple GPU than on the CPU, and the
fused Metal kernel computes a different function (``dlomix.layers.gru_kernel``).

Results (report, JSON, arrays) are written to ``--output-dir``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_backend_parity import (  # noqa: E402
    keras_weights,
    load_keras_weights_into_torch,
    model_kwargs,
    prepare_splits,
    spectral_angle,
)

CHECKS = ("expansion", "best-fit", "starting", "new_tokens", "training", "kept_model")
STRATEGIES = ("random", "mean", "unmodified")
EXPANSION_SEED = 42


# ---------------------------------------------------------------------------
# Shared helpers (no backend imports)
# ---------------------------------------------------------------------------


def finetuning_splits(cfg, out_dir: Path) -> dict:
    """Rewrite the splits with ``cfg['new_token']`` in place of its residue.

    The base model never sees the token, the fine-tuning data has it in every
    sequence that carries the residue, and the observed intensities are the
    measured ones throughout. That the token's spectra are really its residue's
    does not matter here: both backends get the same data and must agree.
    """
    import pandas as pd

    paths = {s: out_dir / f"finetune_{s}.parquet" for s in ("train", "val", "test")}
    if all(p.exists() for p in paths.values()):
        print(f"Reusing the fine-tuning splits in {out_dir}")
        return {s: str(p) for s, p in paths.items()}

    residue, token = cfg["new_token_residue"], cfg["new_token"]
    for split, path in paths.items():
        frame = pd.read_parquet(cfg["splits"][split])
        sequences = frame[cfg["sequence_column"]].astype(str)
        carries = sequences.str.contains(residue, regex=False)
        # one occurrence per sequence, so the encoded length stays within max_seq_len
        frame[cfg["sequence_column"]] = sequences.str.replace(
            residue, token, n=1, regex=False
        )
        frame = frame[carries].reset_index(drop=True)
        frame.to_parquet(path)
        print(f"  finetune {split}: {len(frame)} spectra with {token} -> {path}")
    return {s: str(p) for s, p in paths.items()}


def load(out_dir: Path, name: str):
    return json.loads((out_dir / name).read_text())


def dump(out_dir: Path, name: str, payload) -> None:
    (out_dir / name).write_text(json.dumps(payload, indent=1, default=float))


# ---------------------------------------------------------------------------
# Worker side: runs inside a subprocess with DLOMIX_BACKEND set
# ---------------------------------------------------------------------------


def base_dataset(cfg, dataset_type):
    """The base model's data: the original splits, without the new token."""
    from dlomix.data import FragmentIonIntensityDataset

    return FragmentIonIntensityDataset(
        data_format="parquet",
        data_source=cfg["splits"]["train"],
        val_data_source=cfg["splits"]["val"],
        sequence_column=cfg["sequence_column"],
        label_column=cfg["label_column"],
        model_features=[cfg["charge_column"], cfg["ce_column"]],
        max_seq_len=cfg["max_seq_len"],
        batch_size=cfg["batch_size"],
        with_termini=cfg["with_termini"],
        shuffle=True,
        dataset_type=dataset_type,
        num_proc=None,
    )


def finetune_dataset(cfg, dataset_type, alphabet):
    from dlomix.data import FragmentIonIntensityDataset

    return FragmentIonIntensityDataset(
        data_format="parquet",
        data_source=cfg["finetune_splits"]["train"],
        val_data_source=cfg["finetune_splits"]["val"],
        test_data_source=cfg["finetune_splits"]["test"],
        sequence_column=cfg["sequence_column"],
        label_column=cfg["label_column"],
        model_features=[cfg["charge_column"], cfg["ce_column"]],
        max_seq_len=cfg["max_seq_len"],
        batch_size=cfg["batch_size"],
        with_termini=cfg["with_termini"],
        alphabet=alphabet,
        shuffle=True,
        dataset_type=dataset_type,
        num_proc=None,
    )


def new_alphabet_of(cfg, base_alphabet):
    from dlomix.data import extend_alphabet

    return extend_alphabet(dict(base_alphabet), [cfg["new_token"]])


def raw_finetuning_rows(cfg, n_rows):
    """The first ``n_rows`` fine-tuning rows, unprocessed.

    The best-fit search reads the sequences itself, so it needs the raw strings; a
    processed dataset has the encoded sequence under the same column name.
    """
    import pandas as pd
    from datasets import Dataset

    frame = pd.read_parquet(cfg["finetune_splits"]["train"]).head(n_rows)
    return Dataset.from_pandas(frame, preserve_index=False)


def best_fit_options(cfg, hf_train):
    return {
        "new_hf_data": hf_train,
        "sequence_column": cfg["sequence_column"],
        "label_column": cfg["label_column"],
        "n_examples_for_eval": cfg["best_fit_examples"],
        "return_fit_info": True,
        "dataset_kwargs": {
            "max_seq_len": cfg["max_seq_len"],
            "with_termini": cfg["with_termini"],
            "model_features": [cfg["charge_column"], cfg["ce_column"]],
            "num_proc": None,
        },
    }


# ------------------------------------------------------------ TensorFlow worker


def worker_tensorflow(cfg, out_dir: Path) -> None:
    import keras
    import tensorflow as tf

    if sys.platform == "darwin":
        # as in check_backend_parity.py: on an Apple GPU, Keras GRUs either use
        # tensorflow-metal's fused kernel, which computes a different function, or
        # the standard kernel, which trains ~8x slower there than on the CPU
        tf.config.set_visible_devices([], "GPU")  # before TensorFlow uses a GPU

    from dlomix.losses import masked_spectral_distance
    from dlomix.models import PrositIntensityPredictor, adapt_pretrained_model
    from dlomix.pipelines.finetune import FineTunePipeline

    base = base_dataset(cfg, "tf")
    base_alphabet = dict(base.extended_alphabet)
    assert cfg["new_token"] not in base_alphabet, "the base model must not know it"
    dump(out_dir, "base_alphabet.json", base_alphabet)

    model = PrositIntensityPredictor(**model_kwargs(cfg, base_alphabet))
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=cfg["learning_rate"]),
        loss=masked_spectral_distance,
    )
    print(f"training the base model for {cfg['base_epochs']} epochs", flush=True)
    model.fit(
        base.tensor_train_data,
        validation_data=base.tensor_val_data,
        epochs=cfg["base_epochs"],
        verbose=2,
    )
    # the base model both backends start from
    np.savez(out_dir / "base_weights.npz", **keras_weights(model))

    alphabet = new_alphabet_of(cfg, base_alphabet)
    data = finetune_dataset(cfg, "tf", alphabet)
    np.save(
        out_dir / "test_labels.npy",
        np.asarray(data.hf_dataset["test"][cfg["label_column"]], dtype=np.float32),
    )

    run_checks(
        cfg,
        out_dir,
        backend="tensorflow",
        model=model,
        data=data,
        alphabet=alphabet,
        base_alphabet=base_alphabet,
        adapt=adapt_pretrained_model,
        pipeline_of=lambda m: FineTunePipeline.from_dataset_and_model(
            data, m, epochs=cfg["epochs"], new_tokens=[cfg["new_token"]]
        ),
        tensors=lambda m: {w.path: np.asarray(w) for w in m.weights},
        predict=lambda m: np.asarray(m.predict(inputs_only(data, "tf"), verbose=0)),
        zero_optimizer=lambda m: tf.keras.optimizers.SGD(learning_rate=0.0),
        fresh_optimizer=lambda m: tf.keras.optimizers.Adam(
            learning_rate=cfg["learning_rate"]
        ),
    )


# --------------------------------------------------------------- PyTorch worker


def worker_pytorch(cfg, out_dir: Path) -> None:
    import torch

    from dlomix.models import PrositIntensityPredictor, adapt_pretrained_model
    from dlomix.pipelines.finetune import FineTunePipeline

    base_alphabet = load(out_dir, "base_alphabet.json")
    base = base_dataset(cfg, "pt")
    assert dict(base.extended_alphabet) == base_alphabet, "the backends disagree"

    model = PrositIntensityPredictor(**model_kwargs(cfg, base_alphabet))
    batch = next(iter(base.tensor_train_data))
    inputs = {
        key: batch[key]
        for key in (cfg["sequence_column"], cfg["charge_column"], cfg["ce_column"])
    }
    model(inputs)  # the lazy layers, before the weights are loaded
    weights = dict(np.load(out_dir / "base_weights.npz"))
    load_keras_weights_into_torch(model, weights)
    model.eval()

    alphabet = new_alphabet_of(cfg, base_alphabet)
    data = finetune_dataset(cfg, "pt", alphabet)

    run_checks(
        cfg,
        out_dir,
        backend="pytorch",
        model=model,
        data=data,
        alphabet=alphabet,
        base_alphabet=base_alphabet,
        adapt=adapt_pretrained_model,
        pipeline_of=lambda m: FineTunePipeline.from_dataset_and_model(
            data, m, epochs=cfg["epochs"], new_tokens=[cfg["new_token"]]
        ),
        # .copy(): a CPU tensor's numpy() shares its memory, so without it the
        # "before" arrays would follow the parameters and nothing would ever differ
        tensors=lambda m: {
            key: value.detach().cpu().numpy().copy()
            for key, value in m.state_dict().items()
        },
        predict=lambda m: predict_torch(m, data, cfg),
        zero_optimizer=lambda m: torch.optim.SGD(m.parameters(), lr=0.0),
        fresh_optimizer=lambda m: torch.optim.Adam(
            m.parameters(), lr=cfg["learning_rate"], eps=1e-7
        ),
    )


def inputs_only(data, dataset_type):
    """The test split as inputs without labels, in the split's order."""
    from dlomix.data.tensor_conversion import to_tf_tensor_dataset, to_torch_dataloader

    to_inputs = to_tf_tensor_dataset if dataset_type == "tf" else to_torch_dataloader
    return to_inputs(
        data.hf_dataset["test"],
        input_columns=data._get_input_tensor_column_names(),
        batch_size=data.batch_size,
    )


def predict_torch(model, data, cfg):
    import torch

    columns = data._get_input_tensor_column_names()
    model.eval()
    outputs = []
    with torch.no_grad():
        for batch in inputs_only(data, "pt"):
            outputs.append(model({c: batch[c] for c in columns}).cpu().numpy())
    return np.concatenate(outputs, axis=0)


# ------------------------------------------- the comparisons, once per backend


def run_checks(
    cfg,
    out_dir,
    backend,
    model,
    data,
    alphabet,
    base_alphabet,
    adapt,
    pipeline_of,
    tensors,
    predict,
    zero_optimizer,
    fresh_optimizer,
):
    """Write this backend's answers for every requested comparison."""
    from dlomix.losses import masked_spectral_distance

    checks = cfg["checks"]
    new_index = alphabet[cfg["new_token"]]

    def adapted(strategy, **kwargs):
        return adapt(
            model,
            alphabet,
            old_alphabet=base_alphabet,
            initialization_strategy=strategy,
            **kwargs,
        )

    def embedding_of(adapted_model):
        values = tensors(adapted_model)
        return values[embedding_key(values)]

    if "expansion" in checks:
        rows = {}
        for strategy in STRATEGIES:
            seed = EXPANSION_SEED if strategy == "random" else None
            rows[strategy] = embedding_of(adapted(strategy, random_seed=seed))
        np.savez(out_dir / f"expansion_{backend}.npz", **rows)
        print(f"expansion: {len(rows)} strategies", flush=True)

    if "best-fit" in checks:
        _, fit_info = adapted(
            "best-fit",
            random_seed=EXPANSION_SEED,
            best_fit_kwargs=best_fit_options(
                cfg, raw_finetuning_rows(cfg, cfg["best_fit_examples"])
            ),
        )
        info = fit_info[cfg["new_token"]]
        dump(
            out_dir,
            f"best_fit_{backend}.json",
            {
                "old_token": info["old_token"],
                "scores": info["scores"],
                "n_searched": info["n_searched"],
                "examples": info["examples"],
            },
        )
        print(f"best-fit: picked {info['old_token']!r}", flush=True)

    if "starting" in checks:
        pipeline = pipeline_of(adapted("mean"))
        dump(
            out_dir,
            f"starting_{backend}.json",
            {
                "val_loss": starting_val_loss(
                    pipeline, masked_spectral_distance, backend
                )
            },
        )
        print("starting: validation loss written", flush=True)

    if "kept_model" in checks:
        pipeline = pipeline_of(adapted("mean"))
        before = tensors(pipeline.model)
        history = pipeline.finetune(optimizer=zero_optimizer(pipeline.model))
        after = tensors(pipeline.model)
        dump(
            out_dir,
            f"kept_model_{backend}.json",
            {
                "kept_model": history.kept_model,
                "weights_unchanged": all(
                    np.array_equal(before[k], after[k]) for k in before
                ),
                "epochs": len(history.history["val_loss"]),
            },
        )
        print(f"kept_model: {history.kept_model}", flush=True)

    if "new_tokens" in checks or "training" in checks:
        modes = ["all", "new_tokens"] if "training" in checks else ["new_tokens"]
        for mode in modes:
            for run in range(cfg["repeats"] if "training" in checks else 1):
                start = time.time()
                # a fresh random expansion per run, so the runs differ within a
                # backend and the gap can be judged against that spread
                pipeline = pipeline_of(adapted("random"))
                before = tensors(pipeline.model)
                history = pipeline.finetune(
                    trainable=mode,
                    optimizer=fresh_optimizer(pipeline.model),
                    keep_starting_model=False,
                )
                after = tensors(pipeline.model)

                if mode == "new_tokens" and run == 0:
                    dump(
                        out_dir,
                        f"new_tokens_{backend}.json",
                        unchanged_but_the_new_rows(before, after, new_index, backend),
                    )
                if "training" in checks:
                    np.save(
                        out_dir / f"predictions_{backend}_{mode}_run{run}.npy",
                        predict(pipeline.model),
                    )
                    dump(
                        out_dir,
                        f"run_{backend}_{mode}_run{run}.json",
                        {
                            "history": history.history,
                            "seconds": round(time.time() - start, 1),
                        },
                    )
                print(
                    f"{mode} run {run}: val_loss "
                    f"{history.history['val_loss'][-1]:.4f}",
                    flush=True,
                )


def starting_val_loss(pipeline, loss_fn, backend):
    if backend == "pytorch":
        from dlomix.pipelines._torch_training import validation_loss

        return float(validation_loss(pipeline.model, pipeline.dataset, loss_fn))

    pipeline.model.compile(optimizer="adam", loss=loss_fn)
    return float(
        pipeline.model.evaluate(
            pipeline.dataset.tensor_val_data, verbose=0, return_dict=True
        )["loss"]
    )


def embedding_key(tensors: dict) -> str:
    """The key of the token embedding: ``embedding.weight`` on PyTorch, a Keras
    variable path ending in ``embeddings`` on TensorFlow."""
    keys = [
        key
        for key in tensors
        if key == "embedding.weight"
        or (key.endswith("embeddings") and "instrument" not in key)
    ]
    if len(keys) != 1:
        raise RuntimeError(f"expected one token embedding, found {keys}")
    return keys[0]


def unchanged_but_the_new_rows(before, after, new_index, backend):
    """Which tensors changed, and which embedding rows, after ``new_tokens``."""
    key = embedding_key(before)
    other_changed = sorted(
        other
        for other in before
        if other != key and not np.array_equal(before[other], after[other])
    )
    rows_changed = sorted(
        int(row) for row in np.where(~np.all(before[key] == after[key], axis=1))[0]
    )
    return {
        "other_tensors_changed": other_changed,
        "embedding_rows_changed": rows_changed,
        "only_the_new_row_changed": not other_changed and rows_changed == [new_index],
        "new_row_changed": rows_changed == [new_index],
    }


# ---------------------------------------------------------------------------
# Orchestration and report (parent process)
# ---------------------------------------------------------------------------


def run_worker(worker: str, cfg: dict, out_dir: Path) -> None:
    cfg_path = out_dir / "config.json"
    cfg_path.write_text(json.dumps(cfg, indent=1))
    env = {**os.environ, "DLOMIX_BACKEND": worker, "PYTHONUNBUFFERED": "1"}
    print(f"\n=== {worker} worker ===", flush=True)
    log_path = out_dir / f"worker_{worker}.log"
    with open(log_path, "w") as log:
        process = subprocess.Popen(
            [sys.executable, __file__, "--worker", worker, "--config", str(cfg_path)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for line in process.stdout:
            log.write(line)
            log.flush()
            if (
                line.startswith(
                    (
                        "expansion",
                        "best-fit",
                        "starting",
                        "kept_model",
                        "all",
                        "new_tokens",
                        "training",
                        "epoch",
                    )
                )
                or "val_loss" in line
            ):
                print(f"  [{worker}] {line.rstrip()}", flush=True)
        if process.wait() != 0:
            sys.exit(f"The {worker} worker failed; see {log_path}")


def compare_expansion(out_dir: Path, tolerance: float) -> dict:
    tf_rows = dict(np.load(out_dir / "expansion_tensorflow.npz"))
    pt_rows = dict(np.load(out_dir / "expansion_pytorch.npz"))
    per_strategy = {}
    for strategy in STRATEGIES:
        difference = np.abs(tf_rows[strategy] - pt_rows[strategy]).max()
        per_strategy[strategy] = {
            "max_abs_difference": float(difference),
            "passed": bool(difference <= tolerance),
        }
    return {
        "passed": all(s["passed"] for s in per_strategy.values()),
        "tolerance": tolerance,
        "strategies": per_strategy,
    }


def compare_best_fit(out_dir: Path, tolerance: float) -> dict:
    tf_info = load(out_dir, "best_fit_tensorflow.json")
    pt_info = load(out_dir, "best_fit_pytorch.json")
    candidates = sorted(set(tf_info["scores"]) | set(pt_info["scores"]))
    differences = {
        candidate: abs(tf_info["scores"][candidate] - pt_info["scores"][candidate])
        for candidate in candidates
        if candidate in tf_info["scores"] and candidate in pt_info["scores"]
    }
    worst = max(differences.values(), default=float("inf"))
    same_token = tf_info["old_token"] == pt_info["old_token"]
    return {
        "passed": bool(same_token and worst <= tolerance),
        "tolerance": tolerance,
        "same_token": same_token,
        "tensorflow_token": tf_info["old_token"],
        "pytorch_token": pt_info["old_token"],
        "max_score_difference": float(worst),
        "candidates_compared": len(differences),
        "n_searched": [tf_info["n_searched"], pt_info["n_searched"]],
    }


def compare_starting(out_dir: Path, tolerance: float) -> dict:
    tf_loss = load(out_dir, "starting_tensorflow.json")["val_loss"]
    pt_loss = load(out_dir, "starting_pytorch.json")["val_loss"]
    return {
        "passed": bool(abs(tf_loss - pt_loss) <= tolerance),
        "tolerance": tolerance,
        "tensorflow": tf_loss,
        "pytorch": pt_loss,
        "difference": abs(tf_loss - pt_loss),
    }


def compare_new_tokens(out_dir: Path) -> dict:
    per_backend = {
        backend: load(out_dir, f"new_tokens_{backend}.json")
        for backend in ("tensorflow", "pytorch")
    }
    return {
        "passed": all(b["only_the_new_row_changed"] for b in per_backend.values()),
        **per_backend,
    }


def compare_kept_model(out_dir: Path) -> dict:
    per_backend = {
        backend: load(out_dir, f"kept_model_{backend}.json")
        for backend in ("tensorflow", "pytorch")
    }
    return {
        "passed": all(
            b["kept_model"] == "starting" and b["weights_unchanged"]
            for b in per_backend.values()
        ),
        **per_backend,
    }


def compare_training(out_dir: Path, cfg: dict) -> dict:
    """The spread rule of check_backend_parity.py, per trainable mode."""
    labels = np.load(out_dir / "test_labels.npy")
    per_mode = {}
    for mode in ("all", "new_tokens"):
        medians = {}
        for backend in ("tensorflow", "pytorch"):
            values = []
            for run in range(cfg["repeats"]):
                predictions = np.load(
                    out_dir / f"predictions_{backend}_{mode}_run{run}.npy"
                )
                values.append(float(np.median(spectral_angle(labels, predictions))))
            medians[backend] = values
        means = {b: float(np.mean(v)) for b, v in medians.items()}
        sds = {
            b: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
            for b, v in medians.items()
        }
        gap = abs(means["tensorflow"] - means["pytorch"])
        allowed = max(cfg["sa_tolerance"], 2 * max(sds.values()))
        per_mode[mode] = {
            "passed": bool(gap <= allowed),
            "median_sa": medians,
            "median_sa_mean": means,
            "run_to_run_sd": sds,
            "gap": gap,
            "allowed_gap": allowed,
        }
    return {"passed": all(m["passed"] for m in per_mode.values()), "modes": per_mode}


def print_report(results: dict, cfg: dict) -> None:
    print("\n" + "=" * 72)
    print("Fine-tuning parity: TensorFlow vs PyTorch")
    print("=" * 72)
    print(
        f"base model: {cfg['base_epochs']} epochs; fine-tuning: {cfg['epochs']} "
        f"epochs, {cfg['repeats']} runs per mode; new token {cfg['new_token']!r}"
    )
    for name, result in results.items():
        verdict = "PASS" if result.get("passed") else "FAIL"
        print(f"\n[{verdict}] {name}")
        if name == "expansion":
            for strategy, values in result["strategies"].items():
                print(
                    f"    {strategy:<12} max |difference| "
                    f"{values['max_abs_difference']:.2e}"
                )
        elif name == "best-fit":
            print(
                f"    token: {result['tensorflow_token']!r} (TF) vs "
                f"{result['pytorch_token']!r} (PT); worst score difference "
                f"{result['max_score_difference']:.2e} over "
                f"{result['candidates_compared']} candidates"
            )
        elif name == "starting":
            print(
                f"    val_loss {result['tensorflow']:.6f} (TF) vs "
                f"{result['pytorch']:.6f} (PT); difference "
                f"{result['difference']:.2e}"
            )
        elif name == "new_tokens":
            for backend in ("tensorflow", "pytorch"):
                values = result[backend]
                print(
                    f"    {backend:<11} rows changed "
                    f"{values['embedding_rows_changed']}, other tensors changed "
                    f"{len(values['other_tensors_changed'])}"
                )
        elif name == "kept_model":
            for backend in ("tensorflow", "pytorch"):
                print(
                    f"    {backend:<11} kept_model="
                    f"{result[backend]['kept_model']!r}, weights unchanged: "
                    f"{result[backend]['weights_unchanged']}"
                )
        elif name == "training":
            for mode, values in result["modes"].items():
                print(
                    f"    {mode:<11} median SA "
                    f"{values['median_sa_mean']['tensorflow']:.4f} (TF) vs "
                    f"{values['median_sa_mean']['pytorch']:.4f} (PT); gap "
                    f"{values['gap']:.4f}, allowed {values['allowed_gap']:.4f}"
                )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checks", nargs="+", default=list(CHECKS), choices=CHECKS)
    parser.add_argument(
        "--data", default="example_dataset/intensity/intensity_data.parquet"
    )
    parser.add_argument("--sequence-column", default="sequence")
    parser.add_argument("--label-column", default="intensities")
    parser.add_argument("--charge-column", default="precursor_charge_onehot")
    parser.add_argument("--ce-column", default="collision_energy_aligned_normed")
    parser.add_argument("--max-seq-len", type=int, default=30)
    parser.add_argument("--with-termini", action="store_true")
    parser.add_argument(
        "--new-token",
        default="C[UNIMOD:4]",
        help="The token the fine-tuning data gains and the base model does not know.",
    )
    parser.add_argument(
        "--new-token-residue",
        default="C",
        help="The residue it is written in place of (its unmodified token).",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--resplit", action="store_true")
    parser.add_argument(
        "--base-epochs", type=int, default=15, help="Epochs of the base model."
    )
    parser.add_argument(
        "--epochs", type=int, default=5, help="Epochs of each fine-tuning run."
    )
    parser.add_argument(
        "--repeats", type=int, default=3, help="Fine-tuning runs per mode and backend."
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--best-fit-examples", type=int, default=64)
    parser.add_argument("--expansion-tolerance", type=float, default=1e-6)
    parser.add_argument("--best-fit-tolerance", type=float, default=1e-4)
    parser.add_argument("--starting-tolerance", type=float, default=1e-4)
    parser.add_argument("--sa-tolerance", type=float, default=0.01)
    parser.add_argument("--output-dir", default="run_scripts/output/finetune_parity")
    parser.add_argument(
        "--worker", choices=["tensorflow", "pytorch"], help=argparse.SUPPRESS
    )
    parser.add_argument("--config", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        cfg = json.loads(Path(args.config).read_text())
        out_dir = Path(cfg["output_dir"])
        {"tensorflow": worker_tensorflow, "pytorch": worker_pytorch}[args.worker](
            cfg, out_dir
        )
        return

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {k: v for k, v in vars(args).items() if k not in ("worker", "config")}
    cfg["splits"] = prepare_splits(args)
    cfg["finetune_splits"] = finetuning_splits(cfg, out_dir)

    # TensorFlow first: it trains the base model both backends start from
    run_worker("tensorflow", cfg, out_dir)
    run_worker("pytorch", cfg, out_dir)

    results = {}
    if "expansion" in args.checks:
        results["expansion"] = compare_expansion(out_dir, args.expansion_tolerance)
    if "best-fit" in args.checks:
        results["best-fit"] = compare_best_fit(out_dir, args.best_fit_tolerance)
    if "starting" in args.checks:
        results["starting"] = compare_starting(out_dir, args.starting_tolerance)
    if "new_tokens" in args.checks or "training" in args.checks:
        results["new_tokens"] = compare_new_tokens(out_dir)
    if "training" in args.checks:
        results["training"] = compare_training(out_dir, cfg)
    if "kept_model" in args.checks:
        results["kept_model"] = compare_kept_model(out_dir)

    print_report(results, cfg)
    (out_dir / "finetune_parity_report.json").write_text(
        json.dumps(results, indent=1, default=str)
    )
    print(f"\nFull results in {out_dir}")
    sys.exit(0 if all(r["passed"] for r in results.values()) else 1)


if __name__ == "__main__":
    main()
