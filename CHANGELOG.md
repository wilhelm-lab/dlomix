# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.3] - 2026-12-23

### Added
- **Fine-tuning on PyTorch, experimental.** `FineTunePipeline.from_pretrained`,
  `finetune`, `to_inference_pipeline` and `save` now work on the PyTorch backend, with
  the signatures and the return values they have on TensorFlow. New in 0.4.3 on the
  PyTorch backend, experimental: tested for the Prosit intensity model. It brings
  - `adapt_pretrained_model` for PyTorch models (`dlomix.models`): the vocabulary
    expansion with all four initialization strategies (`"random"`, `"mean"`,
    `"unmodified"`, `"best-fit"`). The rows come from the same NumPy code as on
    TensorFlow, so `"random"` with one seed, `"mean"` and `"unmodified"` produce the
    same embeddings on both backends, and the best-fit search picks from the same
    spectra. The adapted model keeps every pretrained tensor but the embedding, is on
    the pretrained model's device and in `eval()` mode.
  - the three `trainable` modes (`"all"`, `"embedding"`, `"new_tokens"`). As on
    TensorFlow, `"new_tokens"` leaves every other weight and every other embedding row
    exactly as it was, so predictions for peptides without the new tokens do not
    change; on PyTorch the rows are put back after every optimizer step, which holds
    for any optimizer, weight decay and momentum included.
  - the rule that the starting model is kept when the model training returns is not
    better than it on the validation data (the `keep_starting_model` rule of 0.4.2),
    with the same `starting_val_loss` and `kept_model` on the returned history.
  - a plain training loop (private): `torch.optim.Adam` with Keras' epsilon (1e-7) by
    default, the spectrum-weighted mean loss per epoch as Keras reports it, and no new
    dependency. "Training: user-written training loop" therefore still describes the
    public PyTorch story.
  - `save` writes the model as a directory (`model_config.json` +
    `model.safetensors`, which load without pickle), with the `FileExistsError` rule
    of the TensorFlow path and no suffix appended.
- **`EarlyStopping` for PyTorch** (`dlomix.callbacks`), with the argument names,
  defaults and rule of `keras.callbacks.EarlyStopping`: an epoch improves when it
  beats the best by more than `min_delta`, the first epoch never stops training, and
  `restore_best_weights` restores the best epoch whether training stopped early or ran
  out of epochs. It exposes `best` and `best_epoch`. PyTorch has none of its own, so
  unlike `CyclicLR` this is a restatement; both it and the Keras class are tested
  against one restatement of the rule (`tests/early_stopping_reference.py`), as the
  two cyclic schedules are. A lower value is better, as for a loss: there is no `mode`
  argument.

### Changed
- **`FineTunePipeline.setup()` stays TensorFlow-only**, and on PyTorch raises
  `NotImplementedError` pointing to `from_pretrained`. Its
  `base_model_weights_filepath` names a single `model.keras` file, while a PyTorch
  bundle is a directory; rather than give one public argument a different meaning per
  backend, each backend keeps the entry point native to it. `load_and_adapt_pretrained_model`
  and `download_remote_model_weights`, which take such a path, stay TensorFlow-only for
  the same reason.
- The backend-neutral part of the vocabulary expansion moved, unchanged, from
  `models/model_utils.py` (which imports TensorFlow) into the new private
  `models/_vocabulary.py`, so that both backends run one implementation. No public name
  moved, and the TensorFlow rows and best-fit scores are unchanged, which a golden test
  pins against the released 0.4.2.

## [0.4.2] - 2026-12-23

### Added
- **`initialization_strategy="unmodified"` for the vocabulary expansion.** A fourth way
  to initialize the embeddings of new tokens, next to `"random"`, `"mean"` and
  `"best-fit"`, in `expand_embedding_vocabulary`, `adapt_pretrained_model`,
  `load_and_adapt_pretrained_model` and `FineTunePipeline`. Every new token starts from
  the embedding of its unmodified residue or terminus (`R[UNIMOD:7]` → `R`,
  `[UNIMOD:1]-` → `[]-`, `-[UNIMOD:2]` → `-[]`), so before any training the expanded
  model predicts for a peptide with new tokens what the pretrained model predicts for
  the same peptide with each new token read as its unmodified token. A new token whose
  unmodified token the pretrained alphabet does not have keeps the mean row, with a
  warning that names it. `random_seed` has no effect on this strategy. It is a baseline
  to compare the other strategies against, not a recommended default.
- **`dlomix.reports.evaluate_intensity` on PyTorch.** It predicts and scores a split for
  a PyTorch model in one call, with the signature and the returned frame it has for a
  Keras model; it previously raised `TypeError`. The model predicts on the device it is
  on, in evaluation mode, and is left in the mode it was in.
- **`CyclicLR` on PyTorch.** `from dlomix.callbacks import CyclicLR` is now the same
  line on both backends: on PyTorch it takes the Keras callback's argument names and
  defaults (`base_lr`, `max_lr`, `step_size`, `mode`, `gamma`, `scale_fn`,
  `scale_mode`) and its `scheduler(optimizer)` method returns a
  `torch.optim.lr_scheduler.CyclicLR` for a training loop of your own, to be stepped
  once per batch. PyTorch implements the schedule itself and computes the same
  learning rates, so this is a wrapper, not a second implementation: both backends'
  tests assert against one NumPy restatement of the Keras `clr()`, batch for batch.
  Only the learning rate is cycled, as in Keras (`cycle_momentum=False`).
- **`subfolder=` for loading from and saving to the Hugging Face Hub**, so that one
  repository can hold several bundles, one per folder, as `transformers` and
  `diffusers` do. `InferencePipeline.push_to_hub(..., subfolder=...)` uploads into the
  folder and deletes stale files **only inside it**: files outside it, the
  repository's root `README.md` included, are never changed or deleted, and the
  folder gets its own model card showing the one-call load.
  `InferencePipeline.from_pretrained(..., subfolder=...)` downloads only that folder,
  and names the repository, revision and folder when it holds no bundle.
  `FineTunePipeline.from_pretrained` and `download_remote_model_weights` pass it on;
  in `FineTunePipeline.from_pretrained` it raises `ValueError` with a local path or a
  pipeline as `base`. The folder must be a relative path without `..`, backslashes or
  wildcards. The new argument comes last in each signature, so no positional call
  changes. Without `subfolder` nothing changes: a push still mirrors the whole
  repository to one bundle.

### Fixed
- **`masked_spectral_distance` scored a diverged model as a perfect match on
  TensorFlow.** The clip that keeps float32 rounding error inside `arccos`' domain
  returns the upper bound for `NaN` on TensorFlow, and `arccos(1)` is 0: a model whose
  predictions had become `NaN` reported the *best possible* loss, so `EarlyStopping`
  could treat a diverged epoch as the best one, and `FineTunePipeline.finetune` could
  keep it. The PyTorch backend reported `NaN` for the same input, so the two backends
  disagreed. `NaN` is now kept rather than clipped, and both backends report `NaN`.
  Finite inputs are unaffected, a perfect match is still exactly 0, and rounding error
  is still clipped.
- **`FineTunePipeline.finetune` compared the wrong model with the starting one.**
  With `keep_starting_model=True` the starting validation loss was compared with the
  *lowest* loss in the history, but training does not necessarily return that epoch:
  without `restore_best_weights` it returns the last epoch, and
  `EarlyStopping(min_delta > 0)` restores the last epoch that beat the best by
  `min_delta`, which can be a different epoch. The model training returns is now
  evaluated once more on the validation data, and the starting weights are restored
  when that model is not better than the one fine-tuning started from. **Behaviour
  change:** a run without `restore_best_weights` whose last epoch is worse than the
  start, but whose best epoch was better, now returns the starting model and reports
  `kept_model == "starting"`; it previously returned the last epoch. The PyTorch path
  will use the same rule.
- **The best-fit search builds its datasets in one process.** `initialization_strategy="best-fit"`
  builds a throwaway `FragmentIonIntensityDataset` per candidate token, in a process
  that has usually just trained a model. With a `num_proc` other than `None` in
  `best_fit_kwargs["dataset_kwargs"]`, Hugging Face forked that process and the forked
  TensorFlow runtime hung or crashed, so a search after a `fit` in the same process
  failed. These datasets are now always built in the calling process; `num_proc` is
  ignored for them and documented as such. The scores and the picks are unchanged.
- `timedelta` and `TimeDeltaMetric` returned the **largest** absolute error instead of
  the smallest when `n * percentage < 1` (for example `percentage=0.05` on a batch of
  fewer than 20 values): the percentile index was -1, which wraps to the last element.
  It is now clamped to the first element. Results at the default `percentage=0.95` are
  unchanged for every batch size. Thanks to @chenyangsu (#113).

## [0.4.1] - 2026-11-30

### Security
- **PyTorch bundles are stored as safetensors plus a JSON config.**
  `InferencePipeline.save` (and `push_to_hub`) on the PyTorch backend wrote the whole
  model pickled to `model.pt`, and `load` / `from_pretrained` unpickled it, which runs
  any code the file contains: loading a public dlomix PyTorch repo from the Hub ran
  code from that repo. A bundle now holds `model.safetensors` (the weights, tensors
  only) and `model_config.json` (the model's class name and `get_config()`). Loading
  rebuilds only the six dlomix PyTorch models (or a class you register with
  `dlomix.models.register_torch_model`), loads the weights strictly onto the CPU, and
  unpickles nothing. The six PyTorch models gain `get_config` / `from_config`. The
  pipeline metadata records `"format_version": 2`. TensorFlow bundles (`model.keras`,
  loaded in Keras' safe mode) are unchanged.
- **Loading a `model.pt` bundle requires `allow_pickle=True`.** `InferencePipeline.load`
  and `from_pretrained` take `allow_pickle=False`; a bundle saved by dlomix 0.4.0 or
  earlier raises `ValueError` unless it is set, and then loads with a warning. Set it
  only for bundles you trust. Convert a trusted bundle once:

  ```python
  from dlomix.pipelines import InferencePipeline

  InferencePipeline.load("old_bundle", allow_pickle=True).save("new_bundle")
  ```
- **Re-push PyTorch repos on the Hub**: load each one as above and call `push_to_hub`
  again, which replaces `model.pt` with the new files. Until then, users of dlomix
  0.4.1 cannot load them without `allow_pickle=True`.

### Dependencies
- `safetensors>=0.4.3` in the `torch` / `pytorch` extras.

### Documentation
- `SECURITY.md`: report vulnerabilities privately, through GitHub's private vulnerability
  reporting. The docs say to load pipelines only from trusted sources and to pin a Hub
  repo's `revision`, and explain how to recognise a pre-0.4.1 PyTorch repo.


### Behaviour changes
- **Dropout is now applied during `fit`** (TensorFlow/Keras backend). The `call` of
  `PrositIntensityPredictor`, `PrositRetentionTimePredictor`, `ChargeStatePredictor`,
  `RetentionTimePredictor` and `DetectabilityModel` did not declare `training`, and
  Keras 3 passes `training=True` only to a `call` that declares it, so these models
  trained in inference mode: every `Dropout` layer was off, without error or warning.
  Training results change for every model trained with a dropout rate above 0
  (`dropout_rate`, `latent_dropout_rate`); the defaults are above 0. To reproduce
  results obtained with 0.3.1 or earlier, set the dropout rates to 0. Inference
  (`predict`, `evaluate`, saved models) is unchanged.
- **Training batches are reshuffled every epoch** (TensorFlow datasets,
  `tensor_train_data`). With a global seed set (`keras.utils.set_random_seed`), every
  epoch repeated the batch order of the first; now each epoch has a new order, and
  the sequence of orders is reproducible from the seed. Results of seeded training
  runs change. Every row is still visited once per epoch, and validation and test
  data keep the split's row order.
- **`enable_tf_dataset_cache=True` now means "keep the split in memory"**: the
  split's tensor columns are loaded into RAM once and batches are gathered from
  there (in a synthetic benchmark, about 15x the rate of reading from disk), for
  the train, val and test splits. Before, it called `.cache()` after shuffling and
  batching, which replayed the first epoch's batches in every later epoch. The
  splits used must fit in memory; streaming is not supported.
- **`initialization_strategy="mean"` averages residue embeddings only.** The mean
  included the rows of the padding token (`-`) and the unknown token (`X`), which
  carry no residue information. New tokens (and the `"best-fit"` fallback for tokens
  without examples) therefore start from a slightly different embedding than in
  0.3.1. Rows and indices of known tokens are unchanged.
- **Best-fit initialization with several new tokens** scores the candidates for a
  new token on the spectra in which it is the only new token. Before, it used every
  spectrum containing the token, with the other new tokens encoded as the unknown
  token `X`, so candidates were scored on damaged inputs. With fewer than
  `min_examples_for_eval` such spectra (a new `best_fit_kwargs` option, default 20,
  at most `n_examples_for_eval`), spectra that also carry other new tokens are added
  up to `n_examples_for_eval`, with the other new tokens encoded as their
  unmodified residue (`R[UNIMOD:7]` as `R`). Picks can change for datasets with
  several new tokens; with one new token they are the same as in 0.3.1.
- **Best-fit samples its examples**: of more than `n_examples_for_eval` spectra it
  takes a random sample seeded with `random_seed`, instead of the first rows of the
  dataset. Pass `random_seed` for a reproducible pick.
- **`FineTunePipeline.finetune()` keeps the starting model when fine-tuning does not
  improve it.** It evaluates the validation loss before training and, when no epoch
  has a lower one, restores the starting weights (with little data, every epoch can
  be worse, and `EarlyStopping(restore_best_weights=True)` only returns the best
  trained epoch). The returned history says which model was kept (`kept_model`:
  `"starting"` or `"trained"`) and has the `starting_val_loss`. This costs one extra
  pass over the validation data; `keep_starting_model=False` turns it off.

### Added
- `FineTunePipeline.finetune(trainable="all" | "embedding" | "new_tokens")`, also a
  constructor argument and YAML key (default `"all"`, as before). `"embedding"`
  trains only the token embedding; `"new_tokens"` trains only the embedding rows of
  the tokens added by the vocabulary expansion, leaving every other weight,
  including the known tokens' rows, exactly as it was, so predictions for peptides
  without the new tokens do not change. With `from_dataset_and_model`, name the
  tokens with `new_tokens=[...]`. In Keras 3, `model.trainable = False` followed by
  `model.embedding.trainable = True` leaves no trainable weights; the pipeline
  freezes the other layers individually and restores their flags after training.
  The same is available for custom training loops as
  `dlomix.models.model_utils.embedding_only_training(model, rows=None)`.
- `dlomix.reports.evaluate_intensity(model, dataset, split="test")`: predicts a
  split, post-processes the predictions as Prosit does and adds the spectral angle.
  Returns a DataFrame with one row per spectrum, in the order of the split. For
  Keras models. Example in the intensity walkthrough notebook.
- `Model.from_dataset(dataset, **kwargs)` on every model (both backends) builds the
  model with the arguments that must agree with the dataset taken from it; other
  arguments, such as the layer sizes, are passed as keyword arguments, and one that
  contradicts the dataset raises. Taken from the dataset:
  `PrositIntensityPredictor`: `alphabet`, `seq_length`, `with_termini`, the sequence
  column in `input_keys`, and `meta_data_keys` / `use_meta_data` from its
  `model_features`; `PrositRetentionTimePredictor`, `RetentionTimePredictor`,
  `ChargeStatePredictor`: `alphabet` and `seq_length` (the encoded width, with the
  termini); `DeepLCRetentionTimePredictor`: the same and `sequence_input_key`;
  `DetectabilityModel`: the alphabet size and padding token; `Ionmob`: `num_tokens`
  (and `sequence_key` on TensorFlow).
- `dlomix.reports.score_intensity_predictions(predictions, dataset, split="test")`:
  the scoring of `evaluate_intensity` for predictions made elsewhere (an
  `InferencePipeline` on the raw rows, a PyTorch model, another tool), so their
  spectral angles are comparable. `evaluate_intensity` is now predict, then this.
- `dlomix.data.sequence_tokens`, `find_new_tokens` and `extend_alphabet`: the tokens
  of a ProForma sequence as the datasets encode it, the tokens of new data that an
  alphabet (e.g. a pretrained model's) does not have, and the alphabet extended by
  them with every known token at its index. Fine-tuning code needed the private
  `SequenceParsingProcessor._parse_proforma_sequence` for this; the parser is now
  the public `dlomix.data.processing.processors.parse_proforma_sequence`.
- `FineTunePipeline.from_pretrained(base, data)`: a ready pipeline from a pretrained
  inference bundle (object, path or Hub repo id) and Hugging Face data. The bundle's
  preprocessing settings build the dataset, the tokens new to the model are found
  and appended to its vocabulary, and their embeddings are initialized by
  `initialization_strategy`; `new_tokens` and `best_fit_info` are set. It composes
  public steps that remain available one by one: `find_new_tokens`,
  `extend_alphabet`, the dataset class with the new
  `PeptidePreprocessor.dataset_settings`, the new
  `dlomix.models.adapt_pretrained_model(model, new_alphabet, ...)` (the part of
  `load_and_adapt_pretrained_model` after loading, for a model in memory) and
  `from_dataset_and_model`. The existing constructor, `setup()` and
  `load_and_adapt_pretrained_model` are unchanged.
- The feature lookup tables are documented (#103) in
  `dlomix.data.processing.feature_dicts`: what each JSON file holds, and the atom
  order `[H, C, N, O, P, S]` of `atom_count`, `mod_loss` and `mod_gain`, also
  available as `dlomix.data.processing.feature_tables.PTM_ATOMS` and named in
  `available_feature_extractors()`.

### Changed
- dlomix builds its TensorFlow datasets itself, from a shuffled row index, instead of
  calling Hugging Face's `to_tf_dataset`. Tensor names, dtypes and shapes are
  unchanged; reading batches from disk (the default) is faster than before.
- `return_fit_info` returns the whole best-fit search per new token: every
  candidate's score (`scores`), the spectra with the token, left out and searched
  (`n_with_token`, `n_left_out`, `n_searched`), which examples were used (`examples`)
  and the `initialization` that applied. A token without examples now has an entry
  saying it kept the mean initialization (`old_token` is None) instead of an empty
  dict.
- `load_processed_dataset` gives the tensors of the active backend (`DLOMIX_BACKEND`),
  whichever backend the dataset was saved on; before, a dataset saved on TensorFlow
  kept `dataset_type="tf"` on PyTorch until overridden by hand. Pass `dataset_type=`
  to choose explicitly.
- The warning for a preprocessor that does not match the one a pipeline was saved
  with names the settings that changed (`InferencePipeline.load`). Bundles record
  these settings from this release on; for older bundles the warning says so.
- Release workflow: `pypa/gh-action-pypi-publish` 1.14.3, which fixes the security
  advisory GHSA-5xjx-3w67-w9x9.
- Docs: for the PyTorch backend, `torch_dataloader_kwargs={"num_workers": N}` loads
  batches in parallel.

### Deprecated
- `PrositIntensityPredictor(latent_dropout_rate=...)` (both backends): the argument
  was documented, stored and serialised, but never used by any layer. It is still
  accepted and saved, so existing models and configs load unchanged; a value other
  than the default warns, and the argument will be removed in a future release.

### Fixed
- `PrositIntensityPredictor` docstrings: `regressor_layer_size` is the width of the
  decoder GRU, not of a dense layer; `recurrent_layers_sizes[1]` is also the width of
  the latent vector and of the meta data dense layer.
- Building the package no longer warns that
  `dlomix.data.processing.feature_dicts` "would be ignored": the folder of the
  feature lookup tables is now a package with its JSON files as package data.

## [0.3.1] - 2026-10-06

### Changed
- Removed the `gc.freeze` handling around multi-process dataset processing added in
  0.3.0. The crash it guarded against came from garbage accumulated across the test
  suite; the test suite now collects garbage before each test instead.
- GitHub release notes are taken from this changelog.
- Packaging: SPDX license expression instead of the deprecated license classifier.
- CI: the PyTorch job also runs `tests/test_backend_equivalence.py`,
  `tests/test_postprocessing.py` and `tests/test_inference_pipeline.py`.
- `PrositIntensityPredictor` warns when `meta_data_keys` are given without
  `use_meta_data=True`. The model has no metadata encoder then and ignores those
  inputs, which used to happen silently.
- The warning that the unknown token `X` is already in the alphabet only appears
  when its index differs from the default; an alphabet learned by a dataset, passed
  back in, no longer triggers it. Best-fit initialization no longer repeats the
  warnings of the temporary datasets it builds for each candidate token.
- Datasets warn when `with_termini=False` drops terminal modifications: without
  termini, `[UNIMOD:737]-PEPTIDE` and `PEPTIDE` encode to the same tensor. The
  behaviour is unchanged.
- Datasets warn once, per split, about tokens missing from the alphabet, naming the
  most frequent ones. Train/val encode them as the unknown token `X`, test as their
  unmodified residue; that behaviour is unchanged, but used to be silent.

### Fixed
- Documentation: installation and backend guides updated for Keras 3; dataset guide
  examples use `tensor_train_data` / `tensor_val_data` / `tensor_test_data`.
- **A learned alphabet could disagree with the encoded data.** The alphabet is learned
  while the encoding runs; when Hugging Face reused that step's cached result from an
  earlier build (`auto_cleanup_cache=False`, or a crashed run), learning was skipped
  for the train split. The alphabet then came from val alone, while train kept the
  earlier build's indices. The learning step is now always recomputed.
- `normalize_intensity_predictions` took the peptide length as `len()` of the
  sequence column, so a raw sequence such as `[]-LFC[UNIMOD:4]R-[]` counted
  characters. It now counts residues for raw strings too, and rejects
  integer-encoded sequences. Lengths were also looked up by index label, so a
  filtered DataFrame raised `KeyError` and a reordered one silently misaligned
  them; rows are now matched by position.
- Best-fit embedding initialization: options missing from `best_fit_kwargs`
  (`n_examples_for_eval`, `eval_metric`, column names) crashed instead of taking
  their defaults (`eval_metric` now defaults to `masked_spectral_distance`). The
  padding and unknown tokens are no longer candidates.
- `FineTunePipeline(base_model_name=...)` always failed: it now downloads
  `model.keras` from that Hugging Face Hub repo, as written by
  `InferencePipeline.push_to_hub` on TensorFlow.
- `FineTunePipeline` encoded the dataset with its own learned alphabet even when
  `new_model_vocab` was given, so the model and the data could map tokens to
  different indices. The dataset now uses `new_model_vocab`.
- `SequenceUniqueSplitter` grouped `PEPTIDE` and `[]-PEPTIDE-[]` as different
  peptides, so the same peptide could land in several splits when sequence formats
  were mixed. Terminal separators are now stripped before grouping.
- **Building a dataset deleted the cache files of the caller's own datasets.** With
  the default `auto_cleanup_cache=True`, dlomix called `Dataset.cleanup_cache_files()`,
  which removes every cache file in the folder that the new dataset does not use,
  including those of a filtered or mapped Hub dataset passed as `data_source`. A
  second multi-process build from that source then failed with "One of the
  subprocesses has abruptly died during map operation", because the worker
  processes reopen the deleted files. Only the intermediate files of dlomix's own
  processing are deleted now.
- Datasets appended their parsed columns to the caller's `dataset_columns_to_keep`
  list, so reusing that list (e.g. to select columns afterwards, or for a second
  dataset) duplicated columns. Listing a column there that is already kept (the
  label or a model feature) failed with "Field ... exists 2 times in schema".
- The `unmod` encoding scheme kept the mods of the first and last residues when
  `with_termini=False`, which then became separate tokens.
- **An N-terminal modification written without its hyphen was split into
  characters.** `[UNIMOD:737]PEPTIDE` was parsed as the residues
  `U N I M O D : 7 3 7 P E P ...`, several of them valid amino acids, and silently
  encoded a different peptide. Such sequences now raise a `ValueError` asking for
  `[UNIMOD:737]-PEPTIDE`. So does `[]-PEPTIDE` (an empty N-terminal token without a
  C-terminal one), which was parsed as an empty peptide with the C-terminal token
  `-PEPTIDE`.

## [0.3.0] - 2026-10-05

First release with Keras 3 (TensorFlow 2.18+) support.


### Added
- **`tf-cuda` / `tensorflow-cuda` extra** for Linux GPU machines, wrapping
  `tensorflow[and-cuda]` (CUDA and cuDNN as pip wheels, so no system CUDA toolkit is
  needed). It is gated to Linux: TensorFlow's own extra carries no platform
  markers, and NVIDIA's CUDA wheels exist only for Linux, so ungated it fails to
  resolve on macOS and Windows. Elsewhere it installs the regular build. PyTorch
  needs no equivalent — its Linux wheels on PyPI are already CUDA builds.
- **`python -m dlomix`** prints an environment report: DLOmix, Python, framework
  versions, the active backend, and the GPUs visible to it, with hints for the
  common Linux GPU failure modes.
- A `resolve-extras` CI job resolves every extra on Linux x86_64/aarch64, macOS and
  Windows, for Python 3.11 and 3.12, using `uv pip compile --python-platform`. It
  reads only package metadata — no GPU runner, no wheel downloads — and asserts that
  `tf-cuda` brings the CUDA libraries on Linux and only there.
- `CITATION.cff`, `CONTRIBUTING.md`, and this changelog.
- **Every model now exists on both backends**: a TensorFlow `Ionmob` (`fit`
  applies `MaskedIonmobLoss` to `(total_ccs, ccs_std)`, as the PyTorch loop does)
  and a PyTorch `DeepLCRetentionTimePredictor`.
- **Backend equivalence checks.** `tests/test_backend_equivalence.py` copies the
  Keras weights of each model (all six) into its PyTorch counterpart and requires
  the same outputs, and checks that both start from the same weight distributions.
  For Prosit intensity, `scripts/check_backend_parity.py` also compares the training
  outcome across backends; run it before longer experiments. On 41.6k spectra (33k
  for training) with
  precursor charge and collision energy (2 runs per backend, early stopping), the
  median test spectral angle was 0.819 ± 0.001 with TensorFlow and 0.810 ± 0.007
  with PyTorch, within the run-to-run spread, and the per-spectrum spectral angles
  of the two backends correlated as closely (0.87) as two runs of one backend
  (0.88, 0.89).
- `IonMobilityDataset` accepts `shuffle`, `torch_dataloader_kwargs` and the other
  `PeptideDataset` keyword arguments, like the other datasets.

### Changed
- **Migrated the TensorFlow backend to TensorFlow 2.18+ / Keras 3.** The previous
  cap of `tensorflow>=2.13,<2.16` is replaced by `tensorflow>=2.18` (see *Fixed* for
  why not 2.16), with `keras>=3.0.0` as a core dependency.
  - Replaced the legacy `keras.backend` (`K.*`) API: tensor ops with native `tf.*`
    equivalents in the custom layers, and `epsilon()` / `floatx()` with
    `keras.config.*` (the losses and metrics now use `keras.ops` throughout).
  - Dropped the removed `Embedding(input_length=...)` argument across models.
  - Renamed the custom metric `reset_states()` to `reset_state()` (Keras 3).
  - Updated `CyclicLR` to set the learning rate via
    `optimizer.learning_rate.assign(...)` instead of the removed
    `tf.keras.backend.set_value(optimizer.lr, ...)`.
  - Replaced the unserializable `Lambda` one-hot layer in the Detectability
    model with a direct op.
  - Added/repaired `get_config`/`from_config` on all TensorFlow models so full
    `.keras` save/load round-trips work, and added `build()` methods so
    `model.build(input_shape)` instantiates weights under Keras 3.
- Updated `run_scripts/` and the example notebooks for Keras 3 (optimizer
  `learning_rate=` argument; `.weights.h5` paths for `save_weights`).
- Modernized the documentation toolchain (`docs/requirements.txt`): Sphinx and
  `sphinx-book-theme` bumped to current releases; removed the unused
  `readthedocs-sphinx-search` dependency.
- CI now runs on pull requests and verifies formatting with `black --check`
  (via `make format-check`) instead of reformatting in place.
- **Unified the losses and metrics across backends.** `masked_spectral_distance`,
  `masked_pearson_correlation_distance`, `adjusted_mean_absolute_error`,
  `adjusted_mean_squared_error`, `timedelta` and `TimeDeltaMetric` now have a
  single implementation written against `keras.ops`, replacing the two
  hand-written copies that had drifted apart. So does `MaskedIonmobLoss`.
  - *PyTorch:* `MaskedIonmobLoss` is no longer an `nn.Module`; it is called the
    same way, `loss((ccs, ccs_std), (target_ccs, target_ccs_std))`.
  - `keras>=3.0.0` moved from the TensorFlow extra into `install_requires`, and
    `dlomix.config` now derives `KERAS_BACKEND` from `DLOMIX_BACKEND` before
    `keras` is imported. Keras 3 is pure Python and does not pull in TensorFlow
    when running on the PyTorch backend. **`dlomix` must be imported before
    `keras`**; it warns when it was not.
  - *Breaking (PyTorch):* `masked_spectral_distance` now returns one value **per
    sample** instead of a pre-reduced scalar, matching the Keras convention and
    the previous TensorFlow behaviour. Hand-written PyTorch training loops must
    call `.mean()` before `.backward()`.
  - *Breaking (PyTorch):* `adjusted_mean_absolute_error` / `adjusted_mean_squared_error`
    took `(y_pred, y_true)` and masked components that were zero in **either**
    vector. They now take `(y_true, y_pred)` and discard only components that are
    zero in **both** — the documented behaviour, and what TensorFlow already did.
    Previously reported PyTorch values were too low.
  - *Breaking (PyTorch):* `TimeDeltaMetric` is now a `keras.metrics.Metric`
    (`percentage`, `name`, `double_delta`, `normalize`) rather than a plain
    callable, and is still directly callable. The `timedelta` function takes
    `(y_true, y_pred, normalize, percentage)`, the TensorFlow argument order.
  - `masked_spectral_distance` now clips the dot product to `[-1, 1]` before
    `arccos`, so rounding error can no longer produce `NaN`.
  - `tests/test_losses.py` and `tests/test_eval.py` are backend-neutral and assert
    fixed reference values; CI runs both files under both backends, so those runs
    agreeing is the cross-backend parity check.
- Standardized on `@keras.saving.register_keras_serializable(package="dlomix")`.
  It is the same function as `tf.keras.utils.register_keras_serializable` on
  Keras 3, but reaching it through `tf.keras` requires importing TensorFlow, which
  the backend-agnostic modules cannot do.
- Raised the minimum Python to 3.11 and NumPy to 2.0, matching what CI tests.
- CI runs on pull requests to `main`/`develop` (not on drafts; a new push cancels
  the run of the previous commit), on pushes to `main`/`develop`, and manually on any
  branch (*Run workflow*). It reports the environment via
  `python -m dlomix`, and adds a `DLOMIX_BACKEND=pytorch` job so the shared code
  paths are exercised on both backends. It installs CPU-only PyTorch: PyPI's Linux
  torch wheels bring a full CUDA stack (~15 NVIDIA packages, several GB) that a
  GPU-less runner cannot use.
- TensorFlow is capped at `<2.22`, the newest version CI installs and tests.
  Previously any future release was accepted on Linux; raise the cap deliberately.
- **Python 3.13 support** (CI tests 3.11–3.13). On macOS, TensorFlow stays below
  2.20 for Python 3.11/3.12, because `tensorflow-metal` 1.2.0 (the Apple GPU plugin)
  makes `import tensorflow` fail with TF 2.20+; Python 3.13 on macOS gets TF 2.20+
  (TF has no earlier 3.13 wheels, and `tensorflow-metal` none for 3.13, so it runs
  on the CPU). `pyarrow` now requires `>=22`: with TF 2.20+, pyarrow 21 and older
  deadlock on import on macOS (`mutex lock failed`), which was the original reason
  for the macOS cap.
- **The PyTorch models now compute the same function as the TensorFlow models and
  start training from the same weight distributions.** Results of PyTorch models
  trained with earlier versions are not directly comparable, and some of their
  checkpoints no longer load: `ChargeStatePredictor` (one embedding row fewer) and
  `DetectabilityModel` (no embedding any more). `PrositIntensityPredictor`
  checkpoints load but predict differently (output `LeakyReLU` slope 0.3).
  - *PyTorch:* all models initialize their layers like Keras (Glorot-uniform
    kernels, zero biases, orthogonal recurrent kernels, `uniform(±0.05)`
    embeddings) instead of PyTorch's defaults, via
    `dlomix.layers.keras_initializers_torch`. With PyTorch's defaults, Ionmob's test
    error was 7% higher than TensorFlow's; with Keras' it is within run-to-run noise.
  - *Breaking (PyTorch):* `ChargeStatePredictor(model_flavour="dominant")` returns
    softmax probabilities, as in TensorFlow, instead of logits. Train it with
    `nn.NLLLoss()` on `torch.log(probabilities)`, not `nn.CrossEntropyLoss`.
  - *PyTorch:* the attention layer of `PrositRetentionTimePredictor` and
    `ChargeStatePredictor` sizes its per-position bias from the first input, as
    Keras does. `seq_length` no longer has to equal the padded width (`max_seq_len
    + 2` with the terminal tokens); a width that changes between calls raises a
    clear `ValueError` instead of a broadcasting error.
- `ChargeStatePredictor` raises `ValueError` for an unknown `model_flavour` on both
  backends; it used to warn and fail later.
- **On Apple GPUs (`tensorflow-metal`), the TensorFlow models use the standard GRU
  kernel**, and warn once. The fused Metal kernel that Keras picks by default
  (tensorflow-metal 1.2.0) does not compute the standard GRU: it ignores the input
  bias and adds the recurrent bias outside the reset gate, so it agrees with the
  standard GRU only while the biases are zero, as initialized. A Prosit intensity
  model trained on a Mac reached median spectral angle
  0.80 there but 0.77 with the standard GRU, i.e. on Linux, CPU or PyTorch, and
  weights trained elsewhere predict wrongly on a Mac. The standard kernel is slow
  on the Apple GPU (Prosit intensity on an M1 Max: 622 s per epoch, against 78 s
  on the CPU and 16 s with PyTorch on MPS), so the warning and the README
  recommend training GRU models on the CPU, or with the PyTorch backend.
- A dataset given only test data now requires an `alphabet` and raises `ValueError`
  without one. The alphabet is learned from the training and validation splits
  only, so a test-only dataset used to learn an alphabet holding just the padding
  token and encode every peptide as padding.
- `dlomix.pipelines` imports on the PyTorch backend. `FinetuneModel.setup`,
  `finetune` and `save` raise `NotImplementedError` there, as they still need
  TensorFlow.

### Removed
- `run_scripts/run_deeplc.py`; use `notebooks/Example_DeepLC_RetentionTimePrediction.ipynb`
  instead.
- **`dlomix.losses.intensity_torch`, `dlomix.eval.chargestate_torch` and
  `dlomix.eval.rt_eval_torch`.** Their contents now live in the backend-agnostic
  `dlomix.losses.intensity`, `dlomix.eval.chargestate` and `dlomix.eval.rt_eval`.
  Import from `dlomix.losses` / `dlomix.eval` (or those modules) instead.
- Support for Python 3.10, which reaches end of life in October 2026. The CI
  matrix already only covered 3.11 and 3.12.

### Fixed
- **Building a dataset with `num_proc > 1` could crash after TensorFlow work in the
  same process.** `datasets` forks its `map` workers on Linux; when the garbage
  collector ran inside a worker, it finalized TensorFlow functions inherited from
  the parent (e.g. from an earlier `predict`), whose finalizers call into a runtime
  that is not valid after a fork, and the worker died with a segmentation fault
  ("One of the subprocesses has abruptly died during map operation"). Datasets now
  collect garbage and freeze the existing objects (`gc.freeze`) while their
  multi-process processing runs.
- **Packaging.** Three dependency declarations could resolve to broken installs:
  - The macOS `tensorflow<2.20` cap was computed with `platform.system()` inside
    `setup.py`, i.e. when the wheel was *built*. The wheel is `py3-none-any`, so the
    result applied to every platform: the Linux-built PyPI wheel carried no cap for
    macOS users, and a macOS-built one capped everyone. It is now a PEP 508
    environment marker, evaluated on the installing machine.
  - `tensorflow>=2.16` could never resolve to 2.16 or 2.17, which pin `numpy<2`
    against the core `numpy>=2.0`. The floor is now the honest `>=2.18`.
  - `torch` was unpinned. torch does not declare numpy as a dependency, so pip
    would pair a pre-2.3 torch — compiled against NumPy 1.x, and failing at import
    under NumPy 2 — with `numpy>=2.0`. Now `torch>=2.3`.
  - Dropped `torchvision`, which nothing imports.
- `dlomix.reports` could not be imported without TensorFlow, contradicting its
  backend-agnostic design: `Report.py` imported it for a single
  `isinstance(history, tf.keras.callbacks.History)` check (now duck-typed on a
  `history` dict attribute, which also accepts histories from PyTorch loops), and
  `postprocessing.py` for its opt-in legacy TF1 path (now a lazy import).
- The PyPI release workflow no longer invokes the deprecated `python setup.py
  --version`.
- **`DetectabilityModel.build(input_shape)` created no weights, making
  `load_weights` a silent no-op.** Keras 3's default `Model.build` only sets the
  `built` flag; it never instantiates sub-layers created in `__init__`. So
  `build(...)` followed by `load_weights(...)` raised nothing, loaded nothing, and
  the first forward pass produced fresh random weights — the detectability
  fine-tuning walkthrough appeared to resume from the base model while actually
  training from scratch (visible in its own saved outputs: the base model reaches
  `val_sparse_categorical_accuracy` 0.601, then "fine-tuning" restarts at 0.298).
  `DetectabilityModel` now has an explicit `build()`, and `tests/test_detectability_model.py`
  pins the contract.
- **The shipped Detectability checkpoints could not be loaded under Keras 3 at all.**
  `pretrained_models/` held TensorFlow-native checkpoints (`.index` +
  `.data-00000-of-00001`), which Keras 3 rejects with
  `File format not supported`. Each folder now also ships a converted
  `.weights.h5`, produced by the new `scripts/convert_detectability_checkpoints.py`
  (verified bit-identical to the original checkpoint scored under TensorFlow 2.15 /
  Keras 2). `Example_Detectability_Model_Walkthrough_prediction_colab.ipynb` loads
  the converted file and builds the model before loading, as Keras 3 requires.
- **`InferencePipeline` rejected correct `with_termini=True` pipelines.** Its
  consistency check compared the model's *padded* input width against the
  preprocessor's *configured* `max_seq_len`, which excludes the two terminal
  positions the preprocessor adds itself — so a model and preprocessor that both
  produced width 32 were reported as a mismatch at 32 vs 30. This fired for every
  `PrositIntensityPredictor` pipeline built with `with_termini=True`, the default on
  both the dataset and the model. `PeptidePreprocessor` now exposes `padded_seq_len`
  (the width it actually emits) and the check compares against that. The
  `max_seq_len + 2 if with_termini` rule, previously written out in four places, now
  lives only in `dlomix.data.processing.chain.padded_sequence_length`. The error
  message also reports both effective widths and names `with_termini` as the cause.
- `DetectabilityReport` used `np.round_`, removed in NumPy 2.0, so every report
  raised `AttributeError` at call time. The module has no test coverage, which is
  why the suite stayed green.
- `run_scripts/run_pipeline.py` imported `TimeDeltaMetric2`, which has not existed
  since the dataset refactor, so the script failed at import.
- Two notebooks called `save_weights` with a path lacking the `.weights.h5`
  suffix that Keras 3 requires, and two others pinned `dlomix[wandb]==0.1.0`.
- `TimeDeltaMetric.get_config` did not call `super().get_config()`, dropping
  `name` and `dtype` and breaking the `from_config` round-trip.
- **PyTorch model bugs found by the backend equivalence checks:**
  - `PrositIntensityPredictor`: the attention was sized by `regressor_layer_size`
    and the decoder GRU by `recurrent_layers_sizes[1]`, the other way round from
    TensorFlow, which only agreed while both are equal (as with the defaults); and
    the output `LeakyReLU` used PyTorch's slope 0.01 instead of Keras' (and
    Prosit's) 0.3.
  - `PrositRetentionTimePredictor` and `ChargeStatePredictor` froze the embedding
    of token 0 (`padding_idx=0`), which Keras does not; `ChargeStatePredictor` also
    allocated one embedding row too many.
  - `DetectabilityModel` learned a trainable embedding where the Keras model
    one-hot encodes, masked padding in its attention where the Keras model does
    not, and crashed on a batch without a full-length sequence
    (`pad_packed_sequence` without `total_length`).
- The example notebooks and run scripts were updated for Keras 3 (a model must be
  built before `load_weights`, which `model.build()` does not do for nested GRU
  cells), pass the dataset's alphabet to test datasets and models, and the
  PyTorch run scripts keep a copy of the best weights instead of a reference to
  the live ones.
- **The PyTorch CI job ran Keras on the TensorFlow backend.** A test module imported
  `keras` before `dlomix`, so Keras fixed its backend to its TensorFlow default before
  DLOmix could set `KERAS_BACKEND=torch`: the shared losses and metrics were never
  checked on PyTorch in CI, and TensorFlow-only test files passed in the PyTorch job.
  `tests/conftest.py` now imports `dlomix` first, and the TensorFlow-only test files
  skip unless Keras runs on TensorFlow. (On PyTorch, the shared losses give the
  reference values.)
- Added `isort` to the `dev` extra; `make format-check`, which CI runs, invoked it
  without declaring it.

## [0.2.9] - 2026-08-17
- More sensible defaults for the termini tokens, the dataset type and the encoding
  scheme (#101, #102).
- Documentation fixes in the dataset guide.

## [0.2.8] - 2026-08-17
- Dataset refactor and `InferencePipeline`, which bundles a model with its
  preprocessing for prediction on raw inputs and sharing on the Hugging Face Hub
  (#93); the dead `RetentionTimePipeline` code was removed in its favor (#98).
- Fine-tuning pipeline enhancements (#95) and intensity data preparation for
  Oktoberfest (#94).
- Saved preprocessing state uses JSON files instead of pickles (#99).
- Fixes to the PTM gain/loss features and to sequence encoding.

## [0.2.7] - 2026-05-06
- Maintenance release.

## [0.2.6] - 2026-03-30
- Fixes for alphabet learning and streamlined default behavior for the number of
  processes used during Hugging Face datasets processing.
- DeepLC model revamp.

## [0.2.0]
- Introduced multi-backend support for TensorFlow/Keras and PyTorch with a
  shared public API. Earlier versions supported TensorFlow/Keras only.

[Unreleased]: https://github.com/wilhelm-lab/dlomix/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/wilhelm-lab/dlomix/compare/v0.2.9...v0.3.0
[0.2.9]: https://github.com/wilhelm-lab/dlomix/compare/v0.2.8...v0.2.9
[0.2.8]: https://github.com/wilhelm-lab/dlomix/compare/v0.2.7...v0.2.8
[0.2.7]: https://github.com/wilhelm-lab/dlomix/compare/v0.2.6...v0.2.7
[0.2.6]: https://github.com/wilhelm-lab/dlomix/releases/tag/v0.2.6
