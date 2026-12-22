
Datasets Guide
**************************

This guide provides an introduction to working with DLOmix dataset classes for various proteomics machine learning tasks.

.. contents:: Table of Contents
   :local:
   :depth: 1

Overview
========

Introduction to PeptideDataset
-------------------------------

``PeptideDataset`` is the foundational class for handling peptide data in DLOmix. It wraps HuggingFace's ``Dataset`` library and provides specialized preprocessing and other modules for proteomics tasks including:

* Loading data from various formats and sources with configurable parameters and sensible defaults (Hugging Face datasets on the Hugging Face Hub or in-memory, Parquet files, CSV files, etc..)
* Sequence parsing and encoding, including handling post-translational modifications (PTMs)
* Data splitting for model training and evaluation (Train/val/test)
* Feature extraction from the peptide sequences and/or modifications present in the sequence
* Automatic conversion to TensorFlow or PyTorch tensors
* Efficient batch processing with caching support (relies on Hugging Face datasets cache)
* Custom saving and loading the processed dataset object for faster experimentation and re-runs
* Improved reproducibility via logging saving/loading configurations and meta-data of the processed dataset class

Available Task-Specific Datasets
---------------------------------

DLOmix provides task-specific dataset classes that inherit from ``PeptideDataset`` with appropriate default values that work with the `PROSPECT dataset collection`_ on the HF hub.

.. _PROSPECT dataset collection: https://huggingface.co/collections/Wilhelmlab/prospect-ptms

* **RetentionTimeDataset** - Predicts peptide retention time with default label ``indexed_retention_time``
* **ChargeStateDataset** - Predicts charge state with default label ``most_abundant_charge_by_count``
* **DetectabilityDataset** - Predicts peptide detectability with default label ``Classes``
* **FragmentIonIntensityDataset** - Predicts fragment ion intensities with default label ``intensities_raw``

All classes share the same API but differ in their default parameters for common use cases, which are sensible for the PROSPECT datasets to provide a working example when used with the datasets hosted on the Hugging Face Hub.


Basic Usage
===========

Loading Data from Files
------------------------

Load datasets from local files (CSV, Parquet, etc.):

.. code-block:: python

   from dlomix.data import RetentionTimeDataset

   # Load from a single CSV file (auto-splits train/val with the provided ratio)
   dataset = RetentionTimeDataset(
       data_source="data/peptides.csv",
       data_format="csv",
       sequence_column="sequence",
       label_column="retention_time",
       val_ratio=0.2
   )

   # Load with explicit train/val/test splits
   dataset = RetentionTimeDataset(
       data_source="data/train.parquet",
       val_data_source="data/val.parquet",
       test_data_source="data/test.parquet",
       data_format="parquet"
   )

Loading Data from HuggingFace Hub
----------------------------------

Load directly from HuggingFace Hub datasets (hosted on the hub):

.. code-block:: python

   dataset = RetentionTimeDataset(
       data_source="wilhelmlab/prospect-rt-dataset", # example dataset provided by Wilhelmlab, TU Munich
       data_format="hub",
       # column names match the provided example, replace if needed
       sequence_column="modified_sequence",
       label_column="indexed_retention_time"
   )

.. note::
   When using ``data_format="hub"``, ``val_data_source`` and ``test_data_source`` are ignored. The dataset must contain pre-defined splits.

Using In-Memory HuggingFace Datasets
-------------------------------------

Local data could be in other formats (e.g. pandas) and require some specific wrangling or formatting that the user would want to run before feeding the data into DLOmix and training a model. For this specific flow, the dataset class offers a way to feed in an in-memory hugging face dataset.

.. code-block:: python

   from datasets import load_dataset

   # ... user code, column renaming, wrangling, etc..

   # simulate an in-memory hugging face dataset
   hf_dataset = load_dataset("csv", data_files="data.csv")

   # Pass to DLOmix
   dataset = RetentionTimeDataset(
       data_source=hf_dataset,
       data_format="hf", # important to ensure that data is read and parsed correctly
       sequence_column="sequence",
       label_column="rt"
   )


Core Concepts
=============

Data Splits and Validation
---------------------------

DLOmix supports three high-level data source modes:

1. **Single source with auto-split**: Provide only ``data_source``; DLOmix splits it automatically using the configured strategy.
2. **Multiple sources**: Provide separate files for train/val/test; no splitting is performed.
3. **Pre-split datasets**: Use a HuggingFace Hub dataset or pass a ``DatasetDict``; splits are used as-is.

.. code-block:: python

   # Mode 1: Auto-split (random by default)
   dataset = RetentionTimeDataset(
       data_source="train.csv",
       val_ratio=0.2,        # 20% for validation
       data_format="csv"
   )

   # Mode 2: Separate files
   dataset = RetentionTimeDataset(
       data_source="train.csv",
       val_data_source="val.csv",
       test_data_source="test.csv",
       data_format="csv"
   )

   # Mode 3: Pre-split dataset from the HF Hub
   dataset = RetentionTimeDataset(
       data_source="wilhelmlab/prospect-rt",
       data_format="hub"
   )

.. note::
   Splitting parameters (``val_ratio``, ``test_ratio``, ``split_strategy``, ``stratify_by_column``) are only valid in **Mode 1**. Providing them alongside pre-defined sources raises a ``ValueError``.

The table below summarises all combinations of data sources and split parameters and their outcome:

.. list-table::
   :header-rows: 1
   :widths: 22 44 10 24

   * - Situation
     - Example parameters
     - Ratios set?
     - Outcome
   * - Single train source
     - ``data_source="train.csv", val_ratio=0.2``
     - yes
     - Auto-split using the configured strategy
   * - Multiple sources
     - ``data_source="train.csv", val_data_source="val.csv"``
     - no
     - Splits used as-is; warns that no auto-split occurs
   * - Multiple sources
     - ``data_source="train.csv", val_data_source="val.csv", val_ratio=0.2``
     - yes
     - ``ValueError``
   * - HF Hub or DatasetDict
     - ``data_source="hub/dataset", data_format="hub"``
     - no
     - Splits used as-is; warns that no auto-split occurs
   * - Test-only source
     - ``test_data_source="test.csv", alphabet=...``
     - no
     - Test data used as-is; warns that no auto-split occurs. Requires an ``alphabet`` (``ValueError`` without one)
   * - Test-only source
     - ``test_data_source="test.csv", val_ratio=0.2``
     - yes
     - ``ValueError``

Splitting Strategies
--------------------

When using auto-split (Mode 1), the splitting strategy is controlled by the ``split_strategy`` parameter.
Three strategies are available:

**Random** (default)

Shuffles and splits the data randomly. Use ``split_seed`` for reproducible results.

.. code-block:: python

   dataset = RetentionTimeDataset(
       data_source="data.csv",
       val_ratio=0.2,
       split_strategy="random",
       split_seed=42            # optional, for reproducibility
   )

**Sequence-unique**

Ensures that the same peptide sequence never appears in more than one split.
This prevents data leakage when a dataset contains multiple measurements for the same sequence
(e.g. multiple charge states or collision energies for the same peptide).

.. code-block:: python

   dataset = RetentionTimeDataset(
       data_source="data.csv",
       val_ratio=0.2,
       split_strategy="sequence_unique",
       split_seed=42
   )

**Stratified**

Splits while preserving the class distribution of a specified column. The column should have
a ``ClassLabel`` feature type (as defined by the HuggingFace ``datasets`` library); if it
does not, DLOmix will auto-cast it and emit a warning.

.. code-block:: python

   dataset = ChargeStateDataset(
       data_source="data.csv",
       val_ratio=0.2,
       split_strategy="stratified",
       stratify_by_column="charge"
   )

Multi-split Configurations
---------------------------

``val_ratio`` and ``test_ratio`` are independent — set either or both. At least one must be provided when auto-splitting.

.. code-block:: python

   # train/val only
   dataset = RetentionTimeDataset(
       data_source="data.csv",
       val_ratio=0.2,
       split_seed=42
   )

   # train/test only (no val split)
   dataset = RetentionTimeDataset(
       data_source="data.csv",
       test_ratio=0.2,
       split_seed=42
   )

   # train/val/test — remaining fraction goes to train
   dataset = RetentionTimeDataset(
       data_source="data.csv",
       val_ratio=0.15,
       test_ratio=0.15,          # remaining 70% → train
       split_strategy="random",
       split_seed=42
   )

   # sequence_unique also works for all three configurations
   dataset = RetentionTimeDataset(
       data_source="data.csv",
       val_ratio=0.15,
       test_ratio=0.15,
       split_strategy="sequence_unique",
       split_seed=42
   )


Sequence Processing Pipeline
-----------------------------

Datasets automatically process sequences through:

1. **Parsing**: Extract sequences with PTMs (e.g., ``M[UNIMOD:35]``), where PTM representation follows `Unimod_`'s convention.
2. **Encoding**: Convert amino acids to integers using the alphabet (with options to learn the alphabet from the data)
3. **Padding**: Pad to ``max_seq_len`` (default uses ``padding_value="-"``, which is encoded as `0`'s by default')
4. **Feature Extraction**: Add computed features from the sequence and/or the PTM information

.. _Unimod: https://unimod.org

.. code-block:: python

   dataset = RetentionTimeDataset(
       data_source="data.csv",
       max_seq_len=50,              # Pad/truncate to length 50
       pad=True,                     # Enable padding
       padding_value="-",           # Use '-' for padding
       with_termini=True,           # Add N/C termini markers, []- and -[], even if there are no terminal modifications present

       # see below and data/processing/feature_extractions.py for more details
       features_to_extract=["delta_mass", "mod_gain"]
   )

Feature Extraction
------------------

Built-in feature extractors add computed features to your dataset that are converted to tensors and can be fed into your model:

There are two options to use feature extractors; (1) dlomix built-in feature extractors as string arguments and (2) custom feature extractors passed as python function objects.

Available features in the framework as lookup python dicts are:

* ``mod_loss``: atoms lost due to the modification
* ``delta_mass``: mass shift of the modification
* ``mod_gain``: atoms gained due to the modification
* ``atom_count``: change in atom counts due to the modification
* ``red_smiles``: reduced SMILES of the modified residue

The three atom features are six counts per residue, in the order ``[H, C, N, O, P, S]``
(``dlomix.data.processing.feature_tables.PTM_ATOMS``). The lookup tables behind the
features are described in ``dlomix.data.processing.feature_dicts``.

Custom feature extractors can either:
    (1) use the `FeatureExtractor` class or
    (2) write a function that can be mapped (`dataset.map()`) to the Hugging Face dataset.

In both cases, you can access the parsed sequence information from the dataset using the following keys, which all provide python lists:
    - `_parsed_sequence`: parsed sequence
    - `_n_term_mods`: N-terminal modifications
    - `_c_term_mods`: C-terminal modifications

.. code-block:: python

   dataset = RetentionTimeDataset(
       data_source="data.csv",
       features_to_extract=["mod_loss", "atom_count"], # extracted feautres from the sequence and modifications
       model_features=["collision_energy"], # other features present already in the dataset columns
   )



Encoding Schemes and Alphabets
------------------------------

Sequences are parsed and are integer encoded to be fed into sequence models (specifically to the embedding layers). Two important parameters control the parsing and encoding: (1) the encoding scheme, and (2) the alphabet or vocabulary used.

Two primary encoding schemes for sequences are available:

* **NAIVE_MODS** (default): Assumes sequences contain modifications in UNIMOD format (e.g., ``M[UNIMOD:35]``) and encodes them as distinct tokens; separate token from the amino acid.
* **UNMOD**: Assumes the sequences do not contain modifications, hence any [UNIMOD] strings are removed.

The alphabet is a python dict that maps each character (amino acid or amino acid + PTM combination) to a unique integer index. It can either be learnt from the provided data implicitily or provided by the user.

The user can:
- use built-in alphabets from ``dlomix.constants``
- or define custom alphabets as needed and pass them as a python dict to the alphabet argument,
- or provide no alphabet or `None` as the alphabet to trigger learning the alphabet from the data based on the selected encoding scheme.


Note that if an alphabet is provided, the user has to ensure that it covers all the amino acids (or amino acid + PTM combinations) present in the data.

1. Use built-in alphabets from ``dlomix.constants``

.. code-block:: python

   from dlomix.data import RetentionTimeDataset
   from dlomix.constants import ALPHABET_UNMOD, ALPHABET_NAIVE_MODS

   # With PTMs (default), uses built-in naive-mods alphabet with tokens for some amino acids + PTMs combinations
   dataset = RetentionTimeDataset(
       data_source="data.csv",
       encoding_scheme="naive-mods",
       alphabet=ALPHABET_NAIVE_MODS
   )

   # Unmodified sequences, uses built-in unmodified alphabet
   dataset = RetentionTimeDataset(
       data_source="data.csv",
       encoding_scheme="unmod",
       alphabet=ALPHABET_UNMOD
   )

2. Define and use a custom alphabet

The dataset class uses the provided alphabet for encoding sequences, so it must cover all characters present in the data, else the unknown tokens are all encoded as unknown with the same integer index.

.. code-block:: python

   # Custom alphabet with special amino acids and PTMs
   CUSTOM_ALPHABET = {
       # ....
   }

   dataset = RetentionTimeDataset(
       data_source="data.csv",
       encoding_scheme="naive-mods",
       alphabet=CUSTOM_ALPHABET
   )


3. Learn alphabet from data

If no alphabet is provided (i.e., ``alphabet=None``), the dataset class learns the alphabet from the data based on the selected encoding scheme.
If a pre-defined split is provided, the alphabet is learned from the training and validation data only, the test set is not used for learning the alphabet to allow for proper evaluation on unseen data.

.. code-block:: python

   dataset = RetentionTimeDataset(
       data_source="data.csv",
       encoding_scheme="naive-mods",
       alphabet=None  # Learn from data
   )

   # Access the learned alphabet after the class is initialized and the processing is done
   print(dataset.extended_alphabet)

A dataset given only test data has nothing to learn an alphabet from, so it requires one and raises a ``ValueError`` without it. Pass the alphabet the model was trained with:

.. code-block:: python

   test_dataset = RetentionTimeDataset(
       test_data_source="test.csv",
       alphabet=train_dataset.extended_alphabet,
   )



Tensor Datasets for Model Training
==================================

The tensor datasets can be accessed via the ``tensor_train_data``, ``tensor_val_data``, and ``tensor_test_data`` attributes of the dataset class. They are ready to be fed into TensorFlow or PyTorch models depending on the selected ``dataset_type``.

.. code-block:: python

   from dlomix.data import RetentionTimeDataset

   # Load and process dataset
   dataset = RetentionTimeDataset(...)

   # model initialization, compilation, etc..

   # pass to model.fit() in Keras
   model.fit(dataset.tensor_train_data,
            validation_data=dataset.tensor_val_data,
            epochs=10,
            **kwargs)


Inference on New Data
=====================

To predict on new, unlabelled peptides you need the *exact* preprocessing used at
training time (the learned alphabet, encoding scheme, padding, feature extractors).
``PeptidePreprocessor`` captures that recipe and applies it to raw inputs, so you do not
have to reconstruct a full dataset or remember the original parameters.

Preprocess raw inputs
---------------------

Derive a preprocessor from a processed dataset, then call it on raw sequences. The output
is the same tensor object the model consumes during training (a ``tf.data.Dataset`` or a
torch ``DataLoader`` depending on ``dataset_type``):

.. code-block:: python

   prep = dataset.get_preprocessor()

   tensors = prep(["PEPTIDEK", "ACDEM[UNIMOD:35]K"])   # raw -> model-ready tensors
   predictions = model.predict(tensors)

Accepted input formats: a single string, a list/``numpy`` array of strings, a ``dict``
that also carries ``model_features`` (e.g. ``collision_energy``, ``precursor_charge``),
a ``pandas`` DataFrame, or an in-memory HuggingFace ``Dataset``.

A preprocessor can also be rebuilt from a saved dataset directory (no need to load the
data), or saved/loaded as its own small artifact for shipping next to a model:

.. code-block:: python

   from dlomix.data import PeptidePreprocessor

   # from a save_to_disk() directory (reads config + metadata only)
   prep = PeptidePreprocessor.from_saved("processed_datasets/rt_dataset")

   # standalone lightweight artifact
   prep.save("rt_preprocessor")
   prep = PeptidePreprocessor.load("rt_preprocessor")

.. note::
   Custom *callable* feature extractors cannot be serialized. They are preserved by
   ``get_preprocessor()`` (in-memory) but dropped by ``save()`` / ``from_saved()`` with a
   warning. Built-in feature names (strings) are always restored.

Bundle a model with its preprocessor
-------------------------------------

``InferencePipeline`` ties a trained model together with its preprocessor so inference is
a single ``predict`` call on raw inputs, and both travel together as one saved artifact
(similar to a HuggingFace tokenizer + model):

.. code-block:: python

   from dlomix.pipelines import InferencePipeline

   pipeline = InferencePipeline.from_model_and_dataset(model, dataset)
   predictions = pipeline.predict(["PEPTIDEK", "ACDEK"])   # numpy array

   pipeline.save("my_rt_model")                  # preprocessor + model weights + metadata
   pipeline = InferencePipeline.load("my_rt_model")
   predictions = pipeline.predict(["PEPTIDEK", "ACDEK"])

On construction and on load, the pipeline checks that the model and preprocessor are
consistent, raising a ``ValueError`` on mismatch to guard against accidentally pairing a
model with the wrong preprocessor:

* the model's embedding vocabulary size must match the preprocessor's alphabet size
* for architectures that expose ``raw_seq_length``/``with_termini`` (e.g.
  ``PrositIntensityPredictor``), the model's expected padded sequence length must match
  the width the preprocessor produces (``padded_seq_len``: ``max_seq_len``, plus 2 for the
  terminal tokens when ``with_termini`` is set)

Both checks are skipped for models/attributes they don't apply to (e.g. architectures
without an ``embedding`` attribute, or without ``raw_seq_length``/``with_termini``). The
backend (TensorFlow/PyTorch) is selected at import time via ``DLOMIX_BACKEND``; a pipeline
must be loaded under the same backend it was saved with.

On PyTorch the model is saved without pickle, as ``model.safetensors`` (the weights) and
``model_config.json`` (the model's class and ``get_config()``), so loading a bundle, also
one from the HuggingFace Hub, cannot run code from it. Run one batch through a new model
before saving it. A model class of your own must be registered first with
``dlomix.models.register_torch_model``. A bundle saved by dlomix 0.4.0 or earlier holds a
pickled ``model.pt`` and is refused; convert one from a trusted source once with:

.. code-block:: python

   InferencePipeline.load("old_bundle", allow_pickle=True).save("new_bundle")

Sharing models on the Hub
~~~~~~~~~~~~~~~~~~~~~~~~~

By default a Hub repository holds one bundle, at its root, and every ``push_to_hub`` mirrors
the repository to it: files of earlier pushes that the bundle no longer has are deleted.

For a collection of models, such as those of one study, put each bundle in a folder of one
repository with ``subfolder``, the argument ``transformers`` and ``diffusers`` use for the
same purpose:

.. code-block:: python

   pipeline.push_to_hub("my-org/my-study", subfolder="models/rt")
   pipeline = InferencePipeline.from_pretrained("my-org/my-study", subfolder="models/rt")

A push with ``subfolder`` mirrors only that folder. Files outside it, including the
repository's own ``README.md``, are never changed or deleted, so the card of the collection
stays yours; each folder gets a model card of its own. ``from_pretrained`` downloads only the
folder. ``FineTunePipeline.from_pretrained`` and ``download_remote_model_weights`` take the
same argument.

Loading pipelines from other people
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``load`` and ``from_pretrained`` read files written by whoever published the bundle. Load
bundles only from sources you trust:

* **Pin the revision** of a Hub repo you depend on, so that a later push cannot change what
  you load: ``InferencePipeline.from_pretrained("org/repo", revision="<commit hash>")``.
* **Read the model card and the repo's files first.** A dlomix card names the backend and the
  model format. A PyTorch repo with ``model.pt`` instead of ``model.safetensors`` and
  ``model_config.json`` was pushed with dlomix 0.4.0 or earlier and holds a pickle: ask its
  owner to push it again rather than passing ``allow_pickle=True``.
* **On TensorFlow, keep Keras up to date.** ``model.keras`` is loaded in Keras' safe mode, but
  older Keras 3 releases have known ways around it.

See ``SECURITY.md`` in the repository for how to report a vulnerability.


Advanced Features
=================

Custom Feature Extraction
--------------------------

Provide custom feature extraction functions:

.. code-block:: python

   # define the custom feature extraction function
   def hydrophobicity_score(input_data):
   """Calculate hydrophobicity score"""

        # lookup table for hydrophobicity values
        hydro_values = {'A': 1.8, 'R': -4.5, 'N': -3.5, ...}

        # access the parsed sequence or any other column in the dataset
        sequence = input_data["_parsed_sequence"]

        # add the new column with the feature name
        input_data["hydrophobicity_score"] = sum(hydro_values.get(aa, 0) for aa in sequence)

        # return the whole row with the new feature added
        return input_data

   dataset = RetentionTimeDataset(
       data_source="data.csv",
       features_to_extract=[hydrophobicity_score],
       model_features=["collision_energy"]
   )

Custom functions receive the row as a dictionary and should return the row again after adding the feature.

Multi-Processing and Performance
---------------------------------

Optimize dataset processing with these parameters:

.. code-block:: python

   dataset = RetentionTimeDataset(
       data_source="large_dataset.parquet",
       num_proc=-1,                   # Use all available CPU cores
       batch_processing_size=5000,    # Process 5000 rows at a time
       disable_cache=False,           # Enable HF datasets caching
       auto_cleanup_cache=True,       # Clean temp files after processing
       enable_tf_dataset_cache=True   # Cache TF datasets in memory
   )

**Performance tips:**

* ``num_proc``: Use ``-1`` for all available processors, ``None`` for single-process mode, or a positive integer for an explicit processor count
* ``batch_processing_size``: Increase for better throughput (default: 1000)
* ``enable_tf_dataset_cache``: Speeds up repeated iterations but uses more memory
* ``disable_cache=False``: Reuses processed datasets across runs. This is the hugging face datasets caching mechanism.
* ``auto_cleanup_cache=True``: Cleans temporary files after processing to save disk space.

Saving and Loading Processed Datasets
--------------------------------------

Save processed datasets to disk to avoid reprocessing:

.. code-block:: python

   # Save processed dataset
   dataset = RetentionTimeDataset(
       data_source="train.csv",
       val_ratio=0.2        # required — no default
   )
   dataset.save_to_disk("processed_datasets/rt_dataset")

   # Load later
   from dlomix.data import load_processed_dataset

   # loads the dataset along with its configuration and metadata, no re-processing needed
   dataset = load_processed_dataset("processed_datasets/rt_dataset")

   # Access tensor data immediately
   train_data = dataset.tensor_train_data

This saves configuration, processed HuggingFace datasets, and metadata.


TensorFlow vs PyTorch
=====================

.. note::
   ``dataset_type`` defaults to ``None``, which resolves to ``"pt"`` or ``"tf"`` based on
   the active ``DLOMIX_BACKEND`` (see :doc:`backend_usage`) at the time the dataset is
   constructed. Pass ``dataset_type`` explicitly to override this and get a specific tensor
   format regardless of the active backend.

Generating TensorFlow Datasets
-------------------------------

Returns ``tf.data.Dataset`` objects (the default under a TensorFlow backend):

.. code-block:: python

   dataset = RetentionTimeDataset(
       data_source="data.csv",
       dataset_type="tf",  # Explicit; matches the default under DLOMIX_BACKEND=tensorflow
       batch_size=64
   )

   # Returns batched tf.data.Dataset
   train_data = dataset.tensor_train_data
   val_data = dataset.tensor_val_data

   # Use directly with Keras
   model.fit(train_data, validation_data=val_data, epochs=10)

Generating PyTorch Datasets
----------------------------

Use ``dataset_type="pt"`` for PyTorch DataLoaders. Since PyTorch DataLoaders must be created to provide tensors, you can pass additional DataLoader arguments via ``torch_dataloader_kwargs``.

.. code-block:: python

   dataset = RetentionTimeDataset(
       data_source="data.csv",
       dataset_type="pt",
       batch_size=64,
       sequence_column="sequence",
       label_column="retention_time",
       torch_dataloader_kwargs={
           "shuffle": True,
           # other DataLoader args
       }
   )

   # Returns PyTorch DataLoader
   train_loader = dataset.tensor_train_data
   val_loader = dataset.tensor_val_data

   # Training loop
   for batch, label in train_loader:
       sequences = batch["sequence"]
       # ... training code


Configuration Reference
=======================

DatasetConfig Parameters
-------------------------

**Data Sources**

* ``data_source``: Path/URL to training data or HF dataset
* ``val_data_source``: Path to validation data (optional)
* ``test_data_source``: Path to test data (optional)
* ``data_format``: Format: ``"csv"``, ``"parquet"``, ``"hub"``, ``"hf"``

**Columns**

* ``sequence_column``: Column name containing peptide sequences
* ``label_column``: Column(s) name(s) containing label(s) (str or list)
* ``dataset_columns_to_keep``: Additional columns to retain in the dataset after processing, else extra columns are dropped to save memory.

**Processing**

* ``max_seq_len``: Maximum sequence length for padding
* ``pad``: Enable padding (default: True)
* ``padding_value``: Character for padding (default: ``"-"``)
* ``with_termini``: Add N/C termini markers (default: True)
* ``encoding_scheme``: ``"unmod"`` or ``"naive-mods"`` (default: ``"naive-mods"``)
* ``alphabet``: Dict mapping tokens to integers

**Features**

* ``features_to_extract``: List of feature names or functions
* ``model_features``: Features to include in tensor output that already exist in the provided data and are to be carried over as tensors to be fed into the model.

**Training**

* ``batch_size``: Batch size for tensor datasets
* ``dataset_type``: ``"tf"`` or ``"pt"`` (default: ``None``, resolved from the active ``DLOMIX_BACKEND``)
* ``shuffle``: Shuffle data (default: False)

**Splitting** (only used when a single ``data_source`` is provided)

* ``val_ratio``: Fraction of data for the validation split. ``None`` or ``0`` means no val split (default: ``None``)
* ``test_ratio``: Fraction of data for the test split. ``None`` or ``0`` means no test split (default: ``None``). At least one of ``val_ratio`` / ``test_ratio`` must be set when auto-splitting.
* ``split_strategy``: Splitting strategy — ``"random"`` (default), ``"sequence_unique"``, or ``"stratified"``
* ``split_seed``: Integer seed for reproducible splits (default: ``None``)
* ``stratify_by_column``: Column name to stratify by; required when ``split_strategy="stratified"`` (default: ``None``)


Best Practices
==============

**Caching Strategy**

* Enable HF caching (``disable_cache=False``) for repeated experiments
* Save processed datasets with ``save_to_disk()`` to save time when iterating over the same data
* Use ``enable_tf_dataset_cache=True`` only if dataset fits in the available memory

**Batch Size Selection**

* Start with meaningful defaults if you have limited GPU memory (e.g., 64 or 128)
* Increase based on GPU memory availability and utilization
* Reduce if encountering OOM (Out-of-Memory) errors

**Validation Splits**

* Prefer explicit ``val_data_source`` for consistent evaluation across runs
* Use ``split_seed`` when relying on auto-split so results are reproducible
* Use ``split_strategy="sequence_unique"`` when your dataset has multiple rows per peptide (e.g. multiple charge states) to prevent the same sequence from leaking across train and validation
* Use ``split_strategy="stratified"`` for imbalanced classification tasks to preserve class proportions in each split
* Always use a separate test dataset for final evaluation — either via ``test_data_source`` or ``test_ratio`` in a three-way auto-split

**Feature Engineering**

* List all features in ``model_features`` to include them in tensors
* Use custom extractors for domain-specific features

**Performance**

* Use ``num_proc=-1`` to use all available CPU cores, or set a smaller explicit value to reduce memory pressure
* Use Parquet format for large datasets
* Process data once and save with ``save_to_disk()``
