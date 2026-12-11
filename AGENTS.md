# Deltaid Mandates

Rules only. The reasons are the records of [`docs/architecture.md`](docs/architecture.md) (cited as §N); usage is the
[README](README.md); open work is [`TASKS.md`](TASKS.md). Workspace rules are not repeated here. A bare `::name` is a
test in the file its rule or topic names.

## What it is

Semantic segmentation on eight training engines driven by one config: `lightning`, `torch` (a hand-written loop),
`fastai`, `keras`, `tensorflow`, `huggingface`, `jax`, `mlx`. Package `deltaid`, published on PyPI as a pre-release.
Entry point: the `deltaid` CLI (`deltaid.cli:main`: `train` / `evaluate` / `predict` / `frameworks`). The core depends
on matrainer, recordstream, confluid, liquifai and loggair and installs no framework; each engine is the extra of its
name, and `mlflow` / `tensorboard` forward to matrainer's.

## Structure

One runnable module per engine, `deltaid/<engine>_segmenter.py` = task hooks (here) + a matrainer machinery base + its
own full flat `__init__`:

| engines | task hooks | matrainer base |
|---|---|---|
| lightning · torch · fastai | `SegmentationTorchHooks` | `LightningRunnable` · `TorchLoopRunnable` · `FastaiRunnable` |
| keras · tensorflow | `SegmentationKerasHooks` | `KerasRunnable` · `TensorFlowRunnable` |
| huggingface · jax · mlx | `SegmentationBase` | `HuggingFaceRunnable` · `JaxLoopRunnable` · `MlxLoopRunnable` |

| module | holds |
|---|---|
| `segmentation_base.py` | the torch-free task base |
| `segmentation_torch.py`, `segmentation_keras.py` | the per-family task hooks |
| `torch_segmentation.py`, `keras_segmentation.py` | the registered upstream losses and metrics, one module per loss API |
| `smp_model.py`, `huggingface_model.py` | the zoo wrappers (`SegmentationModelPytorch`, twelve architectures; `HuggingFaceSegmentationModel`) |
| `fno_model.py` | `FourierNeuralOperator`: a torch model that wraps nothing and takes any picture size |
| `segmentation_evaluation.py` | `SegmentationEvaluation`: a segmenter's predicted masks scored on one set, its tables in `<run>/evaluation/<set>/` |
| `unet/` | `spec.py` plus five implementations of one U-Net (torch, keras, tensorflow, flax, mlx) |
| `graphs/` | the flow graph a model package is written from (`unet_segmenter.model.yaml`) |
| `_keras.py`, `_tensorflow.py` | the Keras import shims |
| `cli.py` | the `FRAMEWORKS` table only, on `matrainer.cli` |
| `__init__.py` | lazy exports (`_BACKEND_NAMES`) |

`examples/`: `train_unet_oxford_pets.yaml` (the example config), `package_unet.yaml` (writes a model package),
`sweep/` (`sweep.yaml`, `all_backends.yaml`). Docs: `docs/architecture.md` (the records).

## Architecture decisions

Each is a record of `docs/architecture.md`, by number.

- Engines: §5 the project has the classification project's shape · §7 eight loops over one config, and what each
  backend does not have · §15 the backends run on matrainer's trainer bases.
- Registry and slots: §17 `trackers` is one constructor slot.
- Task: §3 segmentation added one primitive to the data engine · §4 the four sources of `num_classes` · §8 the fork
  hazard and source warming · §10 binary is `num_classes: 2` · §11 one name per quantity · §13 every split is scored ·
  §14 one aggregation across the engines.
- Models: §1 one zoo wrapper, not one per architecture · §2 the spatial-size rule belongs to smp · §6 one shared
  U-Net apart from the zoo wrapper · §9 a raw-TensorFlow module stays off `tf.initializers` · §16 a random build is
  seeded when it is built · §18 a Fourier neural operator beside the zoo · §19 a packaged segmenter's stages stay on
  the network's grid.
- Sweep: §12 the sweep is an overlay, the model a second dimension.

## Rules

### Ownership

- **recordstream owns** records, ops (`ConvertToMask`, the joint albumentations resize), collate, `batch_tensor`,
  `num_mask_classes` (§3) and the fork guards (§8); **matrainer owns** the trainer machinery, the CLI factory, tracking,
  metric naming, slots and functions, and the sweep driver; a domain package owns turning its own regions into masks
  and its own sinks. Never add a collate, a mask op, a batch reader, a remap knob on `ConvertToMask` or a CLI helper
  here.

### Backends

- **One module per engine, each with its FULL flat `__init__`:** introspection reads it.
- **Extend through the hooks, never shadow the machinery (§15):** `fit`, `initialize`, `_build_trainer`, `_run_eval`,
  `_report_epoch_metrics`, `_score`, `_epoch_metrics`, `_log_run_context`, `_callbacks`, `_run_epoch`,
  `_live_trackers` are matrainer's. Never write a `{task: method}` dict, a private hyperparameter derivation or a
  sidecar writer. A machinery change goes into matrainer, with every consumer updated
  (`tests/test_tracking_parity.py`, `::test_the_entrypoint_markers_are_the_dispatch_table`).
- **A new engine joins every list:** `FRAMEWORKS`, an extra, an entry point, `_BACKEND_NAMES`, the fleet tables of
  `tests/test_tracking_parity.py` (`CALLBACK_BACKENDS` / `FUNCTION_BACKENDS`, `METRIC_BRIDGES`) and
  `tests/test_sweep_config.py::MATRIX`; the tables are checked against `*_segmenter.py` on disk.
- **`torch` imports no training framework (§7)** and has no Trainer slot, callbacks or distributed strategy
  (`tests/test_torch_segmenter.py::TestItNeedsNoTrainingFramework`).
- **`fastai`:** the default loss is `CrossEntropyLossFlat(axis=1, ignore_index=…)` — fastai's `axis=-1` breaks on
  `[N, C, H, W]`. Metrics are NAMES; the one class is the `PixelAccuracy` accumulator behind `_metric_aliases()`.
  Never wrap an upstream metric (`tests/test_fastai_segmenter.py`).
- **`keras` / `tensorflow` (§7):** the default loss takes `from_logits=True` and `MeanIoU` takes
  `sparse_y_pred=False`. `keras` UNIONS its four metric slots: never swap `model._compile_metrics`; narrow per split
  with `--framework tensorflow`. On the torch engine `_check_compiled_metrics` warns about `MeanIoU`; never
  substitute a cheaper default per engine. The keras module never sets `KERAS_BACKEND`
  (`tests/test_keras_segmenter.py`).
- **`tensorflow` is a sibling of `KerasSegmenter`, never a subclass (§7),** tagged `framework="keras"`, with no
  `tensorflow_segmentation.py`. It imports keras/tf only through `deltaid._tensorflow`
  (`tests/test_tensorflow_segmenter.py`).
- **`huggingface` has no loss slot and no registrations (§7).** Its `ignore_index` goes onto the model config from
  the `_resolve_task_defaults` hook, never an `initialize` override. Logits are upsampled before any metric or sink,
  and the channel axis moves last before `accumulate_confusion`. `TrainingArguments` defaults are matrainer's
  run-time floor; never pin them on the slot. SegFormer fails backward on MPS: keep the example's `use_cpu: true`
  line and never add a silent CPU fallback (`tests/test_huggingface_segmenter.py`).
- **`jax` / `mlx` take losses, metrics and optimizers by NAME,** so they have no registrations module. Steps are
  jitted ONCE (`tests/test_jax_segmenter.py::test_the_steps_are_jitted_ONCE_and_reused`); `ignore_index` is masked in
  `_loss_fn` (mean over valid pixels, the ignored label clamped first); the eval path overrides `_initialize_eval`
  to pass the width into the flow.
- **`mlx`:** int32 targets, the optimizer name is INSTANTIATED (optax's is called), `mx.eval` once per step,
  train/eval mode set per phase, an Apple-silicon marker on the extra (`tests/test_mlx_segmenter.py`).

### Config and CLI

- **The backend is a flag:** `--framework X` → `--scope framework=X`. No backend subcommands, no CLI machinery in
  `cli.py`: `main()` delegates to matrainer's `trainer_main` (matrainer's record 10), which setdefaults
  `KERAS_BACKEND=tensorflow` for `--framework tensorflow` BEFORE registering; no other framework touches it
  (`tests/test_cli_frameworks.py`).
- **`runnable`, `model`, `metrics` and `preprocess` are TOP-LEVEL siblings:** every backend is a
  `!scope:framework=<name>` block holding its `runnable:`, `default_scopes: [framework=lightning]` names the default;
  never nest `model:` in `runnable:` (`::test_every_declared_framework_resolves_to_a_complete_runnable`).
- **A metric set never reaches an engine that cannot consume it:** a torchmetrics mapping reaches only lightning and
  torch; the fastai block restates `metrics:` as names; the other engines take their metrics in the runnable's kwargs
  (`tests/test_sweep_config.py::test_a_metric_set_never_reaches_an_engine_that_cannot_consume_it`).
- **Channels-last blocks (keras, tensorflow, jax, mlx) restate `preprocess` without the final `ToTensor`;**
  huggingface keeps the torch chain.

### Registrations and discovery

- **Register upstream classes; never reimplement one.** One registration module per loss API: `torch_segmentation.py`
  (lightning, torch, fastai) and `keras_segmentation.py` (keras, tensorflow); huggingface, jax and mlx have
  `registrations=None`. Every registered class goes in the module's literal `__all__` (`tests/test_categories.py`).
- **Every registering module gets its `confluid.configurables` entry point in the SAME change:** entries are modules,
  never `module:attr` (`tests/test_entry_points.py`).
- **Every class carries `task="segmentation"`, a `role` and a `framework`:** the API it is wired to — the TensorFlow
  classes are `keras`. One class per backend; no `role="evaluator"`.
- **`torch_segmentation.py` imports torch at module level ON PURPOSE:** a missing extra drops the set.

### Task pipeline

- **Targets are an int64 `[N, H, W]` class-id mask (int32 on mlx) against `[N, C, H, W]` logits,**
  `target_key="mask"`. Name int64 explicitly (albumentations returns int32). No one-hot
  (`::test_the_target_is_read_back_as_int64`).
- **Binary is `num_classes: 2` (§10).** Never add a `mode:` knob or a `[N, 1, H, W]` branch
  (`tests/test_binary_segmentation.py`).
- **`num_classes` resolves model head → explicit → lazy kwarg → the announced mask walk (§4);** eval reads the
  model's head, never the eval data. Masks use `num_mask_classes`; never widen `recordstream.num_classes`
  (`tests/test_lightning_segmenter.py::TestNumClassesResolution`).
- **`loss_fn` / `metrics` default to `None` and resolve idempotently;** a wired one is never replaced. The default
  pair `mean_iou` + `dice_macro` takes the segmenter's `ignore_index` (`::TestSentinelDefaults`).
- **Every split goes through `_prepare` (`ensure_materialized`) (§8).** Never answer a worker SIGSEGV with
  `num_workers: 0` (`tests/test_tracking_parity.py::test_every_backend_warms_its_sources_before_forking`).
- **Predictions are `SegmentationOutput`, never raw logits**
  (`::test_predict_step_emits_the_contract_not_raw_logits`).

### Slots, metrics, outputs

- **Every slot flowed at run time is `Partial[T]`:** a `model` slot names its framework's type, never `Partial[Any]`;
  dataset slots use `recordstream.RecordSource` (`tests/test_lazy_slots.py`).
- **`trackers` is a constructor param (§17),** `Optional[Union[Partial[Tracker], Iterable[Partial[Tracker]]]]`,
  stored verbatim. There is no `logger:` slot (`::test_no_backend_has_a_logger_slot`).
- **Every backend takes `metric_names` (stored verbatim) and records `<split>/<name>` (§11).** Default names are
  words every engine can produce (`mean_iou`, `pixel_accuracy`). Never translate a name a user wrote; `renames` is
  for engine-generated names (`tests/test_tracking_parity.py`).
- **`metrics` + `train_/val_/test_metrics` are constructor params, combined only through `matrainer.metric_slots`
  (§13).** Separate per split: lightning, torch, tensorflow, jax, mlx. Union: keras and a fastai fit. val + test
  only: huggingface. Never fill a train column by an eval-mode rerun.
- **jax, mlx and huggingface accumulate NAMED metrics over a per-split confusion matrix (§14)**
  (`matrainer.metric_functions`), never a mean of per-batch values; a user callable stays batch-averaged
  (`::test_the_metric_does_not_depend_on_the_BATCH_SIZE`).
- **Per-class VECTORS go to the trackers' text channel** (plus a figure with `plot_metrics`), worst-first, never
  through `log_dict` / `log_metrics` and never via classification's confusion-matrix rendering. `class_names` is a
  config knob (`::TestThePerClassReport`).

### Models

- **Every model builds once and caches, in a public submodule.** `SegmentationModelPytorch` (§1, §2,
  `tests/test_smp_model.py`): its `arch` Literal equals smp's set in both directions and the runtime tuple is
  `get_args()`; `solidify()` keeps its own `arch` guard; the build is cached in `segmenter`, never `model` (that name
  breaks `load_lightning_checkpoint`'s prefix strip), shared by `solidify()`, `backbone` and `forward`; smp kwargs
  pass through verbatim; `forward` checks only 4-D-ness and channels — never add a spatial-divisibility check.
- **`FourierNeuralOperator` (§18, `tests/test_fno_model.py`):** the build is cached in the public submodule `net`;
  the forward stays TorchScript-compilable (no `typing.cast` in `_FNO` or `_SpectralConv2d`); a picture smaller than
  the modes uses the lowest ones it has.
- **A model whose build draws random numbers takes `seed` (§16),** applied at BUILD time without restoring the RNG,
  on the wrapper rather than the segmenter (`tests/test_smp_model.py::test_the_seed_actually_reproduces_the_weights`,
  `tests/test_huggingface_segmenter.py::TestTheModelWrapperSeedsItsBuild`, `TestKerasUNetMatchesTheSpec`).
- **`model_refs` reads stored config only:** `[]` when nothing external was loaded, entries built with
  `hf_model_ref` / `file_model_ref`. A new wrapper with external weights adds it (`tests/test_model_refs.py`).
- **The `unet/` package (§6, `tests/test_unet_spec.py`):** `__init__.py` imports nothing, `spec.py` only the standard
  library; every implementation is checked against `spec.trainable_parameter_count` and IS its framework's module
  type; `TorchUNet` serves all three torch backends and is never merged into a zoo module; MLX keeps the built
  network in the public `net` (underscore attributes are invisible to `parameters()`); Flax wraps the lazy build in
  `nnx.data`.
- **A raw-`tf.nn` module never touches `tf.keras`, `tf.initializers`, `tf.losses` or `tf.metrics` (§9).**
- **`deltaid/graphs/*.model.yaml` are the flow graphs a model package is written from,** shipped as package data.
  The stages are declared by the config that writes the package (`examples/package_unet.yaml`), never in the graph.
  The graph prepares `image` with the training example's own steps (albumentations reads the record's `image`),
  keeps the stored picture aside and puts it back, and hands the network the same pixels as the training example's
  `preprocess` (`tests/test_staged_package.py::test_the_picture_is_prepared_by_the_training_examples_own_steps`).
  Its stages stay on the network's 224x224 grid with NO mapping back to the stored picture (§19): albumentations'
  `Resize` writes none, and none is guessed from two sizes.

### Evaluation

- **`SegmentationEvaluation` SCORES records and predicts nothing:** the stream it is given predicts (a `ModelPredict`
  step), so every model is evaluated the same way. It is no backend's evaluator — a backend's `test` task stays its own
  `@entrypoint`. Its numbers come from ONE pixel confusion summed over every record, never a mean of per-record
  scores; its means are torchmetrics' macro ones (`tests/test_segmentation_evaluation.py::TestTheNumbers`).
- **It is a `matrainer.evaluation.Evaluation`, tagged `role="evaluation"`:** the folder `<run>/evaluation/<name>/`,
  `summary.yaml`'s common part, `records.csv`, the record loop and the whole-folder write are matrainer's (its
  `docs/evaluation.md`); this class keeps only its settings, its scoring and its tables — never a folder constant, a
  CSV writer or a record loop of its own (`tests/test_segmentation_evaluation.py::TestTheFolderItWrites`).

### Sweep

- **`examples/sweep/sweep.yaml` is the 11-cell matrix, `all_backends.yaml` its overlay (§12);** the driver is
  `matrainer sweep backends|trackers|all examples/sweep/sweep.yaml` (`tests/test_sweep_config.py`).
- **In the overlay:** a framework block is restated in full (a scope block replaces, never merges); per-block
  metrics go in the runnable's kwargs (a key only the overlay adds lands last and wins); non-torch blocks need no
  nested `unet:`; tracker blocks use `!ref:experiment_name` / `!ref:run_name`; run outputs go under `./runs/`.
- **The keras row pins `KERAS_BACKEND=tensorflow`** (the spec's `env:`). `num_workers` stays non-zero so the fork
  path runs. Never hide a ragged column by trimming the report.

### Packaging and release

- **`pip install deltaid` installs no framework.** Every backend name is lazy through `_BACKEND_NAMES`, kept in step
  with the extras *(unpinned beyond the `release.yml` smoke test)*.
- **`fastcore<2` and `fastprogress<1.1` are upstream breaks, not hardcoded versions:** the symptoms are in
  `pyproject.toml`, their removal in the workspace `TASKS.md`.
- **Releases go through the hand-written `.github/workflows/release.yml`.** README links are absolute GitHub URLs
  (`tests/test_docs_links.py`); the newest CHANGELOG entry is the declared version (`tests/test_packaging.py`); the
  wheel ships the configs and graphs (`tests/test_wheel_ships_configs.py`).
- **No file names a private project or a company, and the docs name no project that depends on this one**
  (`tests/test_no_private_names.py`).

## Standing user rulings

- The framework axis is the training engines: one module per engine, as the table in "Structure" lists them. A new
  engine joins the list; it never replaces one.
- Each release raises every workspace floor, core and extras, to the newest release and runs the suite there; a
  dependent's next release raises its `deltaid>=` the same way.
- A packaged segmenter's stages stay on the network's grid. A frame-writing resize in training and the package, or a
  model that resizes inside itself, is a user decision (§19).
- `keras` unioning its four metric slots is final (§13).

## Working on it

- **Gates:** from this folder `../.venv/bin/isort .`, `../.venv/bin/black .`, `../.venv/bin/flake8`; mypy from the
  workspace root; `pytest` here. After touching an entry point: `uv pip install -e ./deltaid --no-deps` from the
  workspace root.
- **A suite skips without its extra** (fastai, huggingface, jax, mlx, tensorflow): install the extra before trusting
  a change there.
- **TF-engine tests skip unless Keras runs on TensorFlow:** run them with
  `KERAS_BACKEND=tensorflow pytest tests/test_tensorflow_segmenter.py`. CI does NOT run them, nor the fastai suite
  (its extra is not installed there) nor the mlx one (Apple silicon only).
- **CI (`.github/workflows/ci.yml`) runs `mypy .` here with only the extras of its install line:** every
  extra-gated import is listed in `[[tool.mypy.overrides]]`, and `warn_unused_ignores` fails a dead
  `# type: ignore` the workspace-root run passes. Reproduce CI in a clean Python 3.12 venv with CI's install line
  before pushing. `--cov-branch` is required (`tests/test_coverage_config.py`).
- **A new constructor param makes a consumer's generated segmentation example stale:** regenerate it in the same
  change.
