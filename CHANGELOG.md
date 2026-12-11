# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the versioning is
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- **`SegmentationEvaluation` is a `matrainer.evaluation.Evaluation`:** the folder, its summary's common part, `records.csv` and the
  whole-folder write are matrainer's, which owns the format; the folder written is unchanged. A record's `file` wrapped in a `Label` is now listed in `records.csv`; it was blank.

### Added
- **A U-Net segmenter as a model package with stages** — `deltaid/graphs/unet_segmenter.model.yaml` runs the
  segmenter on one record: the picture prepared by the training example's own steps (the same pixels), the
  segmenter, and its mask; beside them the logits and the encoder's deepest feature map. The record keeps the
  picture as stored. `examples/package_unet.yaml` writes it as a package declaring `model_input`, `feature_map`,
  `model_output` and `output`, all on the network's 224x224 grid: albumentations' resize writes no mapping back to
  the stored picture.
- **`SegmentationEvaluation`** — a segmenter scored on one evaluation set: the masks a stream predicted (a
  `ModelPredict` step) against their truth, summed into one pixel confusion, written to `<run>/evaluation/<set>/` as
  `summary.yaml` (mean IoU, mean Dice, pixel accuracy, time per record), `per_class.csv`, `confusion.csv`,
  `per_picture.csv` and `records.csv`. Its means equal torchmetrics' macro ones.

## [0.1.0a2] — 2026-11-26

### Changed
- **deltaid requires the newest workspace releases** — confluid 0.5.0 (was `>=0.3.1`), liquifai 0.4.0 (was
  `>=0.3.0`), loggair 0.3.0 (was `>=0.2.0`), recordstream 0.1.0a4 (was `>=0.1.0a2`) and matrainer 0.1.0a3 (was
  `>=0.1.0a1`), in the core and in every extra; the suite is tested against them.
- **The licence is now the PolyForm Noncommercial License 1.0.0** (`LICENSE`, `pyproject.toml`): free for personal, academic and other noncommercial use; commercial use needs a separate licence from the author. It was MIT; the versions released under MIT keep that licence.

### Models
- `FourierNeuralOperator` — a Fourier neural operator for any picture size (`width`, `modes`,
  `layers`, `patch_size`, `local_kernel`), for the lightning, torch and fastai backends.

## [0.1.0a1] — 2026-09-28

First public pre-release. The surface it ships:

### Backends
- **Eight training engines over one config**, each a runnable class behind its own extra:
  `LightningSegmenter` (`[lightning]`, the reference), `TorchSegmenter` (`[torch]`, a
  hand-written loop), `FastaiSegmenter` (`[fastai]`), `KerasSegmenter` (`[keras]`),
  `TensorFlowSegmenter` (`[tensorflow]`), `HuggingFaceSegmenter` (`[huggingface]`),
  `JaxSegmenter` (`[jax]`) and `MlxSegmenter` (`[mlx]`, Apple silicon). Each runnable dispatches
  on `task`: `fit` / `evaluate` / `test` / `predict`.
- **Backend-free core:** `import deltaid` loads no ML framework. Touching a backend that is not
  installed raises an `ImportError` naming the extra to install.

### Models
- `SegmentationModelPytorch` — every `segmentation_models_pytorch` architecture and encoder as
  configuration knobs (`arch`, `encoder_name`, `encoder_weights`).
- `HuggingFaceSegmentationModel` — any Hub semantic-segmentation checkpoint by name.
- The `deltaid.unet` package: one U-Net spec with five native implementations (`TorchUNet`,
  `KerasUNet`, `TensorFlowUNet`, `FlaxUNet`, `MlxUNet`) whose parameter counts are checked
  against the spec, for comparing engines on one network.

### Losses, metrics and results
- Registered segmentation losses and metrics per engine, per-split metric choices, mIoU and a
  per-class confusion matrix; `num_classes` resolved from the data (binary segmentation is
  `num_classes: 2`).
- Predicted masks streamed to the configured sink.

### Command line
- `deltaid train | evaluate | predict <config.yaml> [--framework <name>]` and
  `deltaid frameworks`; the same config also runs under `recordstream run`.
- An end-to-end example on Oxford-IIIT Pet (`examples/train_unet_oxford_pets.yaml`) and a sweep
  that runs one config under every backend.
