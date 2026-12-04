# Deltaid — architecture decisions

Short records of *why* each mechanism exists, in the workspace format:
**Context → Decision → Consequences → Example → What you may change**.

The user-facing surface — how to write a config, wire a loss, pick an architecture — lives in
[`README.md`](../README.md). `AGENTS.md` is the agent-facing rulebook. This file answers "why does
this module/mechanism exist at all?", which neither of those does.

---

## 1. One model wrapper, not one per architecture

**Context.** A wrapper per smp architecture (`DeepLabV3PlusModel`, `UNetModel`, …) differs from its siblings in one
line of body: `DeepLabV3Plus(...)` versus `Unet(...)`. Constructor, lazy build, checkpoint handling and `forward` are
identical. Comparing two architectures then means editing the config's `!class:` tag, which can silently drop sibling
keys and is not a choice a form or a picker can offer.

**Decision.** ONE wrapper, `SegmentationModelPytorch`, over `smp.create_model(arch, ...)`. The architecture is a
constructor knob typed as a closed `Literal` (`SegmentationArchitecture`); the runtime tuple
`SEGMENTATION_ARCHITECTURES` is `get_args()` of that Literal, not a second hand-written list.

**Consequences.**

- Twelve architectures are one string apart.
- The type is closed, so confluid's pydantic pass rejects a typo at construction and lists every valid value, earlier
  and clearer than smp's own `KeyError`. Form generators render an enumerated widget.
- A `Literal` cannot be built at runtime and still be a type, so the list is written out. An smp release that adds an
  architecture would leave it unofferable, and one that removes an architecture would leave a choice that fails at
  build time. `tests/test_smp_model.py` asserts the Literal equals `smp.MODEL_ARCHITECTURES_MAPPING` both ways.
- `solidify()` keeps its own `arch` guard: `configure()` and a plain setattr both bypass the constructor check.

**Example.**

```yaml
model: !lazy:deltaid.SegmentationModelPytorch
  arch: deeplabv3plus      # the ONLY line that differs from a U-Net run
  encoder_name: resnet34
  encoder_weights: imagenet
```

**What you may change.** Adding an smp architecture: extend the Literal, and the test tells you if you forgot. A model
that is *not* an smp model (a Hub checkpoint, a hand-written net) is a different wrapper at the top level, not an
`arch` value.

---

## 2. The spatial-size rule belongs to smp

**Context.** A wrapper `forward` that raises when `H % 32 != 0` looks helpful: a clear error at the boundary instead of
a confusing one deep inside the decoder. It is wrong for two reasons, both measured against smp 0.5:

1. `requires_divisible_input_shape` is per architecture. `Unet` sets it `False` and pads internally, so 60×60 is valid
   input, which a hardcoded check refuses.
2. The divisor is the encoder's `output_stride`, not the constant 32.

The bug is invisible while only DeepLabV3+ is wrapped and appears as soon as `arch` is a knob (§1).

**Decision.** `forward` validates only what smp does not, 4-D-ness and the channel count, and lets
`SegmentationModel.check_input_shape` enforce the stride rule.

**Consequences.** smp's message also names the padded size to use; a reimplementation would have to duplicate it.

**Example.**

```python
SegmentationModelPytorch(arch="unet", ...)(torch.zeros(2, 3, 60, 60))          # fine — Unet pads
SegmentationModelPytorch(arch="deeplabv3plus", ...)(torch.zeros(2, 3, 60, 60)) # RuntimeError, from smp
```

**What you may change.** Add a check here for anything smp does *not* cover. Do not re-add a divisibility check in any
form.

---

## 3. Segmentation added ONE primitive to the data engine

**Context.** A segmentation target is an image whose pixels are class ids. Getting one from a Hugging Face dataset into
a loss means: decode the PNG, make it an int64 array, remap the ids if the scheme is 1-based, resize it *together with*
the photo, drop the source column, stack the batch, read it back with the right dtype. The tempting shape is a deltaid
module that does all of it.

**Decision.** Exactly one new op in the data engine, `recordstream.ops.image.ConvertToMask` (the segmentation
counterpart of `ConvertToImage`), and nothing in deltaid. Every other step is an op that already existed:

| step | who does it |
|---|---|
| mask-bearing field → int64 `Mask` | `ConvertToMask` — **the one addition** |
| remap ids (1-based trimap → 0-based) | `FormulaOp(field="mask", formula="a - 1")` |
| resize image AND mask together | a bare `albumentations` transform, via the op-family dispatch |
| drop the source column | `DropField` |
| stack the batch | `collate_records` |
| read it back as int64 | `batch_tensor(..., dtype=torch.int64)` |
| derive the class count | `num_mask_classes` |

**Consequences.**

- The op's `output` defaults to `"mask"`, and that is load-bearing: it is albumentations' own key, so the engine's
  dispatch hands a transform both `image` and `mask` in ONE call, one joint draw moves them together, and the `Mask`
  type survives the re-wrap. Any other default would force a rename op into every config.
- The op reads through `item_value`, not `item_data`: a source that does not know a column is a mask ships it as a
  `Label`, which `item_data` hands straight back.
- `ConvertToMask` has **no** remap, dtype or offset knob. Each would restate an existing op, and the config reads
  better with the steps named.

**Example.** The `preprocess` block of
[`examples/train_unet_oxford_pets.yaml`](../examples/train_unet_oxford_pets.yaml), of which one step is
segmentation-specific:

```yaml
preprocess:
  - !class:recordstream.ops.image.ConvertToMask
    field: segmentation_mask
    output: mask
  - !class:recordstream.ops.formula.FormulaOp
    field: mask
    formula: a - 1
```

**What you may change.** A new *shape* of target (instance masks, panoptic) is a new engine primitive plus a branch
here. It is not a reason to grow knobs on this op.

---

## 4. `num_classes` has four sources, in a deliberate order

**Context.** A classification project derives its class count by walking the label column: cheap, a label is one
integer. A segmentation label is an `[H, W]` array, so the same walk decodes every mask in the split. And the count is
usually *known*: it is a property of the label scheme (a trimap has three classes), not of the data.

**Decision.** Resolve in order: concrete model head → explicit `num_classes:` → a `!lazy:` model's pinned kwarg →
`recordstream.num_mask_classes(train_set, target_key)`. The last step logs what it is doing at INFO. Evaluation never
reads the data: it reads the model's head (on jax and mlx the first three sources, §15).

**Consequences.**

- A live model's head is authoritative: metrics sized against anything else score the model against a head it does not
  have.
- The expensive walk is last, and announced, so an operator sees why the run paused.
- An eval split may be a subset whose masks never show the last class; reading it would silently shrink the metrics.
- `num_mask_classes` is a separate function from `recordstream.num_classes`, not a widening of it. That one rejects a
  non-scalar target on purpose, so a classification run handed arrays fails loudly instead of miscounting.

**Example.**

```yaml
num_classes: 3    # pet / background / boundary — stated, because the scheme says so
```

Omit it and the log reads `Deriving num_classes from the 'mask' column (a full pass over the masks)...` followed by
`Derived num_classes=3 from the mask column.`

**What you may change.** The order. Do not make the walk cheaper by sampling: a class that appears in one image is
exactly the case a partial walk gets wrong, silently. Pin:
`tests/test_lightning_segmenter.py::TestNumClassesResolution`.

---

## 5. Why deltaid looks like the classification project

**Context.** The two projects solve different tasks, and copying another project's structure is usually a smell.

**Decision.** Mirror it deliberately: the same CLI (three verbs plus a `--framework` flag from a `FRAMEWORKS` table),
the same lazy `_BACKEND_NAMES` map, the same entry point per registering module, the same sentinel defaults resolved
at `initialize()`, the same `trackers:`-only output wiring (§17), the same per-split metric slots (§13), the same
config layout (framework-specific keys as top-level siblings).

**Consequences.**

- A lesson learned once holds in both. One case: a CLI verb built with `flow_mode="auto"` drops every top-level config
  key silently, so `train_set` becomes `None` and surfaces much later as a failure to derive `num_classes`. Both
  projects get the fixed verbs from one place, `matrainer.cli`.
- An operator moving between tasks writes the same config and runs the same commands.
- What never differs between the tasks is not copied: the trainer machinery, the CLI factory and the metric-slot rule
  are matrainer's (§15). This project holds its task half only.

**Example.** The whole of the CLI that is this project's own (`deltaid/cli.py`):

```python
FRAMEWORKS: Dict[str, Framework] = {
    "lightning": Framework("PyTorch Lightning — the reference backend ...", "deltaid.torch_segmentation"),
    "jax": Framework("JAX — a jitted optax loop over a Flax model ..."),     # no registrations (§7)
}
app = make_trainer_app(name="deltaid", description="...", frameworks=FRAMEWORKS, verb_docs={...})
```

**What you may change.** Diverge where the TASK differs: the target contract (§10), the metric defaults, the
`num_classes` derivation (§4). Do not diverge on the CLI, the config layout or the discovery tags.

---

## 6. One shared U-Net, apart from the zoo wrapper

**Context.** §1 made the model a knob over `segmentation_models_pytorch`: twelve architectures over ~800 encoders.
That is right for real work and wrong for a cross-framework comparison, because **smp is torch-only**. A different
library per framework would compare different *networks* while claiming to compare *frameworks*.

**Decision.** A second kind of model, in its own package. `deltaid/unet/spec.py` states ONE U-Net in prose and
constants, and each framework implements it natively: `torch_unet.py`, `keras_unet.py`, `tensorflow_unet.py`,
`flax_unet.py`, `mlx_unet.py`. The spec **derives** `trainable_parameter_count` from the architecture, and every
implementation is checked against that derivation.

**Consequences.**

- The two kinds are told apart by what they wrap and where they live: a zoo wrapper reaches somebody else's weights
  and stays at the top level; a spec implementation wraps nothing and lives in `unet/`. Their knobs differ accordingly
  (`encoder_weights` vs `widths`).
- The derived count is the only thing holding the implementations together: the layer *order* is prose, because
  different APIs cannot share code. An implementation is checked against a CLAIM, not against whichever one was
  written first. All five report **488,739** for 3 classes, and agree under custom `widths`.
- **Excluding batch-norm's running statistics takes a different mechanism in every framework.** torch holds them as
  buffers (`requires_grad` filtering); Keras as non-trainable weights (`trainable_weights`); raw TensorFlow as
  `trainable=False` variables; Flax as `nnx.BatchStat`, another variable type in the same state tree (count
  `nnx.Param` only); MLX keeps them in the SAME parameter tree as the weights, so there the exclusion is a NAME
  filter. Without that last one the five-way match silently breaks.
- **Three spec choices exist for portability, not quality:**
  - upsampling is parameter-free NEAREST: a learned `ConvTranspose2d`'s parameter count and output size depend on
    padding conventions that differ between frameworks;
  - `H`/`W` must be divisible by `2 ** len(widths)`, stated as `size_divisor()` because it follows from `widths`;
  - the `input_shape` knob is `(H, W, C)` in *every* implementation, even torch's, whose tensor is NCHW: one config
    line drives any of them and only `C` reaches the count.
- `unet/__init__.py` **imports nothing**: `deltaid/__init__.py` resolves every backend name lazily, and re-exporting
  the implementations would import torch, keras, flax and mlx as soon as anything under the package was touched,
  the dependency-free `spec.py` included.

**Example.**

```python
from deltaid.unet.spec import trainable_parameter_count
from deltaid.unet.flax_unet import FlaxUNet
from deltaid.unet.mlx_unet import MlxUNet
from deltaid.unet.torch_unet import TorchUNet

assert (
    trainable_parameter_count(3)
    == TorchUNet(num_classes=3).parameter_count   # buffers excluded by `requires_grad`
    == FlaxUNet(num_classes=3).parameter_count    # `nnx.Param` only — BatchStat is another type
    == MlxUNet(num_classes=3).parameter_count     # running stats excluded BY NAME
    == 488_739
)
```

**What you may change.** Add an implementation; the derivation tells you if it disagrees. Changing `ENCODER_WIDTHS` or
the layer order changes the CLAIM: every implementation moves with it, or the comparison stops meaning anything. Pin:
`tests/test_unet_spec.py`.

---

## 7. Eight loops over one config — and what each backend does *not* have

**Context.** "Swap the runnable, keep the config" is easy to assert and hard to keep true. Eight backends run the same
YAML; the question is what each one cannot do, and whether it says so.

**Decision.** Each backend declares what its engine lacks instead of emulating it.

| backend | the loop | the model | what it does not have |
|---|---|---|---|
| `lightning` | `pl.Trainer` | zoo or `TorchUNet` | — (the reference) |
| `torch` | written out | zoo or `TorchUNet` | Trainer slot, callbacks, distributed strategy |
| `fastai` | `Learner` | zoo or `TorchUNet` | per-split metrics on a fit (the union, §13); torchmetrics |
| `keras` | `model.fit()` | `KerasUNet` | per-split metrics (the union, §13); channels-first batches |
| `tensorflow` | `tf.data` + `GradientTape` | `TensorFlowUNet` | any engine but TensorFlow; channels-first batches |
| `huggingface` | `transformers.Trainer` | a Hub checkpoint | a loss slot, training metrics, registrations |
| `jax` | `nnx.jit` + optax, traced once | `FlaxUNet` | `!class:` losses, metrics and optimizers; a callback class |
| `mlx` | written out | `MlxUNet` | the same as `jax` |

**Consequences.**

- **`torch` has no `lightning:` slot, no callbacks and no distributed strategy.** Multi-GPU is what Lightning is for;
  a half-`Trainer` here would be a worse one. What it gains: a knob that only worked *because* Lightning implemented
  it shows up at once.
- **`fastai` restates `metrics:` as names.** The shared key is a torchmetrics template *mapping*, and a `Learner`
  cannot consume one. This is the general shape of a backend override: not "this backend prefers other metrics" but
  "this engine speaks another metric vocabulary".
- **`keras` can only UNION its four metric slots, and that is final** (user ruling). Verified against Keras 3.15.1:
  `Model.compile` takes `metrics` and `weighted_metrics` (about sample weights) and nothing phase-scoped; the set
  lives in ONE `CompileMetrics` container; `Model.metrics` is a read-only property. So a metric wired to
  `val_metrics` is computed on training too. Widening is the honest failure: a metric that appears where it was not
  asked for is noise, a DROPPED one is a wired metric that silently reports nothing. `matrainer.metric_slots` has two
  functions for this split: `merge_metric_specs` for a loop the caller owns, `union_metric_specs` for an engine that
  cannot be told to narrow.

  Rejected: swapping `model._compile_metrics` for a fresh `CompileMetrics` in a callback's `on_test_begin` /
  `on_test_end`. It narrows correctly (measured: a val-only metric appeared as `val_only_val` and not on training),
  but reaches into `keras.src.trainers.compile_utils` and a private attribute for a cosmetic gain. **The supported
  way to narrow is `--framework tensorflow`**: the same Keras losses and metrics over a loop that merges per split.
- **`tensorflow` is a SIBLING of `keras`, not a subclass**, because it *narrows a precondition*: matrainer's
  `TensorFlowRunnable._require_tensorflow_backend()` raises where a `KerasSegmenter` runs fine, and a picker offering
  "any KerasSegmenter" would hand out something that cannot run. It owns what Keras 3 does not expose: `tf.data`,
  traced `GradientTape` steps (which is what makes `jit_compile` a knob), the epoch loop, the SavedModel export.
- **`huggingface` has no loss slot.** The model computes its own loss, so a config has nothing to wire and
  `FRAMEWORKS["huggingface"].registrations` is `None`.
- **`jax` and `mlx` have no registrations module either, for another reason:** optax and `mlx.nn.losses` ship plain
  FUNCTIONS. There is no class for a `!class:` tag to resolve or for confluid's registry to tag, so a loss is named
  (`"softmax_cross_entropy_with_integer_labels"`, `"cross_entropy"`). Hence `registrations` is nullable, not a
  boolean. Neither framework ships a callback protocol, so `callbacks:` holds a plain callable invoked as
  `callback(epoch, logs)`.
- **`ignore_index` is applied in `_loss_fn` on jax and mlx**, because neither framework's loss takes one. The
  per-pixel loss is masked and the mean is over the VALID pixels; dividing by the full pixel count would shrink the
  loss in proportion to how much of the image is void, a silent, image-dependent learning-rate change.
- optax ships optimizer FACTORIES (`optax.adam(lr)`) and `mlx.optimizers` ships CLASSES: the name is *called* in one
  and *instantiated* in the other.
- **Two upstream limits have config answers, not code ones.** `keras.metrics.MeanIoU` on the **torch** engine
  scatters once per PIXEL through a Python loop (`keras/src/backend/torch/core.py`): measured ~160 s per 8x224x224
  batch against 0.009 s on TensorFlow. `_check_compiled_metrics` warns and names the fix; it does not substitute a
  cheaper metric, because a default that changed with the engine would break the one claim the project makes. And
  SegFormer's *backward* pass does not run on Apple's MPS accelerator (same forward and backward: `loss=1.1024` on
  CPU, `view size is not compatible…` on MPS), so the example config pins `use_cpu: true` in its huggingface block.

**Example.** The whole `torch` block in the example config:

```yaml
torch: !scope:framework=torch
  runnable: !class:deltaid.TorchSegmenter
    device: auto
```

**What you may change.** Add a backend: add its row to `FRAMEWORKS`, `_BACKEND_NAMES`, the extras, the entry points
and the example config, and let the fleet tests (`tests/test_tracking_parity.py`, `tests/test_sweep_config.py`) tell
you what you forgot. Do not give a backend a knob its engine cannot honour.

---

## 8. The fork hazard segmentation found

**Context.** `deltaid train --framework fastai` died with `DataLoader worker exited unexpectedly`: no Python
traceback, nothing in the log. The same config trained under `lightning` and `torch`, and under `fastai` with
`num_workers: 0`. There were **two** independent hazards, and fixing the first was not enough:

1. `import fastai` sets the multiprocessing start method to **`fork`**, process-wide. A forked child that is the first
   to touch a lazy source runs the download there and reaches `_scproxy` / CoreFoundation, which is not fork-safe.
2. albumentations runs on OpenCV, whose thread pool is not fork-safe either. With the source warmed and the pool live,
   the worker still SIGSEGVs (measured).

A classification config resizes with `ConvertToImage` (PIL). A per-pixel task must resize the image and its mask in
one joint draw, which only a bare albumentations transform does, so segmentation was the first to put cv2 on the
worker path.

**Decision.** Both causes are fixed upstream, in the data engine: `recordstream.ensure_materialized` warms the source
in the parent, and recordstream calls `cv2.setNumThreads(0)` the first time it invokes an albumentations op. Every
wired split of every backend goes through one helper, `_prepare()`, inherited from matrainer's `TrainerRunnable`.

**Consequences.** The guard is in one place, not at each call site, and a new backend gets it by calling `_prepare`
on its splits (`tests/test_tracking_parity.py::test_every_backend_warms_its_sources_before_forking`).

**Example.**

```python
# matrainer.runnable.TrainerRunnable
def _prepare(self, source):
    return prepare_record_dataset(source)   # recordstream: ensure_materialized(ensure_record_dataset(source))

# deltaid.segmentation_base.SegmentationBase._initialize_fit — every split, every backend
self.train_set = self._prepare(self.train_set)
self.val_set = self._prepare(self.val_set)
self.test_set = self._prepare(self.test_set)
```

**What you may change.** Nothing here. Do **not** answer a recurrence with `num_workers: 0`: that avoids the fork
instead of the bug, and turns a deterministic crash into one that looks flaky.

---

## 9. A raw-TensorFlow module may not touch `tf.initializers`

**Context.** `TensorFlowUNet` is the shared spec written in raw `tf.nn` ops; that is its reason to exist beside
`KerasUNet`, which runs on whichever engine Keras is bound to. Building its weights with
`tf.initializers.GlorotUniform` looks like TensorFlow and is not. From TF 2.16 on, `tf.keras` **is** Keras 3, so
`tf.initializers.GlorotUniform` is `keras.initializers.GlorotUniform` (`is`-identical, measured). In a process where
Keras is bound to the **torch** engine (the default where torch is installed: `recordstream.keras` picks the first
engine installed) it returns a **torch tensor**, and `tf.Variable` dies converting an MPS tensor to numpy. The same
file passes alone and fails after any Keras test has run.

**Decision.** Compute Glorot-uniform weights locally from `tf.random.stateless_uniform`, and treat every `tf.keras` /
`tf.initializers` / `tf.losses` / `tf.metrics` reach-through as a Keras import in disguise.

**Consequences.** `stateless_uniform` is also the better primitive: the stateful `tf.random.uniform` reads a GLOBAL
seed another library can move, so a `seed:` knob would not reproduce (§16).

**Example.**

```python
def _glorot_uniform(shape, seed):
    receptive_field = int(shape[0]) * int(shape[1])
    fan_in, fan_out = int(shape[-2]) * receptive_field, int(shape[-1]) * receptive_field
    limit = (6.0 / float(fan_in + fan_out)) ** 0.5
    return tf.random.stateless_uniform(shape, seed=(seed, 0), minval=-limit, maxval=limit, dtype=tf.float32)
```

**What you may change.** The initializer, if the spec stays comparable: `spec.trainable_parameter_count` pins the
parameter COUNT, not the distribution. Do not reach back into `tf.initializers` for brevity.

---

## 10. Binary segmentation is `num_classes: 2`

**Context.** The target contract is `[N, C, H, W]` logits against an int64 `[N, H, W]` class-id mask, which covers
binary as `C = 2`. smp's losses also offer `mode="binary"`, which expects a single-channel `[N, 1, H, W]` prediction.
Does that earn a branch here?

**Decision.** No. There is ONE target contract; binary is `C = 2`, and what a binary setup buys is reached with a
config knob.

The trap `mode="binary"` avoids is real. On a mask with ~2% foreground, for a model that predicts **nothing but
background**:

| | value |
|---|---|
| `DiceLoss(mode="multiclass")` | **0.5052** — the background's perfect score halves it |
| `MulticlassJaccardIndex(average="macro")` | **0.4897** — the same dilution |
| `DiceLoss(mode="multiclass", classes=[1])` | **0.9999** |
| `DiceLoss(mode="binary")` | 0.9899 |
| `MulticlassJaccardIndex(average=None)` | `[0.9795, 0.0]` |

So `mode="binary"` buys **not scoring the background**, and `classes=[1]`, smp's own knob, buys exactly that from the
contract that exists.

**Consequences.**

- The per-class vector names the failure outright, and the per-class report renders worst-first, so the `0.0` is the
  first row a reader sees.
- A `[N, 1, H, W]` branch would cost a second target shape (`batch_tensor` and every backend's `_to_arrays` grow a
  case), a second loss family, a second metric family (`Binary*` beside `Multiclass*`) and a second prediction
  contract, eight backends wide, to reach a number the one contract already reaches.

**Example.**

```yaml
num_classes: 2

loss_fn: !class:DiceLoss@framework=torch
  mode: multiclass
  classes: [1]              # the background is not averaged in

val_metrics:
  iou_per_class: !lazy:torchmetrics.classification.MulticlassJaccardIndex
    average: null
```

**What you may change.** Nothing about the shape. A task that needs single-channel outputs (a regression head, a
distance transform) is a different target TYPE and belongs in the record model upstream, not in a `mode:` knob on the
segmenter. Pin: `tests/test_binary_segmentation.py`.

---

## 11. One name per quantity, on all eight backends

**Context.** A `Tracker` records the key it is handed, verbatim. So the names in a tracker are whatever the training
engine called them, and the eight engines call the same quantities eight ways: `loss` / `val_loss` (keras, jax, mlx),
`train_loss` / `valid_loss` plus **unprefixed validation** metrics (fastai), `train_*` / `eval_*` (a
`transformers.Trainer`), `train/loss` / `val/loss` (lightning, torch), and `train/loss_epoch`, because Lightning
appends a suffix when one name carries both a step and an epoch series. Two runs of one config on two backends could
not be read side by side, which is the one thing this project exists to make possible.

**Decision.** Each backend translates out of its engine's vocabulary at the boundary, on the way to a tracker and to
the metrics sidecar, through `matrainer.MetricNames` (matrainer's `docs/architecture.md` record 6), declaring its own
`source`. The canonical target is `<split>/<name>`, `split ∈ {train, val, test}`. The table lives in matrainer because
the classification project needs the identical one on the identical engines, and a copy in each would drift.

**Consequences.**

- Every backend records `train/loss`, `val/loss` and `val/<metric>`. The per-class text and figure channels carry the
  same prefix, so `val/iou_per_class` means one thing across the fleet.
- The Lightning base's `training_step` logs the loss twice, as `train/loss` (`on_epoch`) and `train/loss_step`
  (`on_step`, `prog_bar`). The per-step series stays: nothing else shows the loss moving within an epoch.
- The jax and mlx reporting hooks (`_split_scores`, `_report_vectors`) take a `split`, not a free-text prefix, because
  the same value reaches the per-class TEXT channel: a prefix that is not a split would rename a table nobody else
  renames.
- The Hugging Face base evaluates the held-out split with `metric_key_prefix="test"`. Left at HF's `eval` default the
  held-out scores would land in the columns a validation pass fills.
- The Keras and TensorFlow bases translate `_computed_metrics` and leave `_history` alone: the history is Keras' own
  object, and a wired `EarlyStopping(monitor="val_loss")` must keep finding the name Keras gave it.
- Every backend has a `metric_names:` constructor slot, so one top-level key reaches all eight, including `target:`,
  which records the whole fleet in another engine's spelling.

**Example.**

```yaml
metric_names: !class:matrainer.MetricNames     # optional; the default is <split>/<name>
  renames: {jaccard_coeff_multi: mean_iou}     # an engine-generated name (fastai's), never a user's
```

```python
# what each backend hands the trackers, after translation
{"train/loss": 0.79, "val/loss": 0.75, "val/mean_iou": 0.35}
```

**What you may change.** A ninth backend declares the slot and reports through `as_metric_names(self.metric_names)`,
pinned by `tests/test_tracking_parity.py`. Do NOT translate a name the user wrote in a config, and do not push the
translation into `Tracker.log_metrics`: a tracker cannot know which engine or which split produced a bare key.

---

## 12. The sweep is an overlay, and the model is a second dimension

**Context.** §6, §7 and §11 claim that eight backends run one config, record one vocabulary and train one U-Net. Each
claim checked one backend at a time cannot show what only a comparison shows: a metric under two names, a column one
engine leaves blank, a block that resolves to the wrong runnable under the right name. A second config with every
backend written out would duplicate the dataset, the trimap handling, the joint resize and every framework block, and
drift from the example.

**Decision.** `examples/sweep/` is an OVERLAY plus a MATRIX, walked by `matrainer sweep`.

- `all_backends.yaml` `include:`s the example and overrides only what a sweep needs: a `tracker` dimension whose
  blocks take their names from the run through `!ref:`, one metric vocabulary, and the two blocks whose output paths
  move under `runs/` (the TensorFlow SavedModel export and the Hugging Face `Trainer`'s `output_dir`).
- The **model is a dimension**, `!scope:model=unet`, and that block lives in the EXAMPLE: the shared spec is worth
  reaching on a default checkout, not only under a sweep. It lets the three torch backends train the same 488,739
  parameters as the other five.
- `sweep.yaml` declares the matrix: the eleven cells, the trackers, and the keras row's engine pin.
- The driver, the experiment name `<date>_<N>` (N counted from the TRACKER) and the report are matrainer's (its
  record 8): each is a query against a tracker, nothing segmentation knows about.

**Consequences.**

- Three composition rules are load-bearing, each measured:
  1. A scope block REPLACES, never merges: `include:` deep-merges *mappings*, and a `!scope:` parses to a
     `ScopeBlock`. A block restating one key discards the runnable and the model with it.
  2. A deep-merged key keeps its ORIGINAL POSITION, so a key only the overlay introduces is appended last and wins
     over any block the example declared. That silently replaced the fastai block's metric list with a torchmetrics
     mapping; per-block metrics therefore go in the runnable's constructor kwargs, where a broadcast cannot reach.
  3. The five non-torch blocks need no nested `unet:` block: each wires its implementation unconditionally.
- **The keras row pins `KERAS_BACKEND=tensorflow`** (its `env:` in `sweep.yaml`): on the torch engine `MeanIoU` takes
  ~160 s per batch (§7) against a 0.37 s model step, so an unpinned row does not look slow, it looks hung. The pin
  also leaves the `keras` and `tensorflow` rows differing in one thing, the loop.
- **`num_workers` is NOT dropped to 0**: §8's fork hazard lives in a DataLoader worker, and a single-process sweep
  would stop exercising the one path whose failure is a SIGSEGV with no traceback.
- fastai names mean IoU `jaccard_coeff_multi`; `metric_names.renames` carries it into the shared column (§11).
- The tests are CONFIG-level (`tests/test_sweep_config.py`): a machine need not carry all eight frameworks, and an
  import-based check would silently reduce to whichever extras are installed.

**Example.**

```bash
matrainer sweep backends examples/sweep/sweep.yaml --tracker csv --save-dir ./runs --epochs 1
# ==> lightning_zoo    ok   (56s)
# ==> lightning_unet   ok   (62s)
# ...
# Wed_Aug_5_2026_2 — 11 ok, 0 failed
#
# | run            | val/loss | val/mean_iou | val/pixel_acc | train/loss | train/mean_iou |
# | lightning_unet |   1.0540 |       0.2958 |        0.5544 |     1.1423 |         0.1859 |
# | torch_unet     |   1.0540 |       0.2958 |        0.5544 |     1.1423 |         0.1859 |  <- the claim
```

**What you may change.** A ninth backend adds a row to `MATRIX` in `tests/test_sweep_config.py` (which asserts the
matrix covers every backend the CLI advertises) and a `frameworks:` row in `examples/sweep/sweep.yaml`, naming its
`requires:` import probes and any `env:` it must pin. Wire an engine-specific metric to look at THAT backend; leave it
out to compare backends. The report renders the union either way. Do NOT resolve a ragged column by making the report
hide it: a column one engine fills is honest, a silently dropped one is not.

---

## 13. Every split is scored, and where that is not free

**Context.** In the sweep's table (§12) the training columns were mostly empty, and each absence had a sentence in the
code that described THIS PROJECT'S LOOP as though it described the engine:

- *"the training pass computes the LOSS and nothing else"* (jax, mlx). `nnx.value_and_grad` takes `has_aux=True`, and
  MLX differentiates the FIRST element of a returned tuple, so the logits the gradient was taken through come back
  beside the loss: `(loss, outputs), grads = nnx.value_and_grad(forward, has_aux=True)(model)`.
- *"a `Learner` computes its metrics on the validation pass only"* (fastai). That is fastai's DEFAULT:
  `Recorder.__init__` takes `train_metrics=False`.
- Lightning logged per-BATCH values with `on_step=True`, and `log_every_n_steps` (50) drops a series shorter than the
  interval.

**Decision.** All eight backends serve the per-split slots, in three groups. The group is a property of the ENGINE:

| group | backends | why |
|---|---|---|
| each split separate | `lightning`, `torch`, `tensorflow`, `jax`, `mlx` | the loop is ours |
| the union | `keras`, `fastai` (fit) | ONE metric list, reported on both passes (keras: final, §7) |
| `val` + `test` only | `huggingface` | `compute_metrics` is an EVALUATION hook |

The training metrics are scored from the logits the gradient step already produced. **Never from a second eval-mode
pass**: that costs a forward pass AND measures a different network (dropout, batch norm), so an expected train/val gap
would read as a bug.

**Consequences.**

- The Lightning base's `training_step` UPDATES only; `on_train_epoch_start` resets and `on_train_epoch_end` reports,
  as the eval hooks do. A per-class VECTOR is therefore wirable on the train split
  (`tests/test_lightning_segmenter.py::TestTheTrainingSplitReducesOncePerEpoch`).
- The union is the honest failure when narrowing is impossible: a metric wired to `val_metrics` is computed on
  training too. Dropping a wired metric is a bug nobody can see; an extra column is noise a reader skips.
- fastai's fit path turns `Recorder.train_metrics` on, so its columns are `train_<m>` / `valid_<m>`. An UNPREFIXED
  column means the `validate()` path.
- How a split's values are AGGREGATED is §14.

**Example.**

```yaml
metrics:                       # every split
  mean_iou: !lazy:torchmetrics.classification.MulticlassJaccardIndex { average: macro }
val_metrics:                   # validation only — and on keras/fastai, widened to training too
  iou_per_class: !lazy:torchmetrics.classification.MulticlassJaccardIndex { average: null }
```

**What you may change.** A ninth backend declares all four slots, picks its group by what its engine can honour, and
says so in its constructor docstring. Do not offer a slot the engine cannot compute: accepting a wired set and never
calling it is the failure the per-split slots exist to remove.

---

## 14. One aggregation across eight engines

**Context.** The backends did not agree on how a metric is AGGREGATED over a split. `lightning` / `torch` use
torchmetrics, which accumulates across batches and reduces once. `jax` and `mlx` computed a value per batch and
averaged the batches. For mean IoU those are different numbers: a class absent from a batch is SKIPPED by that batch's
mean, not scored 0, so batches with fewer classes are over-weighted and the result moves with the batch size (10
classes at accuracy 0.7 against an exact 0.5922: 0.6164 at batch 4, 0.5798 at batch 32).

Measured on the example's 64-row validation split through the jax loop, the gap was 1.4e-5 (accumulated 0.104803,
batch-averaged 0.104790): eight batches of eight 224x224 images each hold all three classes in similar proportions.
The gap opens when batches DIFFER in the classes they hold, the ordinary case with more classes, smaller batches or
sparse ones, and nothing in a config tells a reader which regime they are in. Hence a structural fix, not a
measurement per dataset.

**Decision.** `jax`, `mlx` and `huggingface` accumulate a `C×C` confusion matrix per split and reduce ONCE, with
`matrainer.metric_functions` (`accumulate_confusion` with an `ignore_index`, `overall_accuracy`, `iou_per_class`,
`mean_iou`). No backend holds a private numpy / `jnp` / `mx` implementation.

The partition is by NAME and happens BEFORE resolution: only a named metric (a key of the backend's `_METRICS`) can be
confusion-based, because nothing here can know what a user-supplied callable would want accumulated. A callable keeps
the `(logits, labels, ignore_index)` protocol and its per-batch mean.

**Consequences.**

- `huggingface` always gathered the whole split: `batch_eval_metrics` is False by default, so a `Trainer` calls
  `compute_metrics` once (verified). What the shared functions buy there is that two implementations cannot drift,
  plus `iou_per_class`.
- **One line is engine-specific and silent when wrong.** `accumulate_confusion` argmaxes the LAST axis, so the
  huggingface backend moves the channel axis of its `[N, C, H, W]` logits last (`np.moveaxis(upsampled, 1, -1)`).
  Without it the model is scored against its own WIDTH: a plausible number, no error. Pinned with a non-square map,
  because `H == W` would still run.
- The property the tests pin is **batch-size independence**: the same model over the same rows at two batch sizes
  gives one number, driven through the real epoch loop (`::test_the_metric_does_not_depend_on_the_BATCH_SIZE` in
  `tests/test_jax_segmenter.py` and `tests/test_mlx_segmenter.py`). The arithmetic's agreement with torchmetrics is
  matrainer's to pin.
- The torch backends are the reference the others match.

**Example.** `JaxSegmenter`'s split-state hooks, called by matrainer's loop:

```python
def _new_split_state(self, split):
    confusion, batchwise = self._partition_metrics(split)          # by NAME, before resolution
    matrix = zero_confusion(self.num_classes) if confusion else None
    return {"confusion": confusion, "batchwise": batchwise, "matrix": matrix, "sums": {}, "batches": 0}

def _score_batch(self, state, outputs, arrays, split):
    accumulate_confusion(state["matrix"], np.asarray(outputs), np.asarray(arrays[1]), self.ignore_index)

def _split_scores(self, state, split, step=None):
    return {name: reduce(state["matrix"]) for name, reduce in state["confusion"].items()}   # ONCE
```

**What you may change.** A new named metric is an entry in the backend's `_METRICS` and a reduction in
`matrainer.metric_functions`, never a per-batch function averaged by the loop. A metric that cannot come from a
confusion matrix stays a callable and is batch-averaged; that is a fact about the metric, not a shortcut. Do NOT keep
a running mean of per-batch values to save the accumulation: that is the defect this record closes.

---

## 15. Every backend runs on the shared trainer bases

**Context.** The task projects were a mirror of each other: the same merged train / evaluate / test / predict runnable
per engine, the Lightning modules 40–61% byte-identical ACROSS projects (tracker wiring, trainer construction, step
skeletons, epoch reporting, sidecars, outputs), and the task logic near-identical WITHIN a project across its engines.
Every rule that kept the engines in agreement had to be held by per-module source-pattern tests.

**Decision.** The trainer machinery is matrainer's (its `docs/architecture.md` record 9): a neutral abstract API
(`TrainerRunnable`), family layers that pin the framework types, and one machinery base per engine. This project keeps
its task half, written once for the engine fleet, and each concrete class is task hooks + a machinery base + its own
full flat constructor (the surface confluid's introspection reads).

Which hooks class and which base each backend combines is the table in [`AGENTS.md`](../AGENTS.md), "Structure".
What stays here, per engine, because it is the task's:

- fastai: its vocabulary as hooks — `CrossEntropyLossFlat(axis=1)` as the default loss, the name-resolved metrics, the
  `pixel_accuracy` alias.
- huggingface: the upsample of the logits inside the metrics hook, the int64 mask collate, and
  `semantic_loss_ignore_index` set on the model config from the `_resolve_task_defaults` hook.
- jax / mlx: the ignore-masked loss (§7) and the confusion and per-class-vector reporting as the machinery's
  split-state hooks (§14). Their eval path overrides `_initialize_eval` to pass the class count into the flow: a
  deferred spec U-Net cannot build without it.

**Consequences.**

- One task behaviour is one hook implementation, not one copy per engine.
- The fleet tests check "inherits the shared base and does not shadow its wiring"
  (`tests/test_tracking_parity.py`), not per-module source patterns.
- No concrete class shadows `initialize`: a task default goes in a hook (`_resolve_task_defaults`), which is why the
  Hugging Face ignore index and the model seeds (§16) sit where they do.
- matrainer is load-bearing for training. A base change ships with every consumer updated.
- Every backend's `evaluate` scores the VAL split.

**Example.**

```python
@configurable(task="segmentation", role="trainer", framework="torch")
class LightningSegmenter(SegmentationTorchHooks, LightningRunnable):
    def __init__(self, model, train_set=None, ..., ignore_index=-100, ...):
        super().__init__(model=model, train_set=train_set, ...)   # shared slots
        self.ignore_index = int(ignore_index)                     # task-specific state
```

**What you may change.** Hook implementations and task state freely; the concrete signature with care (it is the
config surface). Do not shadow the inherited machinery (`_build_trainer` / `_live_trackers` / `_run_eval` /
`_report_epoch_metrics`; the full list is the rule in `AGENTS.md`): extend through the hooks, or change the base in
matrainer with every consumer updated in the same change.

---

## 16. Every model with a random build is seeded when it is built

**Context.** The sweep (§12) reruns identical configs, and rows moved between runs. The `keras_unet` row read mean IoU
0.3039, 0.3863 and 0.3183 across three sweeps of one config: `KerasUNet` was the one U-Net implementation without a
`seed`. The zoo rows moved too (`huggingface_zoo` 0.5619 → 0.6112, `fastai_zoo` 0.7455 → 0.7271). The smp decoder is
always a fresh random init (the encoder too, with `encoder_weights: null`). A Hub pretrained load still reinitializes
the `num_labels` head at random, and `TrainingArguments.seed` applies only when training starts, too late for the
build.

**Decision.** Every model whose build draws random numbers takes `seed` and applies it at BUILD time, in its
framework's own idiom, without restoring the RNG afterwards:

| class | how it seeds |
|---|---|
| `TorchUNet` · `SegmentationModelPytorch` · `HuggingFaceSegmentationModel` · `FourierNeuralOperator` | `torch.manual_seed` before the build |
| `KerasUNet` | `keras.utils.set_random_seed` before the build (Keras has no per-layer seed) |
| `FlaxUNet` | its own `nnx.Rngs(seed)` |
| `MlxUNet` | `mx.random.seed` before the build |
| `TensorFlowUNet` | `tf.random.stateless_uniform` per weight (§9) |

**Consequences.**

- **The seed sits on the wrapper, not the segmenter.** A segmenter-side seed would need an `initialize` override,
  which §15 forbids. transformers' own default (42) keeps seeding the Hub backend's data order, so both draws are
  deterministic even though they are two values.
- **Not restored.** It is a run-level seed applied at the earliest useful moment, so the loader shuffle is covered too.
- **Reruns match.** Verified: the keras cell was byte-identical across reruns and across the csv and mlflow trackers
  (together with matrainer's `shuffle=False` fit, its record 9); the torch zoo cell byte-identical across paired
  five-epoch runs on MPS (`metrics.csv` diff empty); the huggingface zoo cell identical except the wall-clock columns,
  which no seed can pin.
- A new constructor knob makes an example generated from the constructor stale; regenerate it in the same change.

**Example.**

```yaml
model: !lazy:deltaid.SegmentationModelPytorch
  arch: unet
  encoder_name: resnet34
  encoder_weights: imagenet
  seed: 0        # torch.manual_seed before smp.create_model; the fresh decoder is reproducible
```

**What you may change.** Add `seed` to a new model whose build draws random numbers, applied at build time in its
framework's idiom. Do not restore the RNG after the build, and do not move the seed onto a segmenter through an
`initialize` override. Pins:
- `tests/test_smp_model.py::test_the_seed_actually_reproduces_the_weights`
- `tests/test_huggingface_segmenter.py::TestTheModelWrapperSeedsItsBuild` (the seed comes before both build branches)
- `tests/test_unet_spec.py::TestKerasUNetMatchesTheSpec::test_the_seed_actually_reproduces_the_weights`
- `tests/test_unet_spec.py::TestTorchUNet::test_the_seed_makes_the_weights_reproducible`

---

## 17. A run's output wiring is one constructor slot, `trackers:`

**Context.** A run writes its metrics, its git provenance, its resolved config and its manifest, and Lightning also
wants per-step metrics in a logger. Two slots for one concern would split those destinations.

The slot's shape also hid a silent failure. confluid broadcasts a LIST onto a slot only when the slot's ANNOTATION
accepts a list. Declared as a post-construction attribute, a `trackers: [...]` key in YAML did nothing, while every
unit test passed, because the tests set `.trackers` in Python.

**Decision.** `trackers` is a constructor parameter on every backend, annotated
`Optional[Union[Partial[Tracker], Iterable[Partial[Tracker]]]]`, and stored VERBATIM. matrainer's `_live_trackers()`
normalizes and flows it once at run time and writes the result back to the slot. Lightning receives each tracker
adapted through `matrainer.lightning.TrackerLogger`, so its per-step metrics land in the same backends as the
provenance and the manifest. There is no second output slot.

**Consequences.**

- Normalizing in `__init__` would iterate the value, and a deferred `Fluid` is not iterable.
- Writing back makes a second flow harmless. Flowing a live object is a no-op, but a `Fluid` flowed twice is built
  twice: two MLflow runs for one training run.
- The slot is declared by matrainer's `TrainerRunnable`, and each concrete backend restates it in its own flat
  constructor, because that signature is what introspection reads (§15). `metric_names` is stored verbatim for the
  same reason: from YAML it arrives as a deferred marker.

**Example.**

```yaml
trackers:
  - !class:matrainer.MlflowTracker { experiment_name: oxford_pets_segmentation }
  - !class:matrainer.TensorBoardTracker
```

**What you may change.** Add a tracker kind (matrainer's work). Do not move `trackers` off the constructor, normalize
it in `__init__`, or add a second output slot. Pins:
- `tests/test_tracking_parity.py::test_trackers_is_a_constructor_param_on_every_backend`
- `tests/test_tracking_parity.py::test_no_backend_has_a_logger_slot`
- `tests/test_tracking_parity.py::test_every_backend_flows_its_trackers_once_and_writes_them_back`
- `tests/test_lightning_segmenter.py::TestTrackers`

---

## 18. A Fourier neural operator beside the zoo

**Context.** A Fourier neural operator (FNO, Li et al. 2021) learns its filters on frequencies: each layer multiplies
the lowest `modes` frequencies of the picture's 2-D FFT by learned complex weights and adds a local convolution. Its
weights do not depend on the picture's size, so one model runs at any resolution with no stride rule. It was tried on
spectrogram foreground/background masks of radio recordings (96 recordings to train, 38 held out, one seed, 3000 steps
of 512x512 crops), against smp's DeepLabV3+ on a pretrained resnet34:

| | best mean IoU | final mean IoU | ms per 2048x512 picture (MPS) |
|---|---|---|---|
| DeepLabV3+ resnet34, pretrained | 0.843 | 0.792 | 90 |
| FNO, `local_kernel: 1` | 0.786 | 0.754 | 20 |
| FNO, `local_kernel: 3` | 0.797 | 0.763 | 22 |

With the time axis resampled to 0.5x / 1x / 2x the rows, the FNO scored 0.755 / 0.754 / 0.754 and DeepLabV3+ 0.787 /
0.792 / 0.775. On long carriers the two were level; on bursts a few rows tall the FNO lost most of its foreground IoU,
which is what a model keeping only the low frequencies predicts.

**Decision.**

- One class, `FourierNeuralOperator` (`deltaid/fno_model.py`), at the top level. It wraps no zoo and is torch-only, so
  it is neither a zoo wrapper nor part of the `unet/` comparison (§6).
- The lift is a strided convolution (`patch_size`, default 4): the layers run on a grid four times smaller per side
  and the logits are upsampled back. A full-resolution operator (`patch_size: 1`) over a 512x512 crop was too slow to
  train (over 20 s a step on CPU).
- The weights are real tensors with a trailing `(re, im)` axis, so optimizers and devices that do not handle complex
  parameters (MPS) train them. FFTs run in float32.
- A picture smaller than the modes uses as many frequencies as it has (the weights of the lowest ones) instead of
  failing.
- The forward avoids `typing.cast`, so `torch.jit.script` compiles it; `torch.export` does too. The legacy ONNX
  exporter does not support `rfft2`.

**Consequences.** Prefer a zoo wrapper where small detail matters; the FNO is the choice where speed, or one model
across picture sizes, matters more.

**Example.**

```yaml
model: !lazy:deltaid.FourierNeuralOperator     # `!lazy:` so the segmenter injects num_classes
  width: 48
  modes: [24, 24]
  patch_size: 4
```

**What you may change.** Add knobs; keep the build lazy (`net`, built by `solidify()`), the seed at build time (§16)
and the forward scriptable. Pins:
- `tests/test_fno_model.py::TestTheOutput::test_any_size_runs_with_the_same_weights`
- `tests/test_fno_model.py::TestTheOutput::test_the_answer_follows_the_picture_when_it_is_resampled`
- `tests/test_fno_model.py::TestDeployment`
- `tests/test_fno_model.py::TestDiscoveryAndTraining::test_a_torch_segmenter_trains_it`

---

## 19. A packaged segmenter's stages stay on the network's grid

**Context.** `deltaid/graphs/unet_segmenter.model.yaml` prepares the picture with the training example's own steps, so
the network gets the pixels it was trained on. One of them is albumentations' `Resize` to 224x224, a library transform
run as it is, which writes no mapping into the record's frames. Every stage the package declares (`model_input`,
`feature_map`, `model_output`, `output`) is therefore on the 224x224 grid with nothing that says where it lies on the
picture as stored, and recordstream never guesses a mapping from two sizes.

What that leaves, read from the code:

- The predicted mask is drawn on the stored picture by recordstream's placement rule: a mask whose size matches no
  picture is stretched over it, which is exact for a plain resize.
- matrainer's `PoolBoxes` refuses boxes stated on a stored picture of another size, in words, instead of pooling the
  wrong cells of the 7x7 map.
- A predicted mask cannot be scored against an annotated mask at the stored size: the two differ in size. In training
  both are resized together, so training's own metrics are unaffected.

**Decision.** Leave it (user ruling): neither gap blocks current work, and the box case is refused, never answered
wrongly.

Rejected:

- A resize step that writes its frame, used in training and in the package. recordstream's `ResizeDetection` resizes
  the picture and boxes, not masks, and with PIL where albumentations uses OpenCV: the pixels would change, so the
  U-Net would be trained again once, or the step would resize as OpenCV does, with OpenCV as a recordstream extra.
- A model that resizes inside itself and reports where (`ModelPredict(model_frame=)`). It raises the same
  training-pixel question and changes `SegmentationModelPytorch`.

**Consequences.** Analyses read the package on the network's grid. Box-level vectors and per-record mask scores at the
stored size wait for the resize step above.

**Example.** The stages `examples/package_unet.yaml` declares, each on the network's grid (`frame: model`):

```yaml
stages:
  model_input:  {type: Image, frame: model}
  feature_map:  {step: segment, entry: feature_map, type: FeatureMap, frame: model, stride: 32}
  model_output: {type: Logits, frame: model}
  output:       {frame: model}
```

**What you may change.** Not without a user decision: a mapping for these stages, or a resize of the predicted mask
back to the stored size. Pin: `tests/test_staged_package.py`.
