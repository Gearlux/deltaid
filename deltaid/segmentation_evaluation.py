"""``SegmentationEvaluation`` — a segmenter scored on one evaluation set, its tables written beside its run.

The evaluation is a runnable (``recordstream run eval@<set>.yaml``): its ``records`` are a stream whose records hold
the truth (a class-id mask, ``target``) and the model's answer (a class-id mask, ``predictions_mask``) — the stream
does the predicting, a :class:`~recordstream.ops.predict.ModelPredict` step (``kind: segmentation``) at its end, so any
model a wrapper answers for is evaluated the same way. It writes ``<run>/evaluation/<name>/``:

===================  =============================================================================================
``summary.yaml``     the mean IoU and the mean Dice over the classes, the pixel accuracy, the median time per record
                     and the device the model ran on; ``picture``, the median height and width of the masks
``per_class.csv``    per class: its truth pixels, its predicted pixels, the pixels it got right; IoU, Dice,
                     precision and recall
``confusion.csv``    truth class × predicted class: the pixels of each pair (a pair of no pixel is left out)
``per_picture.csv``  every record: its pixels, its pixel accuracy and its mean IoU over the classes it holds or was
                     given
``records.csv``      every record: its id (the ``record`` of ``per_picture.csv``) and the file it was read from, its
                     ``file`` entry (blank when it names none)
===================  =============================================================================================

**The numbers are the pixel confusion's**, summed over every record before anything is divided: a class's IoU is
its right pixels over the pixels either side gave it, its Dice twice those over the sum of both sides. A pixel whose
truth is ``ignore_index`` counts for nothing. The means are torchmetrics' macro ones (``MulticlassJaccardIndex``,
``MulticlassF1Score``): every class weighs the same, and a class neither side holds counts for nothing — so they are
the training's ``val/mean_iou`` and ``val/dice_macro`` on the same records and model.

**The time is the record's**: from asking the stream for it to having it, so the reading, the preprocessing and the
prediction all count; the median over the records.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from confluid import configurable
from loggair import get_logger
from matrainer.evaluation import Evaluation, Scored, Table, rounded

logger = get_logger(__name__)


def _array(value: Any) -> np.ndarray:
    data = getattr(value, "data", value) if not isinstance(value, np.ndarray) else value
    if hasattr(data, "detach"):
        data = data.detach().cpu()
    return np.asarray(data)


def _mask(value: Any) -> np.ndarray:
    """A class-id mask ``[H, W]``: a ``[1, H, W]`` one loses its first axis."""
    array = _array(value)
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2:
        raise ValueError(f"a class-id mask is [H, W], got the shape {tuple(array.shape)}")
    return array.astype(np.int64)


def scores(confusion: np.ndarray) -> Dict[str, np.ndarray]:
    """Each class's numbers from a pixel confusion (rows the truth, columns the prediction): ``iou``, ``dice``,
    ``precision``, ``recall`` — ``nan`` where a class has nothing to divide by — and ``held``, whether either side
    gave the class a pixel."""
    right = np.diag(confusion).astype(np.float64)
    truth = confusion.sum(axis=1).astype(np.float64)
    predicted = confusion.sum(axis=0).astype(np.float64)

    def ratio(part: np.ndarray, whole: np.ndarray) -> np.ndarray:
        out = np.full(part.shape, np.nan)
        np.divide(part, whole, out=out, where=whole > 0)
        return out

    return {
        "iou": ratio(right, truth + predicted - right),
        "dice": ratio(2 * right, truth + predicted),
        "precision": ratio(right, predicted),
        "recall": ratio(right, truth),
        "held": (truth + predicted) > 0,
    }


def macro(values: np.ndarray, held: np.ndarray) -> Optional[float]:
    """The mean over the classes either side holds — ``None`` when none is held."""
    kept = values[held]
    return float(np.mean(kept)) if kept.size else None


@configurable(task="segmentation", role="evaluation", framework="numpy")
class SegmentationEvaluation(Evaluation):
    """A segmenter scored on one evaluation set, written to ``<run>/evaluation/<name>/`` (the module's table; the
    folder is :mod:`matrainer.evaluation`'s).

    Args:
        records: The evaluation set's records, each with its truth and the model's answer — a stream whose last step
            is a ``ModelPredict`` (``kind: segmentation``).
        run_folder: The folder of the run evaluated; the evaluation is written under it, in ``evaluation/<name>/``
            (never ``run``, which would shadow :meth:`run`).
        name: The evaluation set's name — its folder under the run's ``evaluation/``.
        truth: The record entry holding the truth: a class-id mask ``[H, W]``.
        predictions: The record entry holding the model's class-id mask (a ``ModelPredict`` step's ``<output>_mask``).
        class_names: Each class id's name, in id order; an id past the list is named by its number.
        num_classes: How many classes the model tells apart, background included; ``0`` takes the highest id either
            side holds, plus one.
        ignore_index: A truth value no pixel is scored at (the training's ``ignore_index``).
        file: The record entry naming the file the record was read from, listed in ``records.csv``.
    """

    def __init__(
        self,
        records: Any = None,  # a stream of records — any iterable of mappings
        run_folder: str = "",
        name: str = "",
        truth: str = "target",
        predictions: str = "predictions_mask",
        class_names: Optional[List[str]] = None,
        num_classes: int = 0,
        ignore_index: int = -100,
        file: str = "file",
    ) -> None:
        super().__init__(
            records=records, run_folder=run_folder, name=name, truth=truth, predictions=predictions, file=file
        )
        self.class_names = [str(name) for name in class_names] if class_names else []
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)

    def _check(self) -> None:
        super()._check()
        if self.num_classes < 0:
            raise ValueError(f"SegmentationEvaluation: num_classes is 0 or more, got {self.num_classes}")

    def _pair(self, record_id: str, record: Any) -> Tuple[np.ndarray, np.ndarray]:
        """One record's truth and prediction masks, refused when their sizes differ."""
        truth_mask, found_mask = _mask(record.get(self.truth)), _mask(record.get(self.predictions))
        if truth_mask.shape != found_mask.shape:
            raise ValueError(
                f"SegmentationEvaluation: record {record_id}'s truth is {truth_mask.shape[1]}x{truth_mask.shape[0]}"
                f" and its prediction {found_mask.shape[1]}x{found_mask.shape[0]} — a mask is scored cell by cell"
            )
        return truth_mask, found_mask

    def _class_count(self, pairs: Sequence[Scored[Tuple[np.ndarray, np.ndarray]]]) -> int:
        if self.num_classes:
            return self.num_classes
        highest = -1
        for one in pairs:
            truth, found = one.value
            kept = truth[truth != self.ignore_index]
            for values in (kept, found):
                if values.size:
                    highest = max(highest, int(values.max()))
        return max(highest + 1, len(self.class_names), 1)

    def _confusion(self, truth: np.ndarray, found: np.ndarray, count: int, record_id: str) -> np.ndarray:
        scored = truth != self.ignore_index
        truth, found = truth[scored], found[scored]
        for side, values in (("truth", truth), ("prediction", found)):
            if values.size and (values.min() < 0 or values.max() >= count):
                raise ValueError(
                    f"SegmentationEvaluation: record {record_id}'s {side} holds the class {int(values.max())} "
                    f"(or {int(values.min())}), outside 0 … {count - 1} — set num_classes"
                )
        return np.bincount(truth * count + found, minlength=count * count).reshape(count, count)

    def run(self) -> Dict[str, Any]:
        """Score the records and write the evaluation's folder; answers its summary."""
        self._check()
        pairs, times = self._scored(self._pair)
        count = self._class_count(pairs)
        classes = [self.class_names[i] if i < len(self.class_names) else str(i) for i in range(count)]

        total = np.zeros((count, count), dtype=np.int64)
        picture_rows: List[List[Any]] = []
        for one in pairs:
            truth, found = one.value
            confusion = self._confusion(truth, found, count, one.record_id)
            total += confusion
            pixels = int(confusion.sum())
            own = scores(confusion)
            picture_rows.append(
                [
                    one.record_id,
                    pixels,
                    rounded(np.trace(confusion) / pixels if pixels else None),
                    rounded(macro(own["iou"], own["held"])),
                    truth.shape[0],
                    truth.shape[1],
                ]
            )

        found_scores = scores(total)
        pixels = int(total.sum())
        fields: Dict[str, Any] = {"pixels": pixels, "classes": classes, "ignore_index": self.ignore_index}
        if pairs:
            height, width = np.median(np.asarray([one.value[0].shape for one in pairs], dtype=float), axis=0)
            fields["picture"] = {"height": int(round(height)), "width": int(round(width))}
        return self._write(
            records=[(one.record_id, one.file) for one in pairs],
            times=times,
            fields=fields,
            metrics={
                "mean_iou": rounded(macro(found_scores["iou"], found_scores["held"])),
                "dice_macro": rounded(macro(found_scores["dice"], found_scores["held"])),
                "pixel_accuracy": rounded(np.trace(total) / pixels if pixels else None),
            },
            tables=[
                Table(
                    "per_class",
                    ["class", "truth", "predicted", "correct", "IoU", "Dice", "precision", "recall"],
                    (
                        [
                            classes[i],
                            int(total[i].sum()),
                            int(total[:, i].sum()),
                            int(total[i, i]),
                            *(rounded(found_scores[key][i]) for key in ("iou", "dice", "precision", "recall")),
                        ]
                        for i in range(count)
                    ),
                ),
                Table(
                    "confusion",
                    ["truth", "predicted", "pixels"],
                    (
                        [classes[t], classes[p], int(total[t, p])]
                        for t in range(count)
                        for p in range(count)
                        if total[t, p]
                    ),
                ),
                Table("per_picture", ["record", "pixels", "accuracy", "mean_iou", "height", "width"], picture_rows),
            ],
        )


__all__ = ["SegmentationEvaluation", "macro", "scores"]
