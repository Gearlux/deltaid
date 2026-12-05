"""``SegmentationEvaluation``: the numbers of a pixel confusion, and the folder written beside the run."""

import csv
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
import yaml

from deltaid.segmentation_evaluation import SegmentationEvaluation


def _records() -> List[Dict[str, Any]]:
    """Two 2x3 pictures of the classes 0, 1, 2, each with its truth and the model's mask."""
    return [
        {
            "record_id": "a",
            "file": "/data/a.png",
            "target": np.array([[0, 0, 1], [1, 2, 2]]),
            "predictions_mask": np.array([[0, 1, 1], [1, 2, 0]]),
        },
        {
            "record_id": "b",
            "file": "/data/b.png",
            "target": np.array([[0, 1, 1], [2, 2, -100]]),
            "predictions_mask": np.array([[0, 1, 2], [2, 2, 1]]),
        },
    ]


def _rows(file: Path) -> List[Dict[str, str]]:
    with file.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _evaluated(tmp_path: Path, **settings: Any) -> Path:
    SegmentationEvaluation(
        records=_records(), run_folder=str(tmp_path), name="val", class_names=["background", "a", "b"], **settings
    ).run()
    return tmp_path / "evaluation" / "val"


class TestTheNumbers:
    def test_the_means_are_torchmetrics_macro_ones(self, tmp_path: Path) -> None:
        torch = pytest.importorskip("torch")
        classification = pytest.importorskip("torchmetrics.classification")
        folder = _evaluated(tmp_path)
        iou = classification.MulticlassJaccardIndex(num_classes=3, average="macro", ignore_index=-100)
        dice = classification.MulticlassF1Score(num_classes=3, average="macro", ignore_index=-100)
        for record in _records():
            predicted = torch.as_tensor(record["predictions_mask"])[None]
            truth = torch.as_tensor(record["target"])[None]
            iou.update(predicted, truth)
            dice.update(predicted, truth)
        metrics = yaml.safe_load((folder / "summary.yaml").read_text())["metrics"]
        assert metrics["mean_iou"] == pytest.approx(float(iou.compute()), abs=1e-6)
        assert metrics["dice_macro"] == pytest.approx(float(dice.compute()), abs=1e-6)

    def test_each_class_is_counted_from_the_summed_confusion(self, tmp_path: Path) -> None:
        rows = {row["class"]: row for row in _rows(_evaluated(tmp_path) / "per_class.csv")}
        # truth 0: a→0 a→1 b→0 · truth 1: a→1 a→1 b→1 b→2 · truth 2: a→2 a→0 b→2 b→2; b's -100 is left out
        background = rows["background"]
        assert (background["truth"], background["predicted"], background["correct"]) == ("3", "3", "2")
        assert float(rows["a"]["IoU"]) == pytest.approx(3 / (4 + 4 - 3))
        assert float(rows["b"]["recall"]) == pytest.approx(3 / 4)
        assert float(rows["b"]["precision"]) == pytest.approx(3 / 4)
        confusion = {
            (row["truth"], row["predicted"]): int(row["pixels"])
            for row in _rows(_evaluated(tmp_path) / "confusion.csv")
        }
        assert confusion[("a", "b")] == 1 and confusion[("b", "background")] == 1
        assert ("background", "b") not in confusion  # a pair of no pixel is left out

    def test_a_class_neither_side_holds_counts_for_nothing(self, tmp_path: Path) -> None:
        folder = _evaluated(tmp_path, num_classes=4)
        metrics = yaml.safe_load((folder / "summary.yaml").read_text())["metrics"]
        three = yaml.safe_load((_evaluated(tmp_path / "three") / "summary.yaml").read_text())["metrics"]
        assert metrics["mean_iou"] == three["mean_iou"]
        assert {row["class"]: row["IoU"] for row in _rows(folder / "per_class.csv")}["3"] == ""

    def test_each_picture_has_its_accuracy_and_mean_iou(self, tmp_path: Path) -> None:
        rows = {row["record"]: row for row in _rows(_evaluated(tmp_path) / "per_picture.csv")}
        assert (rows["a"]["pixels"], rows["b"]["pixels"]) == ("6", "5")
        assert float(rows["a"]["accuracy"]) == pytest.approx(4 / 6)
        assert float(rows["b"]["accuracy"]) == pytest.approx(4 / 5)


class TestTheFolderItWrites:
    def test_the_summary_names_the_files_and_the_records_their_files(self, tmp_path: Path) -> None:
        folder = _evaluated(tmp_path)
        summary = yaml.safe_load((folder / "summary.yaml").read_text())
        assert summary["classes"] == ["background", "a", "b"]
        assert (summary["records"], summary["pixels"], summary["picture"]) == (2, 11, {"height": 2, "width": 3})
        assert all((folder / name).is_file() for name in summary["files"].values())
        assert _rows(folder / "records.csv") == [
            {"record": "a", "file": "/data/a.png"},
            {"record": "b", "file": "/data/b.png"},
        ]

    def test_a_second_evaluation_replaces_the_first_and_leaves_no_half(self, tmp_path: Path) -> None:
        folder = _evaluated(tmp_path)
        (folder / "old.csv").write_text("left over")
        _evaluated(tmp_path)
        assert not (folder / "old.csv").exists()
        assert [child.name for child in folder.parent.iterdir()] == ["val"]


class TestWhatItRefuses:
    def test_a_record_without_the_models_mask(self, tmp_path: Path) -> None:
        records = [{"record_id": "a", "target": np.zeros((2, 2), dtype=int)}]
        with pytest.raises(ValueError, match="no 'predictions_mask'"):
            SegmentationEvaluation(records=records, run_folder=str(tmp_path), name="val").run()

    def test_masks_of_two_sizes(self, tmp_path: Path) -> None:
        records = [{"target": np.zeros((2, 2), dtype=int), "predictions_mask": np.zeros((2, 3), dtype=int)}]
        with pytest.raises(ValueError, match="cell by cell"):
            SegmentationEvaluation(records=records, run_folder=str(tmp_path), name="val").run()

    def test_a_class_past_num_classes(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="set num_classes"):
            SegmentationEvaluation(records=_records(), run_folder=str(tmp_path), name="val", num_classes=2).run()

    def test_no_run_folder_or_name(self) -> None:
        with pytest.raises(ValueError, match="run_folder"):
            SegmentationEvaluation(records=_records()).run()
