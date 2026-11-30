"""A U-Net segmenter as a model package with stages: the shipped graph, run end to end.

A small U-Net with random weights stands in for a trained segmenter. What is checked is what an analysis relies on:
the package hands the network the pixels the training example's own steps give, keeps the stored picture as it was,
and its logits, feature map and mask are the trained model's own.
"""

from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")
pytest.importorskip("albumentations")

from matrainer.model_package import PackageModel  # noqa: E402
from matrainer.model_stages import AnalysisModel, ModelStage, stage_space_id  # noqa: E402
from recordstream import Stream  # noqa: E402

from deltaid.smp_model import SegmentationModelPytorch  # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]
_GRAPH = _ROOT / "deltaid" / "graphs" / "unet_segmenter.model.yaml"
_SLOT = "flow.segment.op.model.checkpoint_path"

# A U-Net on resnet18: its deepest block is `layer4`, 512 planes at stride 32, as the shipped graph's resnet34's.
_SMALL: Dict[str, Any] = {
    "flow.segment.op.model.encoder_name": "resnet18",
    "flow.segment.op.device": "cpu",
}


@pytest.fixture(scope="module")
def trained() -> SegmentationModelPytorch:
    model = SegmentationModelPytorch(arch="unet", encoder_name="resnet18", encoder_weights=None, num_classes=3, seed=1)
    model.solidify()
    return model.eval()


@pytest.fixture(scope="module")
def package(tmp_path_factory: pytest.TempPathFactory, trained: SegmentationModelPytorch) -> str:
    folder = tmp_path_factory.mktemp("staged")
    weights = folder / "segmenter.pt"
    torch.save(trained.state_dict(), weights)
    example = (_ROOT / "examples" / "package_unet.yaml").read_text()
    declared = yaml.safe_load(example[example.index("  stages:") :].replace("  stages:", "stages:", 1))["stages"]
    return PackageModel(
        graph=str(_GRAPH), weights={_SLOT: str(weights)}, output_dir=str(folder / "package"), stages=declared
    ).run()


def _picture() -> np.ndarray:
    """A photo as stored: 300 high, 450 wide, a bright square on a graded ground."""
    picture = np.zeros((300, 450, 3), dtype=np.uint8)
    picture[:, :, 0] = np.linspace(0, 255, 450, dtype=np.uint8)[None, :]
    picture[100:200, 150:300] = 230
    return picture


def _training_input(picture: np.ndarray) -> np.ndarray:
    """What the training example hands its model for the picture: its own `preprocess` ops, as written."""
    import confluid

    preprocess = confluid.load(str(_ROOT / "examples" / "train_unet_oxford_pets.yaml"))["preprocess"]
    trimap = np.ones(picture.shape[:2], dtype=np.uint8)  # the dataset's mask column, which training also reads
    (prepared,) = list(Stream(source=[{"image": picture.copy(), "segmentation_mask": trimap}], ops=preprocess))
    return np.asarray(prepared["image"].detach().numpy())


def test_the_example_declares_the_stages_the_graph_gives(package: str) -> None:
    stages = AnalysisModel(package).stages()
    assert list(stages) == ["model_input", "feature_map", "model_output", "output"]
    assert {name: stages[name].type for name in stages} == {
        "model_input": "Image",
        "feature_map": "FeatureMap",
        "model_output": "Logits",
        "output": "Mask",
    }
    assert [stages[name].step for name in stages] == ["stored", "segment", "segment", "segment"]
    assert [stages[name].entry for name in stages] == ["model_input", "feature_map", "logits", "predictions_mask"]
    assert all(stages[name].frame == "model" for name in stages)
    assert stages["feature_map"].more == {"stride": 32}


def test_the_picture_is_prepared_by_the_training_examples_own_steps(package: str) -> None:
    picture = _picture()
    out = ModelStage(path=package, to="model_input", overrides=_SMALL)({"image": picture})
    assert out is not None
    handed = np.asarray(out["model_input"])
    assert handed.shape == (3, 224, 224)
    assert np.allclose(handed, _training_input(picture), atol=1e-6)
    assert np.array_equal(out["image"], picture), "the record keeps the picture as stored"


def test_logits_feature_map_and_mask_are_the_trained_segmenters_own(
    package: str, trained: SegmentationModelPytorch
) -> None:
    record = {"image": _picture()}
    model = AnalysisModel(package, overrides=_SMALL)
    handed = torch.as_tensor(np.asarray(model.transform(record, to="model_input")))[None]
    network: Any = trained.backbone
    with torch.no_grad():
        deepest = network.encoder(handed)[-1][0].numpy()
        logits = trained(handed)[0].numpy()
    features = np.asarray(model.transform(record, to="feature_map"))
    assert features.shape == (512, 7, 7) and np.allclose(features, deepest, rtol=1e-5, atol=1e-6)
    assert np.allclose(np.asarray(model.transform(record, to="model_output")), logits, rtol=1e-5, atol=1e-5)
    mask = np.asarray(model.transform(record))
    assert mask.shape == (224, 224) and np.array_equal(mask, logits.argmax(axis=0))


def test_the_input_space_does_not_depend_on_the_network(package: str) -> None:
    other_net = {**_SMALL, "flow.segment.op.model.encoder_name": "resnet34"}
    assert stage_space_id(package, "model_input", _SMALL) == stage_space_id(package, "model_input", other_net)
    assert stage_space_id(package, "feature_map", _SMALL) != stage_space_id(package, "feature_map", other_net)
