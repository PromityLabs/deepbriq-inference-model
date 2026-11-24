"""End-to-end tests of a local ModelEnsemble on ResNet-18: its outputs must equal those of the original
nn.Modules run one after another, for every mix of TorchScript and ONNX stages.
"""

import numpy as np
import pytest
import torch
from torch import nn
from torchvision import transforms

from deepbriq_inference_model.model_config import ModelConfig
from deepbriq_inference_model.model_ensemble import ModelEnsemble
from deepbriq_inference_model.types import ExportType


def _assert_chain_matches_modules(
    image,
    model_config: ModelConfig,
    preprocess_config: ModelConfig,
    postprocess_config: ModelConfig,
    preprocess_module: nn.Module,
    model_module: nn.Module,
    postprocess_module: nn.Module,
) -> None:
    """Run the ensemble on an image (or a list of images) and compare it with the plain modules, item by item.

    The reference applies the postprocess to each row of the model's scores, so it is right for items that differ
    (the postprocess takes one item); the shape of the result is compared too, so a chain that returns the wrong
    number of items fails.

    Args:
        image: One image, or a list of three different images.
        model_config: Config of the model stage.
        preprocess_config: Config of the preprocess stage.
        postprocess_config: Config of the postprocess stage.
        preprocess_module: The preprocess as a module.
        model_module: The model as a module.
        postprocess_module: The postprocess as a module.
    """
    pre_out = preprocess_module(image)
    # if unbatched expand dims
    pre_out_exp = np.expand_dims(pre_out, 0) if len(pre_out.size()) < 4 else pre_out
    scores = model_module(pre_out_exp).detach()
    classes = np.stack([postprocess_module(row).detach().numpy() for row in scores])

    without_post = ModelEnsemble("pre_model", model_config, preprocess_config)
    with_post = ModelEnsemble(
        "pre_model_post", model_config, preprocess_config, postprocess_config
    )

    got_scores = np.stack(without_post(image))
    got_classes = np.stack(with_post(image))

    assert got_scores.shape == tuple(scores.shape)
    np.testing.assert_allclose(got_scores, scores.numpy(), atol=1e-3)
    assert got_classes.shape == classes.shape
    np.testing.assert_array_equal(got_classes, classes)


@pytest.mark.parametrize(
    "mock_model_config_main_model",
    [
        ({"export_type": ExportType.ONNX, "model_type": "ONNXModel"}),
        ({"export_type": ExportType.TORCH, "model_type": "TorchModel"}),
    ],
    indirect=["mock_model_config_main_model"],
)
@pytest.mark.parametrize(
    "mock_model_config_preprocess",
    [
        ({"export_type": ExportType.ONNX, "model_type": "ONNXModel"}),
        ({"export_type": ExportType.TORCH, "model_type": "TorchModel"}),
    ],
    indirect=["mock_model_config_preprocess"],
)
@pytest.mark.parametrize(
    "mock_model_config_postprocess",
    [
        ({"export_type": ExportType.ONNX, "model_type": "ONNXModel"}),
        ({"export_type": ExportType.TORCH, "model_type": "TorchModel"}),
    ],
    indirect=["mock_model_config_postprocess"],
)
def test_original_model_vs_inference_model(
    mock_model_config_main_model: ModelConfig,
    mock_model_config_preprocess: ModelConfig,
    mock_model_config_postprocess: ModelConfig,
    mock_preprocess_nn_module: nn.Module,
    mock_resnet_nn_module: nn.Module,
    mock_postprocess_nn_module: nn.Module,
    mock_image: np.ndarray,
) -> None:
    """Compares output of Inference Model with output of pure nn.Modules
    on example of Resnet-18. Puts every combination of TorchModel and ONNXModel
    for all stages of processing. Compares output of whole pipeline as well as
    the output of model.

    Args:
        mock_model_config_main_model (ModelConfig): Fixture providing the
        parameterized ModelConfig of the Resnet-18 model.
        mock_model_config_preprocess (ModelConfig): Fixture providing the
        parameterized ModelConfig of the Resnet-18 preprocess.
        mock_model_config_postprocess (ModelConfig): Fixture providing the
        parameterized ModelConfig of the Resnet-18 postprocess.
        mock_preprocess_nn_module (nn.Module): nn.Module of preprocess
        used in all ModelConfigs.
        mock_resnet_nn_module (nn.Module): nn.Module of Resnet used in all
        ModelConfigs.
        mock_postprocess_nn_module (nn.Module): nn.Module of postprocess
        used in all ModelConfigs.
        mock_image (np.ndarray): Fixture providing provides 3 batched and
        single images each.

    """
    _assert_chain_matches_modules(
        mock_image,
        mock_model_config_main_model,
        mock_model_config_preprocess,
        mock_model_config_postprocess,
        mock_preprocess_nn_module,
        mock_resnet_nn_module,
        mock_postprocess_nn_module,
    )


@pytest.mark.parametrize(
    "mock_model_config_main_model, mock_model_config_preprocess, mock_model_config_postprocess",
    [
        (
            {"export_type": ExportType.ONNX, "model_type": "NNModule"},
            {"export_type": ExportType.ONNX, "model_type": "NNModule"},
            {"export_type": ExportType.ONNX, "model_type": "NNModule"},
        ),
    ],
    indirect=[
        "mock_model_config_main_model",
        "mock_model_config_preprocess",
        "mock_model_config_postprocess",
    ],
)
def test_original_model_vs_inference_model_nn_module(
    mock_model_config_main_model: ModelConfig,
    mock_model_config_preprocess: ModelConfig,
    mock_model_config_postprocess: ModelConfig,
    mock_preprocess_nn_module: nn.Module,
    mock_resnet_nn_module: nn.Module,
    mock_postprocess_nn_module: nn.Module,
    mock_image: np.ndarray,
) -> None:
    """Compares output of Inference Model with output of pure nn.Modules
    on example of Resnet-18. Puts nn.Modules in ModelConfigs for all stages
    of processing. Compares output of whole pipeline as well as the output of
    model.

    Args:
        mock_model_config_main_model (ModelConfig): Fixture providing the
        parameterized ModelConfig of the Resnet-18 model.
        mock_model_config_preprocess (ModelConfig): Fixture providing the
        parameterized ModelConfig of the Resnet-18 preprocess.
        mock_model_config_postprocess (ModelConfig): Fixture providing the
        parameterized ModelConfig of the Resnet-18 postprocess.
        mock_preprocess_nn_module (nn.Module): nn.Module of preprocess
        used in all ModelConfigs.
        mock_resnet_nn_module (nn.Module): nn.Module of Resnet used in all
        ModelConfigs.
        mock_postprocess_nn_module (nn.Module): nn.Module of postprocess
        used in all ModelConfigs.
        mock_image (np.ndarray): Fixture providing provides 3 batched and
        single images each.
    """
    _assert_chain_matches_modules(
        mock_image,
        mock_model_config_main_model,
        mock_model_config_preprocess,
        mock_model_config_postprocess,
        mock_preprocess_nn_module,
        mock_resnet_nn_module,
        mock_postprocess_nn_module,
    )
