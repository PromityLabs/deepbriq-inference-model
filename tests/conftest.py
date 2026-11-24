"""Shared pytest fixtures and the assignment of tests to layers.

The fixtures provide a Triton server of the version named by DEEPBRIQ_MODEL_TRITON_TAG (with its model
repository), the ResNet-18 pipeline modules used by the older tests (preprocess, model, postprocess) and ModelConfigs
wrapping them as nn.Module, TorchModel or ONNXModel. The pretrained ResNet-18 weights are downloaded by torchvision on
first use and kept in its cache. The collection hook marks every test with its layer (unit, export, run, e2e, gpu).
"""

import os
import shutil
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

from deepbriq_inference_model.model_config import ModelConfig
from deepbriq_inference_model.models import ONNXModel, TorchModel
from deepbriq_inference_model.tensor_config import TensorConfig
from deepbriq_inference_model.types import ExportType
from tests.infra import triton
from tests.matrix.artefacts import (
    artefacts_root,
    discover_artefacts,
)

# Model code that runs inside Triton (Python backend) and cannot be imported here; --doctest-modules
# would otherwise import it.
collect_ignore_glob = ["data/model_repository/*/*/model.py"]
# Markers that place a test in a layer other than "unit" (pyproject.toml lists all markers).
LAYER_MARKERS = ("export", "run", "e2e", "gpu")
# A test that uses one of these fixtures, directly or through other fixtures, gets the marker.
FIXTURE_MARKERS = {"triton_server": "e2e"}


def pytest_collection_modifyitems(items: List[pytest.Item]) -> None:
    """Derive the layer markers of each test from the fixtures it uses.

    A test that needs a Triton server is marked by its fixture; every test without a layer marker is a unit test.

    Args:
        items: Collected tests; their markers are extended in place.
    """
    for item in items:
        markers = {
            marker
            for fixture_name, marker in FIXTURE_MARKERS.items()
            if fixture_name in getattr(item, "fixturenames", ())
        }
        for marker in sorted(markers):
            item.add_marker(marker)
        if not any(item.get_closest_marker(marker) for marker in LAYER_MARKERS):
            item.add_marker("unit")


TRITON_READY_SECONDS = 300
EXISTING_MODEL_REPOSITORY = Path(__file__).parent / "data" / "model_repository"


@pytest.fixture(scope="session")
def triton_model_repository(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Assemble the Triton model repository that the end-to-end tests serve.

    It holds the repository of ``tests/data`` (the ``delayed_echo`` model, from git) and the Triton repositories of
    all matrix artefacts that exported without error. It is built once per session and read by ``triton_server``.

    Args:
        tmp_path_factory: Built-in factory of temporary directories.

    Returns:
        Path: The assembled repository.
    """
    repository = tmp_path_factory.mktemp("model_repository")
    shutil.copytree(EXISTING_MODEL_REPOSITORY, repository, dirs_exist_ok=True)
    for artefact in discover_artefacts(artefacts_root()):
        if artefact.descriptor["error"] is None:
            shutil.copytree(artefact.path / "triton", repository, dirs_exist_ok=True)
    return repository


TRITON_TAG_ENV = "DEEPBRIQ_MODEL_TRITON_TAG"


@pytest.fixture(scope="session")
def triton_server(triton_model_repository: Path) -> Iterator[triton.Server]:
    """Start one Triton container, serving ``triton_model_repository``.

    The image tag is given by the environment variable ``DEEPBRIQ_MODEL_TRITON_TAG`` (for example ``26.05-py3``);
    there is no default, so that a run always says which Triton version it tested. Several versions are several
    runs. The container is removed at the end of the session, also when the tests failed.

    Side effects:
        Starts a container and removes it after the session; writes its log to
        <artefacts>/triton-<tag>.log.

    Args:
        triton_model_repository: Repository to serve.

    Yields:
        The server, ready to answer requests.
    """
    if TRITON_TAG_ENV not in os.environ:
        pytest.fail(
            f"{TRITON_TAG_ENV} is not set; give the Triton image tag, for example 26.05-py3"
        )
    image = f"{triton.IMAGE}:{os.environ[TRITON_TAG_ENV]}"
    server = None
    try:
        server = triton.start_server(image, triton_model_repository)
        triton.wait_ready(server, TRITON_READY_SECONDS)
        yield server
    finally:
        if server is not None:
            try:
                log_path = artefacts_root() / f"triton-{image.rsplit(':', 1)[1]}.log"
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log_path.write_text(triton.server_logs(server))
            finally:
                # The container is removed even when the log cannot be written (a full disk).
                triton.stop_server(server)


@pytest.fixture
def mock_numpy_array2D() -> np.ndarray:
    """Give a random 4x4 float64 array, for tests that need any array.

    Returns:
        The array, with values in [0, 1).
    """
    return np.random.rand(4, 4)


@pytest.fixture(
    scope="session",
    params=[
        {"path": "duck.jpg", "batched": False},
        {"path": "baseball.jpg", "batched": False},
        {"path": "london.jpg", "batched": False},
        {"path": "duck.jpg", "batched": True},
        {"path": "baseball.jpg", "batched": True},
        {"path": "london.jpg", "batched": True},
    ],
)
def mock_image(request: str) -> np.ndarray:
    """Read a test picture as a float32 array in channel x height x width layout, scaled to [0, 1].

    The fixture runs once for each of three pictures, as one image and as a batch of three different items.
    A batch holds the picture, a mirrored copy and an upside-down copy, so that a mixed-up or lost item changes
    the result of a test.

    Args:
        request: Carries the parameters: the file name in ``tests/data`` and whether to return a batch.

    Returns:
        One array, or a list of three arrays when the parameter ``batched`` is true.
    """
    img_name = request.param["path"]
    img_path = Path(__file__).resolve().parent / "data" / img_name
    img = Image.open(img_path)
    img = np.array(img)
    img = (np.moveaxis(img, 2, 0) / 255.0).astype(np.float32)
    if request.param["batched"]:
        # Three different items (the picture, mirrored, upside down): a mixed-up or lost item changes the result.
        return [img, img[:, :, ::-1].copy(), img[:, ::-1, :].copy()]
    return img


@pytest.fixture
def mock_export_params() -> Dict[str, Any]:
    """Give export parameters (``export_params`` of a stage) that suit the mock ResNet-18 model.

    Returns:
        Tensor names, opset 11, and the legacy ONNX exporter (``dynamo`` off).
    """
    return {
        "input_names": ["INPUT__2"],
        "output_names": ["OUTPUT__1"],
        "opset_version": 11,
        "dynamo": False,
    }


@pytest.fixture
def mock_model_config_postprocess(
    request: Optional[Dict[str, Union[str, ExportType]]],
    mock_postprocess_nn_module: nn.Module,
    _mock_postprocess_onnxmodel_path: ONNXModel,
    _mock_postprocess_torchmodel_path: TorchModel,
) -> Optional[ModelConfig]:
    """Build the postprocessing stage of the ResNet-18 pipeline in the form that a test asks for.

    The stage takes the class scores and gives the index of the best class. A test parametrizes this fixture
    to run the same check on a module, a TorchScript file and an ONNX file, and with each export format.

    Args:
        request: Carries the parameter: ``None``/empty for no stage, or a dictionary with ``model_type``
            (``"NNModule"``, ``"TorchModel"`` or ``"ONNXModel"``) and ``export_type``.
        mock_postprocess_nn_module: The postprocessing as a module.
        _mock_postprocess_onnxmodel_path: The postprocessing as an ONNX file.
        _mock_postprocess_torchmodel_path: The postprocessing as a TorchScript file.

    Returns:
        The stage, or None when the parameter is empty.
    """
    if not request.param:
        return

    model_type = request.param["model_type"]

    if model_type == "ONNXModel":
        post_proc = _mock_postprocess_onnxmodel_path
    elif model_type == "TorchModel":
        post_proc = _mock_postprocess_torchmodel_path
    elif model_type == "NNModule":
        post_proc = mock_postprocess_nn_module

    return ModelConfig(
        request.param["export_type"],
        post_proc,
        False,
        (TensorConfig("OUTPUT__1", (-1,), "float32"),),
        (TensorConfig("OUTPUT__2", (1,), "int64"),),
        "cpu",
        {"dynamo": False},
    )


@pytest.fixture
def mock_model_config_main_model(
    request: Optional[Dict[str, Union[str, ExportType]]],
    mock_resnet_nn_module: nn.Module,
    _mock_resnet_onnxmodel_path: ONNXModel,
    _mock_resnet_torchmodel_path: TorchModel,
) -> Optional[ModelConfig]:
    """Build the model stage of the ResNet-18 pipeline in the form that a test asks for.

    The stage is batched: it takes images of shape (batch, 3, height, width) and gives 1000 class scores for
    each. A test parametrizes this fixture to run the same check on a module, a TorchScript file and an ONNX
    file, and with each export format.

    Args:
        request: Carries the parameter: ``None``/empty for no stage, or a dictionary with ``model_type``
            (``"NNModule"``, ``"TorchModel"`` or ``"ONNXModel"``) and ``export_type``.
        mock_resnet_nn_module: The model as a module.
        _mock_resnet_onnxmodel_path: The model as an ONNX file.
        _mock_resnet_torchmodel_path: The model as a TorchScript file.

    Returns:
        The stage, or None when the parameter is empty.
    """
    if not request.param:
        return
    model_type = request.param["model_type"]

    if model_type == "ONNXModel":
        model = _mock_resnet_onnxmodel_path
    elif model_type == "TorchModel":
        model = _mock_resnet_torchmodel_path
    elif model_type == "NNModule":
        model = mock_resnet_nn_module

    return ModelConfig(
        request.param["export_type"],
        model,
        True,
        (TensorConfig("IMAGE__2", (-1, 3, -1, -1), "float32"),),
        (TensorConfig("OUTPUT__1", (-1, 1000), "float32"),),
        "cpu",
        {"dynamo": False},
    )


@pytest.fixture
def mock_model_config_preprocess(
    request: Optional[Dict[str, Union[str, ExportType]]],
    mock_preprocess_nn_module: nn.Module,
    _mock_preprocess_onnxmodel_path: ONNXModel,
    _mock_preprocess_torchmodel_path: TorchModel,
) -> Optional[ModelConfig]:
    """Build the preprocessing stage of the ResNet-18 pipeline in the form that a test asks for.

    The stage resizes one image of any size to 224 x 224 and normalises it. A test parametrizes this fixture
    to run the same check on a module, a TorchScript file and an ONNX file, and with each export format.

    Args:
        request: Carries the parameter: ``None``/empty for no stage, or a dictionary with ``model_type``
            (``"NNModule"``, ``"TorchModel"`` or ``"ONNXModel"``) and ``export_type``.
        mock_preprocess_nn_module: The preprocessing as a module.
        _mock_preprocess_onnxmodel_path: The preprocessing as an ONNX file.
        _mock_preprocess_torchmodel_path: The preprocessing as a TorchScript file.

    Returns:
        The stage, or None when the parameter is empty.
    """
    if not request.param:
        return
    model_type = request.param["model_type"]

    if model_type == "ONNXModel":
        pre_proc = _mock_preprocess_onnxmodel_path
    elif model_type == "TorchModel":
        pre_proc = _mock_preprocess_torchmodel_path
    elif model_type == "NNModule":
        pre_proc = mock_preprocess_nn_module

    return ModelConfig(
        request.param["export_type"],
        pre_proc,
        False,
        (TensorConfig("IMAGE__1", (3, -1, -1), "float32"),),
        (TensorConfig("IMAGE__2", (3, 224, 224), "float32"),),
        "cpu",
        {"dynamo": False},
    )


@pytest.fixture(scope="session")
def mock_nn_identity_module() -> nn.Module:
    """Give a module that returns its input unchanged, for tests that need a stage but not its result.

    Returns:
        The identity module.
    """

    class Identity(nn.Module):
        """Module that returns its input unchanged."""

        def __init__(self) -> None:
            """Create the identity layer."""
            super(Identity, self).__init__()
            self.identity = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Return the input.

            Args:
                x: Any tensor.

            Returns:
                The same values.
            """
            x = self.identity(x)
            return x

    return Identity()


@pytest.fixture(scope="session")
def mock_resnet_nn_module() -> nn.Module:
    """Give the pretrained ResNet-18 as a module in evaluation mode.

    Pretrained, not random, weights: a random ResNet-18 gives the three test pictures the same class, and a test
    could then not see that two items were swapped. torchvision downloads the weights on first use, checks their
    hash and keeps them in its cache (``$TORCH_HOME``).

    Returns:
        The model: a batch of normalised images in, 1000 class scores for each out.
    """

    class ResNet(nn.Module):
        """ResNet-18 with the pretrained ImageNet weights."""

        def __init__(self) -> None:
            """Load the pretrained ResNet-18."""
            super(ResNet, self).__init__()
            self.model = models.resnet18(
                weights=models.ResNet18_Weights.IMAGENET1K_V1, progress=False
            )

        def forward(self, x: np.ndarray) -> torch.Tensor:
            """Compute the class scores of a batch of normalised images.

            Args:
                x: Images in channel x height x width layout, shape (batch, 3, height, width).

            Returns:
                The class scores, shape (batch, 1000).
            """
            x = torch.tensor(x)
            x = self.model(x)

            return x

    return ResNet().eval()


@pytest.fixture(scope="session")
def mock_preprocess_nn_module() -> nn.Module:
    """Give the preprocessing of ResNet-18 as a module.

    Returns:
        The module that resizes an image to 224 x 224 and normalises it.
    """

    class Preprocess(nn.Module):
        """ResNet-18 preprocess: resize to 224x224 and normalise with the ImageNet mean and std."""

        def __init__(self) -> None:
            """Create the resize and the normalisation."""
            super().__init__()
            self.transforms = torch.nn.Sequential(
                transforms.Resize([224, 224], antialias=False),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            )

        def forward(self, x: np.ndarray) -> torch.Tensor:
            """Resize and normalise one image or a batch of images.

            Args:
                x: Float image in channel x height x width layout, or a batch of them.

            Returns:
                The image, 224 x 224, normalised with the ImageNet mean and standard deviation.
            """
            x = torch.tensor(x)
            x = self.transforms(x)

            return x

    return Preprocess()


@pytest.fixture(scope="session")
def mock_postprocess_nn_module() -> nn.Module:
    """Give the postprocessing of ResNet-18 as a module.

    Returns:
        The module that gives the index of the best class.
    """

    class Postprocess(nn.Module):
        """ResNet-18 postprocess: index of the best class."""

        def forward(self, x: np.ndarray) -> torch.Tensor:
            """Find the index of the highest score.

            Args:
                x: The class scores.

            Returns:
                The index of the highest score, as a tensor of shape (1,).
            """
            x = torch.tensor(x)
            return torch.unsqueeze(torch.argmax(x), 0)

    return Postprocess()


# NOTE: Use of fixtures makes it really hard not to repeat these similar functions.


@pytest.fixture(scope="function")
def _mock_resnet_onnxmodel_path(
    tmp_path: Path, mock_resnet_nn_module: nn.Module
) -> str:
    """Export the ResNet-18 model to an ONNX file in a temporary directory.

    Args:
        tmp_path: Temporary directory of the test.
        mock_resnet_nn_module: The stage as a module.

    Returns:
        Path of the file.
    """

    sample_input = torch.rand((3, 224, 224), generator=torch.Generator().manual_seed(0))
    sample_input = torch.unsqueeze(sample_input, 0).numpy()
    tmp_path.mkdir(parents=True, exist_ok=True)
    model_conf = ModelConfig(
        ExportType.ONNX,
        mock_resnet_nn_module,
        True,
        (TensorConfig("IMAGE__2", (-1, 3, -1, -1), "float32"),),
        (TensorConfig("OUTPUT__1", (-1, 1000), "float32"),),
        "cpu",
        {"dynamo": False},
    )
    model_conf._save(
        (sample_input,),
        str(tmp_path),
        "res_onnx",
    )
    return str(tmp_path / "res_onnx.onnx")


@pytest.fixture(scope="function")
def _mock_preprocess_onnxmodel_path(
    tmp_path: Path, mock_preprocess_nn_module: nn.Module
) -> str:
    """Export the ResNet-18 preprocessing to an ONNX file in a temporary directory.

    Args:
        tmp_path: Temporary directory of the test.
        mock_preprocess_nn_module: The stage as a module.

    Returns:
        Path of the file.
    """
    tmp_path.mkdir(parents=True, exist_ok=True)
    # Not 224x224, the size the preprocess resizes to: a trace made with a sample that already has the target size
    # records no resize at all, and the exported file then leaves every other image size as it is.
    sample_input = torch.rand(
        (3, 300, 400), generator=torch.Generator().manual_seed(0)
    ).numpy()
    model_conf = ModelConfig(
        ExportType.ONNX,
        mock_preprocess_nn_module,
        False,
        (TensorConfig("IMAGE__1", (3, -1, -1), "float32"),),
        (TensorConfig("IMAGE__2", (3, 224, 224), "float32"),),
        "cpu",
        {"dynamo": False},
    )
    model_conf._save((sample_input,), str(tmp_path), "pre_onnx")
    return str(tmp_path / "pre_onnx.onnx")


@pytest.fixture(scope="function")
def _mock_postprocess_onnxmodel_path(
    tmp_path: Path, mock_postprocess_nn_module: nn.Module
) -> str:
    """Export the ResNet-18 postprocessing to an ONNX file in a temporary directory.

    Args:
        tmp_path: Temporary directory of the test.
        mock_postprocess_nn_module: The stage as a module.

    Returns:
        Path of the file.
    """
    tmp_path.mkdir(parents=True, exist_ok=True)
    sample_input = torch.rand((1,), generator=torch.Generator().manual_seed(0)).numpy()
    model_conf = ModelConfig(
        ExportType.ONNX,
        mock_postprocess_nn_module,
        False,
        (TensorConfig("OUTPUT__1", (-1,), "float32"),),
        (TensorConfig("OUTPUT__2", (1,), "int64"),),
        "cpu",
        {"dynamo": False},
    )
    model_conf._save((sample_input,), str(tmp_path), "post_onnx")
    return str(tmp_path / "post_onnx.onnx")


@pytest.fixture(scope="function")
def _mock_resnet_torchmodel_path(
    tmp_path: Path, mock_resnet_nn_module: nn.Module
) -> str:
    """Export the ResNet-18 model to a TorchScript file in a temporary directory.

    Args:
        tmp_path: Temporary directory of the test.
        mock_resnet_nn_module: The stage as a module.

    Returns:
        Path of the file.
    """
    tmp_path.mkdir(parents=True, exist_ok=True)
    sample_input = torch.rand((3, 224, 224), generator=torch.Generator().manual_seed(0))
    sample_input = torch.unsqueeze(sample_input, 0).numpy()
    model_conf = ModelConfig(
        ExportType.TORCH,
        mock_resnet_nn_module,
        True,
        (TensorConfig("IMAGE__2", (-1, 3, -1, -1), "float32"),),
        (TensorConfig("OUTPUT__1", (-1, 1000), "float32"),),
        "cpu",
        {"dynamo": False},
    )
    model_conf._save((sample_input,), str(tmp_path), "res_torch")
    return str(tmp_path / "res_torch.pt")


@pytest.fixture(scope="function")
def _mock_preprocess_torchmodel_path(
    tmp_path: Path, mock_preprocess_nn_module: nn.Module
) -> str:
    """Export the ResNet-18 preprocessing to a TorchScript file in a temporary directory.

    Args:
        tmp_path: Temporary directory of the test.
        mock_preprocess_nn_module: The stage as a module.

    Returns:
        Path of the file.
    """
    tmp_path.mkdir(parents=True, exist_ok=True)
    # Not 224x224, the size the preprocess resizes to: a trace made with a sample that already has the target size
    # records no resize at all, and the exported file then leaves every other image size as it is.
    sample_input = torch.rand(
        (3, 300, 400), generator=torch.Generator().manual_seed(0)
    ).numpy()
    model_conf = ModelConfig(
        ExportType.TORCH,
        mock_preprocess_nn_module,
        False,
        (TensorConfig("IMAGE__1", (3, -1, -1), "float32"),),
        (TensorConfig("IMAGE__2", (3, 224, 224), "float32"),),
        "cpu",
        {"dynamo": False},
    )
    model_conf._save((sample_input,), str(tmp_path), "pre_torch")
    return str(tmp_path / "pre_torch.pt")


@pytest.fixture(scope="function")
def _mock_postprocess_torchmodel_path(
    tmp_path: Path, mock_postprocess_nn_module: nn.Module
) -> str:
    """Export the ResNet-18 postprocessing to a TorchScript file in a temporary directory.

    Args:
        tmp_path: Temporary directory of the test.
        mock_postprocess_nn_module: The stage as a module.

    Returns:
        Path of the file.
    """
    tmp_path.mkdir(parents=True, exist_ok=True)
    sample_input = torch.rand((1,), generator=torch.Generator().manual_seed(0)).numpy()
    model_conf = ModelConfig(
        ExportType.TORCH,
        mock_postprocess_nn_module,
        False,
        (TensorConfig("OUTPUT__1", (-1,), "float32"),),
        (TensorConfig("OUTPUT__2", (1,), "int64"),),
        "cpu",
        {"dynamo": False},
    )
    model_conf._save((sample_input,), str(tmp_path), "post_torch")
    return str(tmp_path / "post_torch.pt")
