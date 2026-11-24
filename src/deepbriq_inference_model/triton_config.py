"""Write a Triton model repository from an ensemble: one ``config.pbtxt`` and model file per stage.

``ModelEnsemble.export_triton`` writes the repository and uses the functions here to produce each ``config.pbtxt``.
The data types come from the ``TensorConfig`` of each stage, the shapes of an ONNX stage from its file. Uses
tritonclient.
"""

from google.protobuf import text_format
from tritonclient.grpc import model_config_pb2

from . import ModelConfig, TensorConfig
from .model_ensemble import MAX_BATCH_SIZE
from .models import ONNXModel
from .tensor_config import FLEX
from .types import DTypeStr, ExportType


def dtype_str_2_triton_enum(dtype: DTypeStr) -> int:
    """Convert a dtype name such as ``"float32"`` to the Triton data type constant (``TYPE_FP32``).

    Called for every input and output when a ``config.pbtxt`` is written. The name ``"bool"`` is accepted here
    although ``TensorConfig`` does not support it.

    Args:
        dtype: Type name in plain text.

    Returns:
        The Triton enum value.

    Raises:
        ValueError: When the name is not known.
    """
    if dtype == "bool":
        return model_config_pb2.TYPE_BOOL
    if dtype == "uint8":
        return model_config_pb2.TYPE_UINT8
    if dtype == "int32":
        return model_config_pb2.TYPE_INT32
    if dtype == "int64":
        return model_config_pb2.TYPE_INT64
    if dtype == "float16":
        return model_config_pb2.TYPE_FP16
    if dtype == "float32":
        return model_config_pb2.TYPE_FP32
    if dtype == "float64":
        return model_config_pb2.TYPE_FP64
    raise ValueError("Improper value for dtype string")


def onnx_shapes(path: str) -> dict[str, tuple[int, ...]]:
    """Read the shape of every input and output of an ONNX file, by tensor name.

    Triton compares the configuration with the file, so the configuration of an ONNX stage must give the dimensions the
    file has, not the ones the stage declares: an export can leave a dimension open that was declared fixed.
    Called by ``ModelEnsemble.export_triton`` for each ONNX stage.

    Args:
        path: The ONNX file.

    Returns:
        Shapes in which a dimension that the file leaves open (named or unknown) is ``FLEX``.
    """
    session = ONNXModel(path, "cpu").ort_sess
    tensors = session.get_inputs() + session.get_outputs()
    return {
        tensor.name: tuple(
            dim if isinstance(dim, int) else FLEX for dim in tensor.shape
        )
        for tensor in tensors
    }


def triton_dims(
    io: TensorConfig, batch: bool, shapes: dict[str, tuple[int, ...]] | None = None
) -> list[int]:
    """Give the shape of a tensor as Triton wants it in ``config.pbtxt``: without the batch dimension.

    Triton adds the batch dimension itself for a model that has a maximum batch size.

    Args:
        io: Declaration of the tensor.
        batch: Whether the stage of the tensor takes a batch.
        shapes: Shapes to use instead of the declared one, by tensor name (see ``onnx_shapes``).

    Returns:
        The shape of the tensor, without the first dimension when ``batch`` is True.

    Raises:
        ValueError: When a shape in ``shapes`` has another number of dimensions than the tensor declares, or a
            batched tensor has no dimension besides the batch dimension.
    """
    shape = (shapes or {}).get(io.name, io.shape)
    if len(shape) != len(io.shape):
        raise ValueError(
            f"tensor {io.name!r} has {len(shape)} dimensions in the model file, the config declares {len(io.shape)}"
        )
    if batch:
        if len(shape[1:]) <= 0:
            raise ValueError(
                "Can't produce triton config with empty dimensions, "
                "batch dimension is implicit in Triton"
            )
        return list(shape[1:])
    return list(shape)


def require_open_batch_dimension(
    model_conf: ModelConfig, shapes: dict[str, tuple[int, ...]] | None
) -> None:
    """Refuse a batched ONNX stage whose file fixes the batch dimension.

    Called by ``to_triton_protobuf`` before the configuration is written.

    Triton rejects such a model when it loads ("the first dimension must be -1"), and the ensemble that uses it then
    only shows up as an unknown model. Failing here names the tensor instead.

    Args:
        model_conf: The stage; only a batched ONNX stage is checked.
        shapes: The shapes read from the ONNX file, by tensor name (see ``onnx_shapes``); the declared shapes are
            used for a tensor that is missing.

    Raises:
        ValueError: Naming the first tensor whose first dimension is fixed.
    """
    if model_conf.export_type != ExportType.ONNX or not model_conf.batch:
        return
    for tensor in (*model_conf.inputs, *model_conf.outputs):
        first_dim = (shapes or {}).get(tensor.name, tensor.shape)[0]
        if first_dim != FLEX:
            raise ValueError(
                f"tensor {tensor.name!r} of a batched ONNX stage has the fixed first dimension {first_dim}: "
                "Triton cannot serve it. Declare the batch dimension as FLEX when the stage is exported."
            )


def to_triton_protobuf(
    model_conf: ModelConfig,
    model_name: str,
    shapes: dict[str, tuple[int, ...]] | None = None,
    max_batch_size: int = MAX_BATCH_SIZE,
) -> str:
    """Write the Triton ``config.pbtxt`` text of one stage.

    The stage becomes a Triton model on the ONNX Runtime or the PyTorch platform, with its inputs, outputs and,
    for a batched stage, dynamic batching.

    Args:
        model_conf: The stage.
        model_name: Name of the Triton model.
        shapes: Shapes to use instead of the declared ones, by tensor name (see ``onnx_shapes``).
        max_batch_size: Triton's maximum batch size for a stage whose batch dimension is flexible.

    Returns:
        The configuration as protobuf text.

    Raises:
        ValueError: As ``triton_dims`` and ``require_open_batch_dimension``, or when a dtype is unknown.
    """
    require_open_batch_dimension(model_conf, shapes)
    if model_conf.export_type == ExportType.ONNX:
        platform = "onnxruntime_onnx"
    else:
        platform = "pytorch_libtorch"
    triton_conf = model_config_pb2.ModelConfig()
    triton_conf.name = model_name
    triton_conf.platform = platform
    batch_size = (
        max_batch_size if model_conf.batch_size == FLEX else model_conf.batch_size
    )
    triton_conf.max_batch_size = batch_size

    for inp in model_conf.inputs:
        mi = triton_conf.input.add()
        mi.name = inp.name
        mi.dims.extend(triton_dims(inp, model_conf.batch, shapes))
        mi.data_type = dtype_str_2_triton_enum(inp.dtype)
    for out in model_conf.outputs:
        mi = triton_conf.output.add()
        mi.name = out.name
        mi.dims.extend(triton_dims(out, model_conf.batch, shapes))
        mi.data_type = dtype_str_2_triton_enum(out.dtype)
    if batch_size > 0:
        triton_conf.dynamic_batching.preferred_batch_size.append(batch_size)
    return text_format.MessageToString(triton_conf, use_short_repeated_primitives=True)


def to_ensemble_protobuf(models: list[tuple[str, ModelConfig]], model_name: str) -> str:
    """Write the Triton ``config.pbtxt`` text of the ensemble that chains the stages by tensor name.

    The ensemble takes the inputs of the first stage and gives the outputs of the last one. Each step passes
    its tensors to the next step under the same names.

    Args:
        models: Pairs of Triton model name and stage, in the order they run.
        model_name: Name of the ensemble.

    Returns:
        The configuration as protobuf text.

    Raises:
        ValueError: When a dtype is unknown or a batched first stage has no dimension besides the batch one.
    """
    triton_conf = model_config_pb2.ModelConfig()
    triton_conf.name = model_name
    triton_conf.platform = "ensemble"
    triton_conf.max_batch_size = 0
    es = triton_conf.ensemble_scheduling
    for inp in models[0][1].inputs:
        mi = triton_conf.input.add()
        mi.name = inp.name
        mi.dims.extend(triton_dims(inp, models[0][1].batch))
        mi.data_type = dtype_str_2_triton_enum(inp.dtype)
    for out in models[-1][1].outputs:
        mi = triton_conf.output.add()
        mi.name = out.name
        mi.dims.extend(triton_dims(out, models[-1][1].batch))
        mi.data_type = dtype_str_2_triton_enum(out.dtype)
    for model_name, model_conf in models:
        ensemble_step = es.step.add()
        ensemble_step.model_name = model_name
        ensemble_step.model_version = -1
        for inp in model_conf.inputs:
            ensemble_step.input_map[inp.name] = inp.name
        for out in model_conf.outputs:
            ensemble_step.output_map[out.name] = out.name
    return text_format.MessageToString(triton_conf, use_short_repeated_primitives=True)
