<p align="center">
  <img src="https://github.com/PromityLabs/deepbriq-inference-model/blob/master/docs/deepbriq.png?raw=true" alt="deepbriq" width="420">
</p>

<h3 align="center">Build your model from bricks, ship it as one.</h3>

<p align="center">
  <img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-e0643a">
  <img alt="Licence Apache-2.0" src="https://img.shields.io/badge/licence-Apache--2.0-f08a5d">
  <img alt="Backends: ONNX Runtime, PyTorch, Triton" src="https://img.shields.io/badge/runs%20on-ONNX%20Runtime%20%C2%B7%20PyTorch%20%C2%B7%20Triton-2b2b33">
</p>

---

**deepbriq-inference-model** is a Python library for putting trained PyTorch models into production together with
the code that prepares their input and reads their output. You write these three parts (preprocess, model and
postprocess) as ordinary PyTorch modules.
The library exports them, checks that every exported file computes the same result as your code, and saves them in
one folder. You load that folder with one line and call it like a function, on your own machine or on an
[NVIDIA Triton Inference Server](https://github.com/triton-inference-server/server).

```python
ensemble = ModelEnsemble("classifier", model, preprocess, postprocess, sample_input=(photo,))
ensemble.save("models")                                   # one folder, ready to copy or ship

classifier = ModelEnsemble.load("models/classifier", "cpu")
labels = classifier([photo_1, photo_2])                   # photos in, labels out
```

Why the three parts belong together: a neural network on its own is rarely useful. A photo must be resized and
normalised before the network sees it, and the network's raw scores must be turned into a label afterwards. When these
steps are deployed separately, they are easy to get out of step: a server that normalises differently from the
training code still gives answers, only wrong ones. Here the whole chain is exported, checked and versioned as one
piece.

```
            ┌────────────┐   ┌────────┐   ┌─────────────┐
 images ───▶│ preprocess │──▶│ model  │──▶│ postprocess │───▶ labels
            └────────────┘   └────────┘   └─────────────┘
                saved together in one folder, with config.json
                                  │
             ┌────────────────────┼─────────────────────┐
         ONNX Runtime          PyTorch            Triton server
                                               (HTTP or gRPC)
```

Watch the demo:

https://github.com/user-attachments/assets/a00b5119-da89-408c-b10c-2914d6e6c39c

## What you get

| If you need to… | the library… |
|---|---|
| ship a model with its preprocessing and postprocessing | exports all three stages (to ONNX or TorchScript), saves them in one folder with a `config.json` that describes them, and loads them back as one object. The same folder can be turned into a Triton model repository. |
| trust that the exported model behaves like your PyTorch code | runs every exported file on a sample input and compares the result with the original module. A file that computes something else is refused, and an older good file is never overwritten by it. |
| move from your laptop to a server without rewriting code | gives the local model and the Triton client the same call: a list of items goes in, and each output comes back as a list with one entry per item. |
| send large inputs to Triton quickly and safely | can pass data inside the request, through system shared memory or through GPU (CUDA) shared memory. Every request has a timeout, and you can cap how much data one call may carry. |
| avoid loading a model folder that was tampered with | checks every file against the SHA-256 checksum stored in `config.json`, and refuses files outside the model folder. A model folder is still code, so load only folders you trust; [SECURITY.md](https://github.com/PromityLabs/deepbriq-inference-model/blob/master/SECURITY.md) explains the details. |
| keep working when torch, ONNX Runtime or Triton is upgraded | is tested against the oldest supported and the newest releases of each of them. Every test compares the result with the original PyTorch module, so a change in any of these libraries shows up as a failing test ([how the testing works](https://github.com/PromityLabs/deepbriq-inference-model/blob/master/CONTRIBUTING.md#the-version-matrix)). |

## Install

You need Python 3.12 or newer. Installing takes two commands: the library, then ONNX Runtime, the engine that runs
ONNX models on your machine.

```
pip install deepbriq-inference-model
pip install onnxruntime          # to run models on the CPU
```

On a machine with an NVIDIA GPU, install the GPU build instead; it also runs models on the CPU:

```
pip install deepbriq-inference-model
pip install onnxruntime-gpu      # to run models on the GPU and the CPU
```

Install only one of the two builds of ONNX Runtime, never both: they replace each other's files and break.
This is why the library does not install ONNX Runtime for you.

The first command installs everything else: PyTorch, the ONNX exporter and the client for Triton servers. With it
alone you can already export models, save them and send them to a Triton server. Without ONNX Runtime, the library
cannot check the exported files (it shows a warning when it skips the check) and cannot run ONNX models locally.

## Quick start

This example builds a tiny image classifier and takes it from Python code to a running server. The classifier has
three stages: the *preprocess* turns a photo into an image of floating-point numbers, the *model* gives a score to
each of four classes, and the *postprocess* picks the class with the best score.

Steps 1 to 4 run on your CPU. Step 5 serves the same classifier on a Triton server, which needs Docker. If you prefer to run the steps cell by cell, the same code is in the notebook
[`examples/quick_start.ipynb`](https://github.com/PromityLabs/deepbriq-inference-model/blob/master/examples/quick_start.ipynb).

### 1. Three processing stages

Each stage is an ordinary `torch.nn.Module`. Together they take a photo and return the number of its best class.

```python
import numpy as np
import torch
from torch import nn

from deepbriq_inference_model import FLEX, ExportType, ModelConfig, ModelEnsemble, TensorConfig

torch.manual_seed(0)  # the classifier gets the same random weights on every run


class Preprocess(nn.Module):
    """One photo (height, width, 3; uint8) -> a float image (3, height, width) with values from 0 to 1."""

    def forward(self, photo):
        return photo.permute(2, 0, 1).float() / 255.0


class Classifier(nn.Module):
    """A small convolutional network: a batch of images -> one score per class (4 classes)."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 4)
        )

    def forward(self, images):
        return self.body(images)


class Postprocess(nn.Module):
    """The scores of one image -> the number of its best class."""

    def forward(self, scores):
        return scores.argmax(dim=0, keepdim=True)
```

### 2. Inputs, outputs

The library needs to know what each stage takes and returns. A `TensorConfig` describes one tensor by its name, shape
and data type. `ModelConfig` wraps a stage: the export format, the module, whether it works on a batch, its inputs
and its outputs.

The model stage works on a *batch* of images, so the first axis of its tensors is `FLEX`, which means "any size". The
preprocess and the postprocess work on one photo at a time (`False` in the third argument).

```python
preprocess = ModelConfig(
    ExportType.ONNX, Preprocess(), False,
    (TensorConfig("PHOTO", (32, 32, 3), "uint8"),),
    (TensorConfig("IMAGE", (3, 32, 32), "float32"),),
)
model = ModelConfig(
    ExportType.ONNX, Classifier(), True,
    (TensorConfig("IMAGE", (FLEX, 3, 32, 32), "float32"),),
    (TensorConfig("SCORES", (FLEX, 4), "float32"),),
)
postprocess = ModelConfig(
    ExportType.ONNX, Postprocess(), False,
    (TensorConfig("SCORES", (4,), "float32"),),
    (TensorConfig("CLASS", (1,), "int64"),),
)
```

The output of one stage is the input of the next, so their names, types and shapes must match. The library checks
most of this when you build the ensemble in step 3, and the rest when it runs the exported files during saving.

### 3. Building and saving the ensemble

The sample input is one example photo. The library exports each stage with it, runs every exported file on it and
compares the result with your module. If they differ, saving stops with an error.

```python
photo = np.random.default_rng(0).integers(0, 256, (32, 32, 3), dtype=np.uint8)

ensemble = ModelEnsemble("classifier", model, preprocess, postprocess, sample_input=(photo,))
ensemble.save("models")
```

You now have a folder you can copy, version or ship:

```
models/classifier/
├── config.json              the description of all stages, with a checksum of every file
├── preprocess.onnx
├── model.onnx
└── postprocess.onnx
```

With newer versions of torch, a stage may also get a `<stage>.onnx.data` file that holds its weights. It is part of
the folder like the other files.

### 4. Load it and call it

```python
loaded = ModelEnsemble.load("models/classifier", "cpu")

classes = loaded([photo, 255 - photo])   # a list of photos in, a list of results out
print(classes)                           # one entry per photo, in order
```

The loaded ensemble needs no Python class of yours: the folder is enough, and it can be loaded on another machine.

### 5. Serving on Triton

Write a Triton model repository from the same ensemble:

```python
ensemble.export_triton("model_repository")      # one Triton model per stage, plus "classifier_ensemble"
```

Start a Triton server on that folder with Docker. This command runs it on the CPU; add `--gpus all` to use the GPUs
of the machine.

```
docker run --rm -p 8000:8000 -p 8001:8001 -v "$PWD/model_repository:/models" \
    nvcr.io/nvidia/tritonserver:26.11-py3 tritonserver --model-repository=/models
```

Call it from anywhere, with the same call as before:

```python
from deepbriq_inference_model.models import TritonModel

remote = TritonModel("localhost:8001", "classifier_ensemble", protocol="grpc")
classes = remote([photo, 255 - photo])          # the same answer, computed by the server
print(classes)
remote.close()
```

## Recipes

Each recipe changes a line or two of the quick start.

**Run the model on a GPU.** Pass the device when you load: `ModelEnsemble.load("models/classifier", "cuda")`. ONNX
stages need `onnxruntime-gpu` for this (see [Install](#install)). Preprocess and postprocess stay on the CPU.

A TorchScript (`.pt`) stage may run only on the kind of device it was saved on: tracing writes into the file the
device of tensors that the model creates itself (an `nn.LSTM` without an initial state does this). Save the model
stage on the device you will run it on, and preprocess and postprocess on the CPU.

**Write a specific ONNX opset.** Each stage is written with the default opset of the installed torch, which differs
between torch releases. To ask for another one, set it per stage:
`ModelConfig(..., export_params={"opset_version": 18})`.

**Use a model that is already an `.onnx` file.** Give the path as the `model` of a `ModelConfig` instead of
a module. The file is copied into the ensemble, together with its weight files.

**Get several outputs by name.** A model with several outputs returns a tuple that unpacks by position and reads by
name: `boxes, scores = model(photos)` or `model(photos)["boxes"]`.

**Protect a service from huge requests.** Set the limits when you build or load:
`ModelEnsemble.load("models/classifier", "cpu", max_items_per_call=64, max_bytes_per_call=256 * 2**20)`. The same two
settings exist on `TritonModel`.

**Send big images to Triton faster.** Put the data in shared memory instead of the request:
`TritonModel(..., transfer_mode="system_shared_memory", shared_memory_max_size_bytes=2**28)`. Use
`"cuda_shared_memory"` when the data already sits on the GPU. The notebook
[`examples/shared_memory_example.ipynb`](https://github.com/PromityLabs/deepbriq-inference-model/blob/master/examples/shared_memory_example.ipynb) shows it step by step.

## Troubleshooting

**ONNX stages do not run on the GPU.** Only one build of ONNX Runtime may be installed: `pip list | grep onnxruntime`
should show `onnxruntime-gpu` alone. If `onnxruntime` is there too (another package may have brought it), uninstall
both and install `onnxruntime-gpu` again.

**`No module named 'pkg_resources'` when the Triton client is imported.** `tritonclient` 2.69 to 2.71 need
`setuptools<82`. Install it, or a newer `tritonclient`.

**`load` says that a file "does not match the sha256 recorded in config.json".** The file changed after the ensemble
was saved. Restore it, or save the ensemble again from its modules.

**`save` refuses a stage because its export computes something else.** The exported file gave another result than
the module on the sample input. A frequent cause is Python control flow in `forward` that depends on the values of
the input: the TorchScript-based exporter (the default up to torch 2.8) traces the model and keeps only the branch
that the sample took. Write that part with tensor operations, and give a sample that is typical for your data.

**A call to Triton fails after 15 seconds.** That is the default time one request may take. Pass a larger
`timeout_seconds` to `TritonModel` for slow models, and check that the server has loaded the model (its log names
every model it loads).

**Shared memory fails between containers.** The client and the Triton server must share the IPC namespace, and the
shared-memory cache must be large enough for the data of one call (`shared_memory_max_size_bytes`).

## Notebooks

Each notebook starts with what it does and what you need, and explains every cell. To run them, clone this repository, install Jupyter (`pip install jupyterlab`) and ONNX Runtime (see [Install](#install)), and start them from the `examples/` folder.

| Notebook | What it shows |
|---|---|
| [`examples/quick_start.ipynb`](https://github.com/PromityLabs/deepbriq-inference-model/blob/master/examples/quick_start.ipynb) | The five steps of the quick start, to run and change: three small stages, one ensemble, save, load, call, and serve on Triton |
| [`examples/ensemble_model_example.ipynb`](https://github.com/PromityLabs/deepbriq-inference-model/blob/master/examples/ensemble_model_example.ipynb) | A pretrained ResNet-18 with resizing, normalising and a class picker, built, called on a real photo, saved and loaded back (it downloads the weights on the first run) |
| [`examples/shared_memory_example.ipynb`](https://github.com/PromityLabs/deepbriq-inference-model/blob/master/examples/shared_memory_example.ipynb) | The ensemble of the quick start called on Triton through system shared memory; run the quick start notebook first |

## Learn more

| Page | What it covers |
|---|---|
| [CONTRIBUTING.md](https://github.com/PromityLabs/deepbriq-inference-model/blob/master/CONTRIBUTING.md) | How to set up, test and change the package |
| [SECURITY.md](https://github.com/PromityLabs/deepbriq-inference-model/blob/master/SECURITY.md) | What the package trusts, how to report a vulnerability |
| [FUTURE.md](https://github.com/PromityLabs/deepbriq-inference-model/blob/master/FUTURE.md) | What the package does not do yet, and where it is going |

## Licence

Apache License 2.0, see [LICENSE](https://github.com/PromityLabs/deepbriq-inference-model/blob/master/LICENSE) and [NOTICE](https://github.com/PromityLabs/deepbriq-inference-model/blob/master/NOTICE).

<p align="center">Made with 💙 by <a href="https://promity.com/" target="_blank">Promity sp. z o. o.</a></p>
