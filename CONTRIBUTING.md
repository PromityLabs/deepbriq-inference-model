# Contributing to deepbriq-inference-model

Thank you for helping. Changes come in as pull requests on GitHub, and GitHub Actions tests every pull request on all
the versions we support. Your own machine only needs the quick checks of section 2. How to *use* the package is in
the [README](README.md).

## 1. The workflow

1. Fork the repository on GitHub and make a branch in your fork. Keep the change small: one thing per pull request.
2. Set up the package and run the unit tests (section 2).
3. Change the code and write a test for it (sections 3 and 4).
4. Push the branch and open a pull request against `master`. Say what changed and why.
5. The pull request runs the checks of section 5. When one fails, its log names the failing test; section 4 says how
   to run it on your machine.

## 2. Set up (10 minutes)

You need [uv](https://docs.astral.sh/uv/). It builds each test environment on first use and downloads the Python
version that the environment names, so nothing else has to be installed.

```
git clone https://github.com/<your account>/deepbriq-inference-model
cd deepbriq-inference-model
TOOLCHAIN_FLAVOR=cpu tests/infra/make_venv.sh torch-latest
source build/toolchains/cpu/torch-latest/bin/activate
pytest -m unit
```

`make_venv.sh` builds the newest test environment with the CPU builds of torch and ONNX Runtime (about 1 GB), and
`pytest -m unit` runs about 510 tests on the CPU, without Docker. The first run downloads the pretrained ResNet-18 weights
(45 MB) through torchvision, which keeps them in its cache. If the tests pass, your setup works, and they are the tests
to run while you change the code.

## 3. Write the change

Write the code the way the surrounding code is written:

- format with `black`;
- type hints on every function;
- a Google-style docstring on every module, class, function, test and fixture: what it does and where it fits, so
  that someone who has never seen the code understands it; then its arguments, return value and exceptions.

A good test can fail: its data must separate the right answer from the wrong ones, and its tolerance is chosen before
you look at the measured error. A tolerance fitted to the result accepts whatever the code does.

## 4. The tests

### What is where

| Path | What it holds |
|---|---|
| `tests/test_*.py`, `tests/test_models/`, `tests/test_triton_config/` | unit tests, one file per part of the package (`test_tensor_config.py` tests `tensor_config.py`, and so on) |
| `tests/test_triton_model*.py` | the Triton client, against a fake server in Python: no Docker needed |
| `tests/test_fuzz.py` | property tests with generated inputs (Hypothesis); `HYPOTHESIS_PROFILE=nightly` runs 20000 examples per test instead of 200 |
| `tests/conftest.py` | shared fixtures (the ResNet-18 pipeline, the Triton server) and the rule that gives each test its layer |
| `tests/matrix/` | the version matrix (below) |
| `tests/data/` | test pictures (sources and licences in `SOURCES.txt`) and `delayed_echo`, a tiny Triton model that answers after a given delay |
| `tests/envs/` | one file per test environment, pinning torch, ONNX Runtime and every other package |
| `tests/infra/` | the scripts that run each layer; each one explains itself in its first lines |

### Layers

Every test belongs to one layer, given by a pytest marker. `tests/conftest.py` sets the marker from what the test
needs, so a new test usually needs no marker.

| Marker | What it needs | Where it runs |
|---|---|---|
| `unit` | the CPU only | `pytest -m unit`, and every pull request |
| `export`, `run` | the files written by the matrix export | every pull request (`test_cpu.sh` on your machine) |
| `e2e` | Docker and a Triton server, which the tests start themselves | the GPU path (`test_gpu.sh`) |
| `gpu` | a CUDA device | the GPU path (`test_gpu.sh`) |

To run one file or one test: `pytest tests/test_tensor_config.py` or `pytest tests/test_tensor_config.py -k shape`.

### The version matrix

The package must work with several versions of torch, ONNX Runtime and Triton. The matrix checks this in three
stages:

1. **Catalogue** (`tests/matrix/catalogue.py`): small generated models with test items, one for each kind of model
   we support (one input, several inputs and outputs, a three-stage chain, integer data, a language model step and
   so on). `test_catalogue.py` (a unit test) checks that the items differ enough that a swapped or misread item would
   be seen.
2. **Export** (`test_export.py`): every torch environment saves every catalogue model, in every export mode, into
   `<artefacts>/<environment>/<model>/<mode>/`. The models are on the CPU while they are exported on the CPU path,
   and on CUDA on the GPU path, and each saved ensemble is checked by loading it on the same device.
   `descriptor.json` there holds the versions, the export device and, when the export
   failed, the error.
3. **Run** (`test_run_local.py`, `test_run_triton.py`): every environment loads the files of every exporter, runs them
   with its own ONNX Runtime (on the CPU, or the GPU on the GPU path) or calls them on a Triton server, and compares
   each result with the output of the PyTorch model, within a tolerance fixed in advance.

So the files of every torch are run by every ONNX Runtime and every Triton release. One cell is expected to fail and
is marked in `test_export.py`: the old ONNX exporter of the older torch releases cannot export `torch.stft` with complex
output. The mark is strict, so a torch that fixes it turns the cell into a failure, and the mark is removed.

Two helpers run all of it on your machine, without options:

- `tests/infra/test_cpu.sh`: what every pull request runs (unit tests, export, run on the CPU) for every environment.
  It builds the environments in `build/` (about 1 GB each) and writes the results to `build/matrix-cpu/`.
- `tests/infra/test_gpu.sh`: the GPU and Triton tests. It needs a GPU and Docker; the environments with the CUDA
  builds take 6 to 7 GB each, and Docker pulls the Triton images (about 15 GB each). Results go to
  `build/matrix-gpu/`; the log of each Triton server to `build/matrix-gpu/triton-<release>.log`.

To repeat one step, call its script with the environment, for example
`TOOLCHAIN_FLAVOR=cpu TOOLCHAIN=torch-2.8 DEEPBRIQ_MODEL_ARTEFACTS=$PWD/build/matrix-cpu tests/infra/export_onnx.sh`.

### Adding a model to the matrix

1. Write its stages as `nn.Module`s and add an `Entry` to `tests/matrix/catalogue.py`: the model, test items that
   differ from each other and from the trace sample, and the exporter settings a stage needs (`Stage.export_params`).
   Append it at the end of the list: the random generator is shared, so inserting an entry changes the data of the
   others.
2. Run `pytest tests/matrix/test_catalogue.py`, then open the pull request. Its `export` and `run` jobs show the
   versions on which the model fails.

## 5. What a pull request checks

The workflow `.github/workflows/ci.yml` runs these jobs, also for pull requests from forks (without secrets and with
a read-only token):

| Job | What it checks |
|---|---|
| `static` | ruff with the security rules and bandit on `src`; builds the wheel and the sdist, checks them with `twine`, installs the wheel into a clean environment and runs the unit tests against it; lists known advisories of the newest environment's packages (shown, never failing) |
| `unit` | the unit tests, once for each torch |
| `export` | the matrix export with each torch |
| `run` | every export run on the CPU with the ONNX Runtime of each environment |

The environments are the files of `tests/envs/cpu/` (`tests/envs/gpu/` holds the same ones with the CUDA builds; a
version change edits both). A file named `torch-*` is a torch to test, and every file is an ONNX Runtime to test; the
first line of a file names its Python. Adding or removing a file changes what the workflow and the helpers test.

The static checks and the advisory check also run on your machine: `tests/infra/check_static.sh` and
`tests/infra/check_dependencies.sh torch-latest`.

## 6. For maintainers

**GPU and Triton tests.** GitHub's runners have no GPU, so before a release `tests/infra/test_gpu.sh` runs on a
machine with a GPU and Docker. The Triton releases it tests are listed at its top.

**Release to PyPI.**

1. Set `__version__` in `src/deepbriq_inference_model/__init__.py` and merge it to `master`.
2. Tag that commit `v<version>` (for example `v0.1.0`) and push the tag.
3. The workflow runs the same jobs as for a pull request. When they all pass, the job `publish` checks that the tag
   matches the version and uploads the wheel and sdist that the `static` job checked.
