# Security policy

## What the package trusts

deepbriq-inference-model runs models, and it treats its inputs and its configuration differently.

- **Inference inputs** (arrays, tensors, their shapes, dtypes and the number of items) may come from untrusted
  sources. The package refuses what it cannot handle with an error: wrong dtype, wrong shape, a lossy dtype
  conversion, a call above `max_items_per_call` or `max_bytes_per_call`, an answer from the server that does not
  match the model's metadata. Set the two limits to what your application can afford, and do not show the error
  messages of the package or of Triton to untrusted callers: they can name regions, sizes and paths.
- **Model directories are code.** Loading a TorchScript file runs the program it contains, and ONNX files are parsed
  by ONNX Runtime. `config.json` and every model file must come from you or from a source you trust
  (PyTorch's own policy: "TorchScript models should be treated the same way as locally executable code from an
  unknown source", [PyTorch security policy](https://github.com/pytorch/pytorch/blob/main/SECURITY.md)). The package
  does not sandbox a model.
- **Checks on a model directory.** Model files and ONNX weight files must lie inside the model directory, symbolic
  links are followed before the comparison, and `config.json` records a SHA-256 checksum of each file that `load`
  verifies before it parses anything. A checksum shows that a stored model changed afterwards. It does not prove that a
  model is safe: whoever can write the files can write a matching checksum.
- **The Triton server** is trusted to run the models. Keep it on a private network. Triton's shared-memory API lets
  any client that reaches the server read and write the registered regions, so do not expose its ports, restrict its
  API groups with a header and pass the header with `headers=`, and share the IPC namespace only between the client
  and the server containers.

## Known limits

- The package does not authenticate or encrypt the connection to Triton (headers are supported, TLS is not yet).
- Dependencies are pinned by version in the test environments, not by hash. Every pull request looks up the
  packages of the newest environment in the advisory database (`tests/infra/check_dependencies.sh`) and shows what
  it finds; the older environments pin old releases on purpose and are not audited. Older releases of ONNX contain
  advisories for external-data path traversal and parsing faults that are fixed in 1.21.0 and 1.22.0; use a recent
  ONNX and ONNX Runtime in production.
- Verbose mode (`DEEPBRIQ_TRITON_VERBOSE=1`) prints the data of requests.

## Supported versions

| Version | Security fixes |
|---|---|
| the latest release | yes |
| older releases | no |

## Reporting a vulnerability

Report it privately through the repository's private vulnerability reporting (Security tab, "Report a vulnerability").
Do not open a public issue. Give the version, a description, and a minimal example if you have one.

We acknowledge a report within 5 working days and give an assessment within 30 days. A fix is released as a patch
version, and the advisory is published when the fix is available.
