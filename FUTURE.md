# Open items and direction

What the package does not do yet, in the order in which we expect to meet it. Each item names the evidence and what a
solution would involve.

## Security and robustness

| Item | Why it is open | Direction |
|---|---|---|
| Triton shared-memory API has no owner | Any client that reaches the server can read or overwrite registered regions | `TritonModel` sends `headers`, so the server can restrict the shared-memory API to clients that know a secret header (SECURITY.md). Regions per client or an authenticated gateway are on Triton's side. Whether Triton's restricted API group also covers inference requests that name a region is not verified |
| Credentials and TLS | `TritonModel` sends headers but has no TLS options | Add `ssl` and certificate arguments when a deployment crosses a network |
| Error messages | Triton errors can name regions and sizes | Wrap them in a short package error before 1.0, so that an application does not pass raw server messages on to its callers |
| TorchScript files | A `.pt` file is code | An opt-in switch to load TorchScript at all (before 1.0), signed manifests |
| Hash-pinned lock files | The toolchain files pin versions, not hashes | Regenerate with hashes and install with `--require-hashes` |
| Cache pages | The shared-memory cache never frees a page and does not merge idle pages | Evict or merge idle pages; today the advice is to leave the minimum unset |

## API

| Item | Direction |
|---|---|
| HTTP as the default protocol | HTTP sends items one after another; gRPC sends them together. Make gRPC the default before 1.0 |
| Names | `ModelConfig.inference_model` and `InferenceModel` look alike, but one is a backend model and the other the local chain of stages. Rename before 1.0 |
| Export configuration | A free `export_params` dict is replaced by `ExportConfig` and `QuantizationConfig` with a pass-through of the exporter's own arguments (`dynamic_shapes`, `check_trace`) |
| Single output | A single output is returned as a plain list and cannot be read by name; consider always returning `NamedOutputs` |
| Shape check at the stage level | An ensemble compares names, types, tensor counts and numbers of dimensions when it is built, and sizes only between two single-item stages; other size errors surface when it is saved. Compare sizes in every case |
| Torch tensors in an ensemble | `TritonModel` takes torch tensors, `ModelEnsemble` takes only NumPy arrays and lists and refuses a tensor. Let the ensemble take tensors too |
| `TorchModel.to` | Moves the held module in place; return a copy instead |

## Model families

1. **Ragged batches:** a padding option in the package instead of a hand-written preprocess stage.
2. **Strings and tokenizers:** a string dtype and a tokenizer stage.
3. **Generation loops, KV cache, streaming:** a backend kind that talks to a serving engine owning the loop (Triton's
   vLLM or TensorRT-LLM backends, ONNX Runtime's generate API), and a streaming call mode.
4. **bfloat16, int8, fp8:** extend the dtype list and the Triton mapping, with a test per backend.
5. **Models above 2 GB:** a matrix entry with external weight data.
6. **Transformers with a free sequence length:** the new torch ONNX exporter with `dynamic_shapes`, once `ExportConfig` exists.
7. **TorchScript's successor:** `torch.jit` is on its way out in newer torch; ahead-of-time compiled packages (`.pt2`)
   are the candidate for a file-based backend. A `torch.compile` export type is not planned: it produces no file.
8. **Outputs through shared memory,** for large outputs such as embeddings.
9. **Plug-in split:** the core package without domain code, and separate distributions for vision, audio and text.

## Project

- GPU and Triton tests have no hosted pipeline: GitHub's runners have no GPU, so the maintainers run them before a
  release.
