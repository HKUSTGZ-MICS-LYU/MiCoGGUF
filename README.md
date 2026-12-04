# MiCoGGUF

Hardware-aware mixed-precision GGUF quantization search and latency proxy integration for [MiCo-python](https://github.com/HKUSTGZ-MICS-LYU/MiCo-python) and `llama.cpp`.

## Scope (Phase 1)

- **Quantization-only search**: Per-tensor `ggml_type` mixed-precision optimization under memory (BPW / bytes) and hardware latency constraints via `MiCoSearcher`.
- **Hardware latency proxy**: `llama-bench` operator profiling and end-to-end prefill/decode latency prediction via `MiCoProxy`.
- **Export**: Zero-intrusion GGUF generation compatible with standard `llama-quantize --tensor-type` and downstream `llama.cpp` runtimes.
