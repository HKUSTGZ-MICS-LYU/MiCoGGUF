"""Export mixed-precision GGUF recipes with zero-intermediate-F16 streaming and auto-cleanup.

Default behavior (optimized for large models like 9B / 35B-A4B):
  - **Skip intermediate F16 GGUF**: ``export_gguf_direct_from_hf`` streams tensors
    one-by-one from HuggingFace safetensors -> ``libggml-base.so`` quantization ->
    final ``.gguf`` file using ``llama.cpp/conversion`` with O(1-tensor) RAM and
    zero intermediate F16 ``.gguf`` file on disk.
  - **Use-and-delete temporary GGUFs**: ``temporary_gguf(..., keep=False)`` deletes
    transient benchmark/baseline ``.gguf`` files immediately on context exit while
    exposing ``keep=True`` / ``keep_intermediate_f16=True`` when retention is desired.
"""

from __future__ import annotations

import contextlib
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence

import numpy as np

from .fake_quant import _get_ggml_bridge
from .profiler.bench_runner import find_llama_cpp_bin
from .qtypes import get_quant_spec, normalize_qtype
from .tensor_map import GGUFModelMap, resolve_hf_model_dir


@dataclass(frozen=True)
class ExportVerifyResult:
    """Verification report for an exported mixed-precision ``.gguf`` file."""

    output_path: str
    file_bytes: int
    estimated_payload_bytes: int
    n_checked_tensors: int
    mismatches: Dict[str, tuple]

    @property
    def exact_type_match(self) -> bool:
        return len(self.mismatches) == 0


@contextlib.contextmanager
def temporary_gguf(
    path: str | Path,
    *,
    keep: bool = False,
) -> Iterator[Path]:
    """Manage a transient ``.gguf`` file: delete on exit by default, retain if ``keep=True``.

    Ensures temporary baseline or benchmark GGUF files are cleaned up even if
    an exception is raised during evaluation.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        yield target
    finally:
        if not keep and target.is_file():
            try:
                target.unlink()
            except OSError:
                pass


def find_llama_cpp_root(llama_cpp_dir: Optional[str | Path] = None) -> Path:
    """Locate the root of the ``llama.cpp`` source tree containing ``conversion/``."""
    candidates: List[Path] = []
    if llama_cpp_dir is not None:
        base = Path(llama_cpp_dir)
        candidates.extend([base, base.parent, base.parent.parent])

    env_dir = os.environ.get("LLAMA_CPP_DIR")
    if env_dir:
        base = Path(env_dir)
        candidates.extend([base, base.parent, base.parent.parent])

    candidates.append(Path.home() / "private" / "llama.cpp")

    for c in candidates:
        if (c / "conversion").is_dir() and (c / "convert_hf_to_gguf.py").is_file():
            return c.resolve()

    raise FileNotFoundError(
        "Could not locate llama.cpp source tree (conversion/ + convert_hf_to_gguf.py). "
        "Set LLAMA_CPP_DIR or pass llama_cpp_dir."
    )


def write_tensor_type_file(
    model_map: GGUFModelMap,
    scheme: Sequence[str],
    path: str | Path,
) -> Path:
    """Write a ``llama-quantize --tensor-type-file`` mapping every searchable tensor."""
    qdict = model_map.to_gguf_qtype_dict(scheme)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for gguf_name, qtype in qdict.items():
        spec = get_quant_spec(qtype)
        escaped = re.escape(gguf_name)
        lines.append(f"^{escaped}$={spec.cli_name}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def verify_gguf_types(
    gguf_path: str | Path,
    model_map: GGUFModelMap,
    scheme: Sequence[str],
) -> ExportVerifyResult:
    """Verify every searchable tensor in ``gguf_path`` matches the requested ``ggml_type``."""
    import gguf

    expected = model_map.to_gguf_qtype_dict(scheme)
    reader = gguf.GGUFReader(str(gguf_path))
    actual = {t.name: normalize_qtype(t.tensor_type.name) for t in reader.tensors}

    mismatches: Dict[str, tuple] = {}
    for name, exp_q in expected.items():
        act_q = actual.get(name)
        if act_q != exp_q:
            mismatches[name] = (exp_q, act_q)

    path = Path(gguf_path)
    return ExportVerifyResult(
        output_path=str(path),
        file_bytes=path.stat().st_size,
        estimated_payload_bytes=model_map.estimate_nbytes(scheme),
        n_checked_tensors=len(expected),
        mismatches=mismatches,
    )


class _LazyGGMLQuantTensor:
    """Lazy tensor adapter that quantizes a single tensor on demand inside ``GGUFWriter``.

    During ``GGUFWriter.write_tensors_to_file()``, ``tofile(fout)`` is called once
    per tensor and then ``ti.tensor`` is cleared, keeping peak RAM to O(1 tensor).
    """

    def __init__(
        self,
        source_tensor,
        logical_shape: Sequence[int],
        qtype: str,
        bridge,
        imatrix_np: Optional[np.ndarray] = None,
    ):
        self._source = source_tensor
        self._logical_shape = tuple(int(d) for d in logical_shape)
        self._qtype = normalize_qtype(qtype)
        self._spec = get_quant_spec(self._qtype)
        self.nbytes = self._spec.nbytes(self._logical_shape)
        if self._spec.is_float:
            # F32 / F16 / BF16: keep logical shape with matching numpy dtype
            self.shape = self._logical_shape
            self.dtype = (
                np.dtype(np.float32)
                if self._qtype == "F32"
                else (np.dtype(np.float16) if self._qtype == "F16" else np.dtype(np.uint8))
            )
            if self._qtype == "BF16":
                self.shape = self._logical_shape[:-1] + (self._logical_shape[-1] * 2,)
        else:
            # Quantized types: GGUFWriter expects byte_shape when dtype=uint8
            row_bytes = (self._logical_shape[-1] // self._spec.block_size) * self._spec.type_size_bytes
            self.shape = self._logical_shape[:-1] + (row_bytes,)
            self.dtype = np.dtype(np.uint8)
        self._bridge = bridge
        self._imatrix_np = imatrix_np

    def tofile(self, fout) -> None:
        import gguf

        if isinstance(self._source, gguf.LazyBase):
            arr = gguf.LazyNumpyTensor.to_eager(self._source)
        else:
            arr = np.asarray(self._source)

        f32 = np.ascontiguousarray(arr, dtype=np.float32)
        del arr

        if self._qtype == "F32":
            raw = f32.view(np.uint8)
        elif self._qtype == "F16":
            raw = np.ascontiguousarray(f32, dtype=np.float16).view(np.uint8)
        elif self._qtype == "BF16":
            raw = gguf.quants.quantize(f32, gguf.GGMLQuantizationType.BF16)
        else:
            raw = self._bridge.quantize_raw(f32, self._qtype, imatrix_np=self._imatrix_np)
        del f32

        raw.tofile(fout)
        self._source = None


def export_gguf_direct_from_hf(
    hf_model_or_dir: str | Path,
    output_gguf: str | Path,
    model_map: GGUFModelMap,
    scheme: Sequence[str],
    *,
    imatrix_map: Optional[Dict[str, np.ndarray]] = None,
    llama_cpp_dir: Optional[str | Path] = None,
    ggml_lib_path: Optional[str] = None,
    local_files_only: bool = True,
    verify: bool = True,
    progress: bool = False,
) -> ExportVerifyResult:
    """Stream-quantize directly from HF safetensors to a mixed-precision ``.gguf``.

    Skips writing any intermediate F16 ``.gguf`` file on disk and holds only one
    tensor in RAM at a time while preserving all official ``llama.cpp/conversion``
    metadata, tokenizer vocab, chat template, and architecture transforms.
    """
    import gguf
    import torch

    llama_root = find_llama_cpp_root(llama_cpp_dir)
    if str(llama_root) not in sys.path:
        sys.path.insert(0, str(llama_root))

    from conversion import ModelBase, ModelType, get_model_architecture, get_model_class

    dir_model = resolve_hf_model_dir(str(hf_model_or_dir), local_files_only=local_files_only)
    out_path = Path(output_gguf)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    qtype_map = model_map.to_gguf_qtype_dict(scheme)
    bridge = _get_ggml_bridge(ggml_lib_path or str(llama_root))

    with torch.inference_mode():
        hparams = ModelBase.load_hparams(dir_model, False)
        arch = get_model_architecture(hparams, ModelType.TEXT)
        model_class = get_model_class(arch, mmproj=False)

        model_instance = model_class(
            dir_model,
            gguf.LlamaFileType.MOSTLY_F16,
            out_path,
            is_big_endian=False,
            use_temp_file=False,
            eager=False,
        )

        # Hook gguf_writer.add_tensor so searchable tensors are lazily quantized
        # via libggml-base.so during write_tensors_to_file(), one tensor at a time.
        orig_add_tensor = model_instance.gguf_writer.add_tensor

        def _quantizing_add_tensor(
            name,
            tensor,
            raw_shape=None,
            raw_dtype=None,
            tensor_endianess=None,
        ):
            target_q = qtype_map.get(name)
            if target_q is None:
                return orig_add_tensor(
                    name,
                    tensor,
                    raw_shape=raw_shape,
                    raw_dtype=raw_dtype,
                    tensor_endianess=tensor_endianess,
                )

            spec = get_quant_spec(target_q)
            gguf_qtype = gguf.GGMLQuantizationType(spec.ggml_type_id)
            logical_shape = tuple(raw_shape) if raw_shape is not None else tuple(tensor.shape)
            im_np = imatrix_map.get(name) if imatrix_map is not None else None
            lazy_q = _LazyGGMLQuantTensor(
                tensor,
                logical_shape=logical_shape,
                qtype=spec.name,
                bridge=bridge,
                imatrix_np=im_np,
            )
            return orig_add_tensor(
                name,
                lazy_q,
                raw_shape=lazy_q.shape,
                raw_dtype=gguf_qtype,
                tensor_endianess=tensor_endianess,
            )

        model_instance.gguf_writer.add_tensor = _quantizing_add_tensor
        model_instance.prepare_tensors()
        model_instance.prepare_metadata(vocab_only=False)
        model_instance.gguf_writer.write_header_to_file(path=model_instance.fname_out)
        model_instance.gguf_writer.write_kv_data_to_file()
        model_instance.gguf_writer.write_tensors_to_file(progress=progress)
        model_instance.gguf_writer.close()

    if verify:
        res = verify_gguf_types(out_path, model_map, scheme)
        if not res.exact_type_match:
            raise RuntimeError(
                f"Direct-exported GGUF has {len(res.mismatches)} tensor type mismatches: "
                f"{list(res.mismatches.items())[:5]}"
            )
        return res

    return ExportVerifyResult(
        output_path=str(out_path),
        file_bytes=out_path.stat().st_size,
        estimated_payload_bytes=model_map.estimate_nbytes(scheme),
        n_checked_tensors=0,
        mismatches={},
    )


def convert_hf_to_f16_gguf(
    hf_model_or_dir: str | Path,
    output_f16_gguf: str | Path,
    *,
    llama_cpp_dir: Optional[str | Path] = None,
    local_files_only: bool = True,
    outtype: str = "f16",
    timeout_sec: int = 600,
) -> Path:
    """Run ``convert_hf_to_gguf.py`` to create an F16/BF16 base ``.gguf`` when explicitly needed."""
    llama_root = find_llama_cpp_root(llama_cpp_dir)
    dir_model = resolve_hf_model_dir(str(hf_model_or_dir), local_files_only=local_files_only)
    out_path = Path(output_f16_gguf)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(llama_root / "convert_hf_to_gguf.py"),
        str(dir_model),
        "--outfile",
        str(out_path),
        "--outtype",
        outtype,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"convert_hf_to_gguf.py failed (rc={proc.returncode}):\n"
            f"{proc.stdout[-1000:]}\n{proc.stderr[-1000:]}"
        )
    return out_path


def export_gguf(
    source: str | Path,
    output_gguf: str | Path,
    model_map: GGUFModelMap,
    scheme: Sequence[str],
    *,
    fallback_type: str = "Q4_K_M",
    imatrix_path: Optional[str | Path] = None,
    imatrix_map: Optional[Dict[str, np.ndarray]] = None,
    llama_cpp_dir: Optional[str | Path] = None,
    keep_intermediate_f16: bool = False,
    intermediate_f16_path: Optional[str | Path] = None,
    local_files_only: bool = True,
    verify: bool = True,
    timeout_sec: int = 300,
) -> ExportVerifyResult:
    """Quantize ``source`` (HF model ID/dir or existing F16 ``.gguf``) to ``output_gguf``.

    By default (``keep_intermediate_f16=False`` and no ``imatrix_path`` file), when
    ``source`` is a HuggingFace model ID/directory, tensors are quantized directly
    from safetensors via ``export_gguf_direct_from_hf`` with zero intermediate F16
    ``.gguf`` written to disk.

    Pass ``keep_intermediate_f16=True`` (or an existing ``.gguf`` file as ``source``)
    to run through ``llama-quantize --tensor-type-file`` and optionally preserve the
    intermediate F16 ``.gguf`` on disk.
    """
    src_path = Path(source)
    is_existing_gguf = src_path.is_file() and src_path.suffix.lower() == ".gguf"

    # Fast zero-intermediate-file path for HF sources
    if not is_existing_gguf and not keep_intermediate_f16 and imatrix_path is None:
        return export_gguf_direct_from_hf(
            source,
            output_gguf,
            model_map,
            scheme,
            imatrix_map=imatrix_map,
            llama_cpp_dir=llama_cpp_dir,
            local_files_only=local_files_only,
            verify=verify,
        )

    # Otherwise quantize via llama-quantize --tensor-type-file (creating a transient
    # F16 GGUF if source is HF and cleaning it up unless keep_intermediate_f16=True).
    out_path = Path(output_gguf)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    exe = find_llama_cpp_bin("llama-quantize", llama_cpp_dir)

    def _run_quantize(base_gguf: Path) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
            tt_path = Path(tf.name)
        try:
            write_tensor_type_file(model_map, scheme, tt_path)
            cmd: List[str] = [str(exe), "--tensor-type-file", str(tt_path)]
            if imatrix_path is not None:
                cmd.extend(["--imatrix", str(imatrix_path)])
            cmd.extend([str(base_gguf), str(out_path), fallback_type])

            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"llama-quantize failed (rc={proc.returncode}):\n"
                    f"{proc.stdout}\n{proc.stderr}"
                )
        finally:
            try:
                os.remove(tt_path)
            except OSError:
                pass

    if is_existing_gguf:
        _run_quantize(src_path)
    else:
        f16_target = (
            Path(intermediate_f16_path)
            if intermediate_f16_path is not None
            else out_path.with_suffix(".tmp_f16.gguf")
        )
        with temporary_gguf(f16_target, keep=keep_intermediate_f16) as f16_path:
            if not f16_path.is_file():
                convert_hf_to_f16_gguf(
                    source,
                    f16_path,
                    llama_cpp_dir=llama_cpp_dir,
                    local_files_only=local_files_only,
                )
            _run_quantize(f16_path)

    if verify:
        res = verify_gguf_types(out_path, model_map, scheme)
        if not res.exact_type_match:
            raise RuntimeError(
                f"Exported GGUF has {len(res.mismatches)} tensor type mismatches: "
                f"{list(res.mismatches.items())[:5]}"
            )
        return res

    return ExportVerifyResult(
        output_path=str(out_path),
        file_bytes=out_path.stat().st_size,
        estimated_payload_bytes=model_map.estimate_nbytes(scheme),
        n_checked_tensors=0,
        mismatches={},
    )
