"""Export mixed-precision GGUF recipes via ``llama-quantize --tensor-type-file`` and verify."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .profiler.bench_runner import find_llama_cpp_bin
from .qtypes import get_quant_spec, normalize_qtype
from .tensor_map import GGUFModelMap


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
        # Anchor exact tensor name regex so llama-quantize matches uniquely.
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


def export_gguf(
    base_f16_gguf: str | Path,
    output_gguf: str | Path,
    model_map: GGUFModelMap,
    scheme: Sequence[str],
    *,
    fallback_type: str = "Q4_K_M",
    imatrix_path: Optional[str | Path] = None,
    llama_cpp_dir: Optional[str | Path] = None,
    verify: bool = True,
    timeout_sec: int = 300,
) -> ExportVerifyResult:
    """Quantize ``base_f16_gguf`` to ``output_gguf`` using an exact per-tensor ``scheme``."""
    exe = find_llama_cpp_bin("llama-quantize", llama_cpp_dir)
    out_path = Path(output_gguf)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
        tt_path = Path(tf.name)

    try:
        write_tensor_type_file(model_map, scheme, tt_path)
        cmd: List[str] = [str(exe), "--tensor-type-file", str(tt_path)]
        if imatrix_path is not None:
            cmd.extend(["--imatrix", str(imatrix_path)])
        cmd.extend([str(base_f16_gguf), str(out_path), fallback_type])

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
