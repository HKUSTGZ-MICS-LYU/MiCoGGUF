"""Runners for llama.cpp ``test-backend-ops`` (op-level) and ``llama-bench`` (model-level)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ..qtypes import get_quant_spec, normalize_qtype
from .gguf_proxy import OpLatencyRecord

# From ggml/include/ggml.h: GGML_OP_MUL_MAT = 28, GGML_TYPE_F32 = 0
_GGML_OP_MUL_MAT = 28
_GGML_TYPE_F32 = 0

_PERF_LINE_RE = re.compile(
    r"MUL_MAT\(name=([^,]+),.*?:\s+\d+\s+runs\s+-\s+([0-9.]+)\s+us/run"
)


def find_llama_cpp_bin(
    binary_name: str,
    llama_cpp_dir: Optional[str | Path] = None,
) -> Path:
    """Locate a compiled llama.cpp executable (preferring ``build-cuda/bin``)."""
    candidates: List[Path] = []
    if llama_cpp_dir is not None:
        base = Path(llama_cpp_dir)
        candidates.extend(
            [
                base / binary_name,
                base / "bin" / binary_name,
                base / "build-cuda" / "bin" / binary_name,
                base / "build" / "bin" / binary_name,
            ]
        )

    env_dir = os.environ.get("LLAMA_CPP_DIR")
    if env_dir:
        base = Path(env_dir)
        candidates.extend(
            [
                base / "build-cuda" / "bin" / binary_name,
                base / "build" / "bin" / binary_name,
                base / "bin" / binary_name,
            ]
        )

    home_llama = Path.home() / "private" / "llama.cpp"
    candidates.extend(
        [
            home_llama / "build-cuda" / "bin" / binary_name,
            home_llama / "build" / "bin" / binary_name,
        ]
    )

    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c

    raise FileNotFoundError(
        f"Could not find executable {binary_name!r}. "
        f"Set LLAMA_CPP_DIR or pass llama_cpp_dir."
    )


def format_mul_mat_test_line(
    n_out: int,
    n_in: int,
    batch_tokens: int,
    qtype: str,
    op_name: str,
) -> str:
    """Format one ``MUL_MAT`` entry for ``test-backend-ops --test-file``."""
    spec = get_quant_spec(qtype)
    if not spec.supports_shape((n_out, n_in)):
        raise ValueError(
            f"Shape ({n_out}, {n_in}) is not aligned for {spec.name} (block={spec.block_size})"
        )
    # src0 = weight A: ggml ne = [n_in, n_out, 1, 1]
    a_nb0 = spec.type_size_bytes
    a_nb1 = (n_in // spec.block_size) * spec.type_size_bytes
    a_nb2 = a_nb1 * n_out
    a_nb3 = a_nb2

    # src1 = activation B (F32): ggml ne = [n_in, batch_tokens, 1, 1]
    b_nb0 = 4
    b_nb1 = 4 * n_in
    b_nb2 = b_nb1 * batch_tokens
    b_nb3 = b_nb2

    # dst = C (F32): ggml ne = [n_out, batch_tokens, 1, 1]
    fields = [
        _GGML_OP_MUL_MAT,
        _GGML_TYPE_F32,
        n_out,
        batch_tokens,
        1,
        1,
        0,  # n_op_params
        2,  # num_src
        spec.ggml_type_id,
        n_in,
        n_out,
        1,
        1,
        a_nb0,
        a_nb1,
        a_nb2,
        a_nb3,
        _GGML_TYPE_F32,
        n_in,
        batch_tokens,
        1,
        1,
        b_nb0,
        b_nb1,
        b_nb2,
        b_nb3,
        op_name,
    ]
    return " ".join(str(x) for x in fields)


def profile_mul_mat_ops(
    shapes: Sequence[Tuple[int, int]],
    qtypes: Iterable[str],
    batch_sizes: Sequence[int] = (1, 512),
    *,
    backend: str = "CUDA0",
    llama_cpp_dir: Optional[str | Path] = None,
    timeout_sec: int = 600,
) -> List[OpLatencyRecord]:
    """Profile exact ``MUL_MAT`` latencies via ``test-backend-ops perf --test-file``."""
    exe = find_llama_cpp_bin("test-backend-ops", llama_cpp_dir)
    norm_qtypes = [normalize_qtype(q) for q in qtypes]

    lines: List[str] = []
    meta_by_name: Dict[str, Tuple[int, int, int, str]] = {}
    idx = 0
    for n_out, n_in in shapes:
        for b in batch_sizes:
            for q in norm_qtypes:
                spec = get_quant_spec(q)
                if not spec.supports_shape((n_out, n_in)):
                    continue
                op_name = f"op{idx}_{q}_{n_out}x{n_in}_b{b}"
                idx += 1
                lines.append(format_mul_mat_test_line(n_out, n_in, b, q, op_name))
                meta_by_name[op_name] = (int(n_out), int(n_in), int(b), q)

    if not lines:
        return []

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
        tf.write("\n".join(lines) + "\n")
        test_file = tf.name

    try:
        proc = subprocess.run(
            [str(exe), "perf", "-b", backend, "--test-file", test_file],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    finally:
        try:
            os.remove(test_file)
        except OSError:
            pass

    combined = proc.stdout + "\n" + proc.stderr
    records: List[OpLatencyRecord] = []
    for line in combined.splitlines():
        m = _PERF_LINE_RE.search(line)
        if not m:
            continue
        op_name = m.group(1)
        us_per_run = float(m.group(2))
        if op_name in meta_by_name:
            n_out, n_in, b, q = meta_by_name[op_name]
            records.append(
                OpLatencyRecord(
                    backend=backend,
                    qtype=q,
                    n_out=n_out,
                    n_in=n_in,
                    batch_tokens=b,
                    latency_us=us_per_run,
                )
            )

    if not records:
        raise RuntimeError(
            f"test-backend-ops produced no MUL_MAT timings (rc={proc.returncode}).\n"
            f"Output tail:\n{combined[-1500:]}"
        )
    return records


@dataclass(frozen=True)
class ModelBenchResult:
    """Whole-model ``llama-bench`` measurement for prefill (pp) and decode (tg)."""

    model_path: str
    backend: str
    n_gpu_layers: int
    file_bytes: int
    pp_tokens: int
    tg_tokens: int
    pp_tok_per_sec: float
    tg_tok_per_sec: float
    pp_total_ms: float
    tg_ms_per_tok: float


def run_llama_bench(
    gguf_path: str | Path,
    *,
    pp_tokens: int = 512,
    tg_tokens: int = 128,
    n_gpu_layers: int = 99,
    repetitions: int = 3,
    threads: Optional[int] = None,
    llama_cpp_dir: Optional[str | Path] = None,
    timeout_sec: int = 300,
) -> ModelBenchResult:
    """Benchmark a ``.gguf`` model with ``llama-bench -o json``."""
    exe = find_llama_cpp_bin("llama-bench", llama_cpp_dir)
    path = Path(gguf_path)
    cmd = [
        str(exe),
        "-m",
        str(path),
        "-p",
        str(pp_tokens),
        "-n",
        str(tg_tokens),
        "-ngl",
        str(n_gpu_layers),
        "-r",
        str(repetitions),
        "-o",
        "json",
    ]
    if threads is not None:
        cmd.extend(["-t", str(threads)])

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=True,
    )
    entries = json.loads(proc.stdout)
    pp_ts = None
    tg_ts = None
    for row in entries:
        if int(row.get("n_prompt", 0)) == pp_tokens and int(row.get("n_gen", 0)) == 0:
            pp_ts = float(row["avg_ts"])
        elif int(row.get("n_gen", 0)) == tg_tokens and int(row.get("n_prompt", 0)) == 0:
            tg_ts = float(row["avg_ts"])

    if pp_ts is None or tg_ts is None:
        raise RuntimeError(f"Unexpected llama-bench JSON output: {entries}")

    backend = "CUDA0" if n_gpu_layers > 0 else "CPU"
    return ModelBenchResult(
        model_path=str(path),
        backend=backend,
        n_gpu_layers=n_gpu_layers,
        file_bytes=path.stat().st_size,
        pp_tokens=pp_tokens,
        tg_tokens=tg_tokens,
        pp_tok_per_sec=pp_ts,
        tg_tok_per_sec=tg_ts,
        pp_total_ms=(pp_tokens / pp_ts) * 1000.0,
        tg_ms_per_tok=1000.0 / tg_ts,
    )
