#!/usr/bin/env python3
"""Profile Qwen3-0.6B operators and validate GGUFLatencyProxy on CUDA0 and x86 CPU.

Storage-efficient by default:
  - Streams quantized validation GGUFs directly from HF safetensors (no persistent
    F16 intermediate GGUF file on disk).
  - Benchmarks each candidate GGUF one at a time and deletes it immediately after
    measurement (peak disk = 1 quantized GGUF).
  - Pass ``--keep-temp-ggufs`` or ``--keep-intermediate-f16`` to retain files.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

_EXT_DIR = Path(__file__).resolve().parents[2]
_REPO_ROOT = _EXT_DIR.parent if _EXT_DIR.name == "ext" else _EXT_DIR
for _p in (str(_REPO_ROOT), str(_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from MiCoGGUF.exporter import export_gguf, temporary_gguf
from MiCoGGUF.profiler.bench_runner import profile_mul_mat_ops, run_llama_bench
from MiCoGGUF.profiler.gguf_proxy import GGUFLatencyProxy
from MiCoGGUF.qtypes import TIER1_QTYPES
from MiCoGGUF.tensor_map import build_model_map_from_gguf, build_model_map_from_hf_dir


PROFILE_QTYPES = list(TIER1_QTYPES) + ["IQ4_NL", "IQ4_XS"]
BENCH_HOMO_QTYPES = ["Q2_K", "Q3_K", "Q4_0", "Q4_K", "Q5_0", "Q5_K", "Q6_K", "Q8_0"]


def build_mixed_schemes(model_map, seed: int = 42, n_mixed: int = 4) -> Dict[str, List[str]]:
    rng = random.Random(seed)
    schemes: Dict[str, List[str]] = {}
    pool = ["Q2_K", "Q3_K", "Q4_0", "Q4_K", "Q5_K", "Q6_K", "Q8_0"]
    for i in range(n_mixed):
        scheme = []
        for t in model_map.searchable:
            if t.role in ("token_embd", "output"):
                scheme.append(rng.choice(["Q4_K", "Q6_K", "Q8_0"]))
            else:
                scheme.append(rng.choice(pool))
        schemes[f"mixed_{i}"] = scheme
    return schemes


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile Qwen3-0.6B on CUDA0 and CPU")
    parser.add_argument("--hf-model", default="Qwen/Qwen3-0.6B")
    parser.add_argument(
        "--base-gguf",
        type=Path,
        default=None,
        help="Optional existing F16 GGUF (omitted = direct HF-to-GGUF streaming without F16 intermediate)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("ext/MiCoGGUF/output/m2_bench"),
    )
    parser.add_argument(
        "--profiles-dir",
        type=Path,
        default=Path("ext/MiCoGGUF/profiles"),
    )
    parser.add_argument("--backends", type=str, default="CUDA0,CPU")
    parser.add_argument("--pp", type=int, default=512)
    parser.add_argument("--tg", type=int, default=128)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--skip-ops", action="store_true")
    parser.add_argument("--keep-temp-ggufs", action="store_true", help="Retain temporary benchmark GGUFs on disk")
    parser.add_argument("--keep-intermediate-f16", action="store_true", help="Write & retain intermediate F16 GGUF")
    args = parser.parse_args()

    use_existing_base = args.base_gguf is not None and args.base_gguf.is_file()
    if use_existing_base:
        model_map = build_model_map_from_gguf(
            str(args.base_gguf),
            linear_qtypes=PROFILE_QTYPES,
            embed_qtypes=PROFILE_QTYPES,
        )
        export_source = args.base_gguf
    else:
        model_map = build_model_map_from_hf_dir(
            args.hf_model,
            linear_qtypes=PROFILE_QTYPES,
            embed_qtypes=PROFILE_QTYPES,
            local_files_only=True,
        )
        export_source = args.hf_model

    shapes = model_map.unique_linear_shapes()
    print(
        f"Loaded model map: arch={model_map.model_type}, layers={model_map.num_layers}, "
        f"searchable={model_map.n_searchable}, unique_linear_shapes={shapes}"
    )

    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    proxies: Dict[str, GGUFLatencyProxy] = {}

    for backend in backends:
        csv_name = (
            "rtx3080_cuda0_qwen3_0p6b.csv"
            if backend.startswith("CUDA")
            else "x86_cpu_qwen3_0p6b.csv"
        )
        csv_path = args.profiles_dir / csv_name
        if args.skip_ops and csv_path.is_file():
            proxy = GGUFLatencyProxy.from_csv(csv_path, backend=backend)
            print(f"[{backend}] Loaded {len(proxy.lut)} LUT entries from {csv_path}")
        else:
            block_shapes = [s for s in shapes if s[0] < 65536]
            head_shapes = [s for s in shapes if s[0] >= 65536]
            print(
                f"[{backend}] Profiling {len(block_shapes)} block shapes x batches=(1, {args.pp}) "
                f"+ {len(head_shapes)} head shapes x batch=(1) across {len(PROFILE_QTYPES)} qtypes..."
            )
            records = profile_mul_mat_ops(
                block_shapes,
                PROFILE_QTYPES,
                batch_sizes=(1, args.pp),
                backend=backend,
            )
            if head_shapes:
                records.extend(
                    profile_mul_mat_ops(
                        head_shapes,
                        PROFILE_QTYPES,
                        batch_sizes=(1,),
                        backend=backend,
                    )
                )
            proxy = GGUFLatencyProxy(backend=backend, records=records)
            proxy.save_csv(csv_path)
            print(f"[{backend}] Saved {len(records)} op timings to {csv_path}")
        proxies[backend] = proxy

    # Build homogeneous + mixed-precision validation set
    schemes: Dict[str, List[str]] = {}
    schemes["F16"] = ["F16"] * model_map.n_searchable
    for q in BENCH_HOMO_QTYPES:
        schemes[q] = [q] * model_map.n_searchable
    schemes.update(build_mixed_schemes(model_map, seed=42, n_mixed=4))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: Dict[str, dict] = {"source": str(export_source), "backends": {}}

    # Stream one GGUF at a time: export -> bench on all requested backends -> delete immediately
    measured_by_backend: Dict[str, Dict[str, object]] = {b: {} for b in backends}

    for name, scheme in schemes.items():
        if name == "F16" and use_existing_base:
            for backend in backends:
                ngl = 99 if backend.startswith("CUDA") else 0
                b = run_llama_bench(
                    args.base_gguf,
                    pp_tokens=args.pp,
                    tg_tokens=args.tg,
                    n_gpu_layers=ngl,
                    repetitions=args.reps,
                )
                measured_by_backend[backend][name] = b
            continue

        out_gguf = args.out_dir / f"qwen3-0.6b-{name.lower()}.gguf"
        keep_this = args.keep_temp_ggufs or (name == "F16" and args.keep_intermediate_f16)
        with temporary_gguf(out_gguf, keep=keep_this) as gguf_path:
            if not gguf_path.is_file():
                res = export_gguf(
                    export_source,
                    gguf_path,
                    model_map,
                    scheme,
                    keep_intermediate_f16=args.keep_intermediate_f16,
                    verify=True,
                )
                print(
                    f"[export] {name:8s}: {res.file_bytes / 1e6:6.1f} MB "
                    f"(est payload {res.estimated_payload_bytes / 1e6:6.1f} MB, "
                    f"verified {res.n_checked_tensors} tensors)"
                )
            for backend in backends:
                ngl = 99 if backend.startswith("CUDA") else 0
                b = run_llama_bench(
                    gguf_path,
                    pp_tokens=args.pp,
                    tg_tokens=args.tg,
                    n_gpu_layers=ngl,
                    repetitions=args.reps,
                )
                measured_by_backend[backend][name] = b
                bpw = model_map.estimate_bpw(scheme)
                print(
                    f"  [{backend}] {name:8s} | bpw={bpw:5.2f} | size={b.file_bytes/1e6:6.1f} MB | "
                    f"pp{args.pp}={b.pp_tok_per_sec:8.1f} t/s ({b.pp_total_ms:6.2f} ms) | "
                    f"tg{args.tg}={b.tg_tok_per_sec:6.1f} t/s ({b.tg_ms_per_tok:5.2f} ms/tok)"
                )

    for backend in backends:
        proxy = proxies[backend]
        measured = measured_by_backend[backend]
        anchor = "Q8_0"
        tg_ov = proxy.calibrate_overhead(
            model_map, schemes[anchor], measured[anchor].tg_ms_per_tok * 1000.0, batch_tokens=1
        )
        pp_ov = proxy.calibrate_overhead(
            model_map, schemes[anchor], measured[anchor].pp_total_ms * 1000.0, batch_tokens=args.pp
        )
        print(
            f"[{backend}] Calibrated fixed overhead on {anchor}: "
            f"tg_overhead={tg_ov/1000.0:.3f} ms/tok, pp{args.pp}_overhead={pp_ov/1000.0:.3f} ms"
        )

        tg_errs, pp_errs = [], []
        rows = []
        for name, scheme in schemes.items():
            pred_tg = proxy.predict_model_ms(model_map, scheme, batch_tokens=1)
            pred_pp = proxy.predict_model_ms(model_map, scheme, batch_tokens=args.pp)
            act_tg = measured[name].tg_ms_per_tok
            act_pp = measured[name].pp_total_ms
            tg_ape = abs(pred_tg - act_tg) / act_tg * 100.0
            pp_ape = abs(pred_pp - act_pp) / act_pp * 100.0
            if name != anchor:
                tg_errs.append(tg_ape)
                pp_errs.append(pp_ape)
            rows.append(
                {
                    "name": name,
                    "bpw": round(model_map.estimate_bpw(scheme), 4),
                    "file_bytes": measured[name].file_bytes,
                    "est_payload_bytes": model_map.estimate_nbytes(scheme),
                    "act_tg_ms": round(act_tg, 4),
                    "pred_tg_ms": round(pred_tg, 4),
                    "tg_ape_pct": round(tg_ape, 2),
                    "act_pp_ms": round(act_pp, 4),
                    "pred_pp_ms": round(pred_pp, 4),
                    "pp_ape_pct": round(pp_ape, 2),
                    "act_tg_ts": round(measured[name].tg_tok_per_sec, 2),
                    "act_pp_ts": round(measured[name].pp_tok_per_sec, 2),
                }
            )
            print(
                f"  [eval] {name:8s} | tg: pred={pred_tg:5.2f}ms act={act_tg:5.2f}ms (err={tg_ape:4.1f}%) | "
                f"pp: pred={pred_pp:6.2f}ms act={act_pp:6.2f}ms (err={pp_ape:4.1f}%)"
            )

        tg_mape = float(np.mean(tg_errs))
        pp_mape = float(np.mean(pp_errs))
        print(
            f"[{backend}] Summary MAPE (excluding anchor {anchor}): "
            f"tg_MAPE={tg_mape:.2f}%, pp_MAPE={pp_mape:.2f}%"
        )
        report["backends"][backend] = {
            "anchor": anchor,
            "tg_overhead_us": tg_ov,
            "pp_overhead_us": pp_ov,
            "tg_mape_pct": round(tg_mape, 3),
            "pp_mape_pct": round(pp_mape, 3),
            "rows": rows,
        }

    report_path = args.profiles_dir / "qwen3_0p6b_proxy_validation.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved validation report to {report_path}")


if __name__ == "__main__":
    main()
