#!/usr/bin/env python3
"""End-to-end MiCoGGUF search, export, and benchmark comparison on Qwen3-0.6B (CUDA0).

Storage-efficient by default:
  - Skips writing a persistent F16 intermediate GGUF: searches and exports ``MiCoGGUF``
    directly from HF safetensors.
  - Evaluates each baseline GGUF one at a time and deletes it immediately after
    collecting ``llama-bench`` + ``llama-perplexity`` metrics.
  - Pass ``--keep-temp-ggufs`` and/or ``--keep-intermediate-f16`` to retain files.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

_EXT_DIR = Path(__file__).resolve().parents[2]
_REPO_ROOT = _EXT_DIR.parent if _EXT_DIR.name == "ext" else _EXT_DIR
for _p in (str(_REPO_ROOT), str(_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from MiCoGGUF.cli import _load_wikitext2_calib
from MiCoGGUF.dim_transform import BlockCoarseTransform, RoleInBlockGroupTransform
from MiCoGGUF.evaluator import GGUFEval
from MiCoGGUF.exporter import convert_hf_to_f16_gguf, export_gguf, temporary_gguf
from MiCoGGUF.profiler.bench_runner import find_llama_cpp_bin, run_llama_bench
from MiCoGGUF.profiler.gguf_proxy import GGUFLatencyProxy
from MiCoGGUF.searcher import GGUFSearcher, greedy_sensitivity_search
from MiCoGGUF.tensor_map import build_model_map_from_gguf, build_model_map_from_hf_dir

_PPL_RE = re.compile(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)")


def ensure_wikitext2_test_file(out_path: Path, max_chars: int = 120000) -> Path:
    if out_path.is_file() and out_path.stat().st_size > 1000:
        return out_path
    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(x["text"] for x in ds if x["text"].strip())
    if max_chars > 0:
        text = text[:max_chars]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    return out_path


def run_llama_perplexity(
    gguf_path: Path,
    text_file: Path,
    *,
    n_gpu_layers: int = 99,
    ctx_size: int = 512,
    chunks: int = 32,
) -> float:
    exe = find_llama_cpp_bin("llama-perplexity")
    cmd = [
        str(exe),
        "-m",
        str(gguf_path),
        "-f",
        str(text_file),
        "-c",
        str(ctx_size),
        "--chunks",
        str(chunks),
        "-ngl",
        str(n_gpu_layers),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
    combined = proc.stdout + "\n" + proc.stderr
    m = _PPL_RE.search(combined)
    if not m:
        raise RuntimeError(
            f"Could not parse PPL from llama-perplexity (rc={proc.returncode}):\n"
            f"{combined[-1200:]}"
        )
    return float(m.group(1))


def export_official_preset(base_gguf: Path, out_gguf: Path, preset: str) -> Path:
    if out_gguf.is_file():
        return out_gguf
    exe = find_llama_cpp_bin("llama-quantize")
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(exe), str(base_gguf), str(out_gguf), preset],
        capture_output=True,
        text=True,
        check=True,
    )
    return out_gguf


def _bench_and_ppl_row(
    label: str,
    gguf_path: Path,
    wt2_test: Path,
    *,
    ngl: int,
    ppl_chunks: int,
) -> Dict[str, object]:
    bench = run_llama_bench(gguf_path, pp_tokens=512, tg_tokens=128, n_gpu_layers=ngl, repetitions=3)
    ppl = run_llama_perplexity(gguf_path, wt2_test, n_gpu_layers=ngl, ctx_size=512, chunks=ppl_chunks)
    row = {
        "label": label,
        "size_mb": round(bench.file_bytes / 1e6, 2),
        "pp512_ts": round(bench.pp_tok_per_sec, 1),
        "tg128_ts": round(bench.tg_tok_per_sec, 1),
        "tg_ms": round(bench.tg_ms_per_tok, 3),
        "wt2_test_ppl": round(ppl, 4),
    }
    print(
        f"  {label:16s} | size={row['size_mb']:6.1f} MB | "
        f"pp512={row['pp512_ts']:7.1f} t/s | tg128={row['tg128_ts']:6.1f} t/s "
        f"({row['tg_ms']:.3f} ms) | WT2-PPL={row['wt2_test_ppl']:.4f}"
    )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="MiCoGGUF vs official GGUF on Qwen3-0.6B")
    parser.add_argument("--hf-model", default="Qwen/Qwen3-0.6B")
    parser.add_argument(
        "--base-gguf",
        type=Path,
        default=None,
        help="Optional existing F16 GGUF (omitted = skip persistent F16 intermediate file)",
    )
    parser.add_argument("--profile-csv", type=Path, default=Path("ext/MiCoGGUF/profiles/rtx3080_cuda0_qwen3_0p6b.csv"))
    parser.add_argument("--validation-json", type=Path, default=Path("ext/MiCoGGUF/profiles/qwen3_0p6b_proxy_validation.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("ext/MiCoGGUF/output/qwen3_0p6b_exp"))
    parser.add_argument("--backend", default="CUDA0")
    parser.add_argument("--constr", default="latency_tg", choices=("latency_tg", "latency_pp", "bpw"))
    parser.add_argument("--target-preset", default="Q4_K_M", help="Official preset whose realized cost sets the budget")
    parser.add_argument("--budget", type=float, default=None, help="Explicit constraint budget (overrides --target-preset)")
    parser.add_argument("--granularity", default="role", choices=("role", "block"))
    parser.add_argument("--n-groups", type=int, default=4)
    parser.add_argument("--n-inits", type=int, default=18)
    parser.add_argument("--n-iter", type=int, default=36)
    parser.add_argument("--calib-samples", type=int, default=24)
    parser.add_argument("--calib-seq-len", type=int, default=256)
    parser.add_argument("--fq-backend", default="torch", choices=("torch", "ggml", "auto"))
    parser.add_argument("--ppl-chunks", type=int, default=24)
    parser.add_argument("--warm-start", action="store_true", help="Warm-start MiCoGGUF with greedy_sens solution")
    parser.add_argument("--skip-official-baselines", action="store_true", help="Skip official llama-quantize preset comparisons (zero F16 conversion)")
    parser.add_argument("--keep-temp-ggufs", action="store_true", help="Keep temporary baseline & greedy GGUF files on disk")
    parser.add_argument("--keep-intermediate-f16", action="store_true", help="Keep intermediate F16 GGUF if generated for official presets")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    linear_qtypes = ["Q2_K", "Q3_K", "Q4_0", "Q4_K", "Q5_0", "Q5_K", "Q6_K", "Q8_0"]
    embed_qtypes = ["Q4_0", "Q4_K", "Q5_K", "Q6_K", "Q8_0"]
    use_existing_base = args.base_gguf is not None and args.base_gguf.is_file()
    if use_existing_base:
        mmap = build_model_map_from_gguf(
            str(args.base_gguf), linear_qtypes=linear_qtypes, embed_qtypes=embed_qtypes
        )
    else:
        mmap = build_model_map_from_hf_dir(
            args.hf_model,
            linear_qtypes=linear_qtypes,
            embed_qtypes=embed_qtypes,
            local_files_only=True,
        )

    proxy = GGUFLatencyProxy.from_csv(args.profile_csv, backend=args.backend)
    if args.validation_json.is_file():
        vdata = json.loads(args.validation_json.read_text(encoding="utf-8"))
        binfo = vdata.get("backends", {}).get(args.backend, {})
        if "tg_overhead_us" in binfo:
            proxy.overhead_us_by_batch[1] = float(binfo["tg_overhead_us"])
        if "pp_overhead_us" in binfo:
            proxy.overhead_us_by_batch[512] = float(binfo["pp_overhead_us"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    wt2_test = ensure_wikitext2_test_file(args.out_dir / "wikitext2_test.txt")

    ngl = 99 if args.backend.startswith("CUDA") else 0
    presets = ["Q3_K_M", "Q4_0", "Q4_K_M", "Q5_K_M", "Q6_K"]
    summary_rows: List[Dict[str, object]] = []
    budget = args.budget

    # Stream official preset baselines one at a time (and delete immediately unless --keep-temp-ggufs)
    if not args.skip_official_baselines or budget is None:
        import gguf

        f16_path_target = (
            args.base_gguf
            if args.base_gguf is not None
            else args.out_dir / "qwen3-0.6b-tmp-f16.gguf"
        )
        keep_f16 = use_existing_base or args.keep_intermediate_f16
        with temporary_gguf(f16_path_target, keep=keep_f16) as f16_path:
            if not f16_path.is_file():
                print(f"Creating transient F16 GGUF for official presets ({f16_path}, keep={keep_f16})...")
                convert_hf_to_f16_gguf(args.hf_model, f16_path, local_files_only=True)

            presets_to_run = presets if not args.skip_official_baselines else [args.target_preset]
            print("\n=== Evaluating official baselines (use-and-delete unless --keep-temp-ggufs) ===")
            for p in presets_to_run:
                preset_gguf = args.out_dir / f"qwen3-0.6b-official-{p.lower()}.gguf"
                with temporary_gguf(preset_gguf, keep=args.keep_temp_ggufs) as p_path:
                    export_official_preset(f16_path, p_path, p)
                    if budget is None and p == args.target_preset:
                        reader = gguf.GGUFReader(str(p_path))
                        actual_types = {t.name: t.tensor_type.name for t in reader.tensors}
                        ref_scheme = [actual_types[t.gguf_name] for t in mmap.searchable]
                        if args.constr == "bpw":
                            budget = mmap.estimate_bpw(ref_scheme)
                        elif args.constr == "latency_tg":
                            budget = proxy.predict_model_ms(mmap, ref_scheme, batch_tokens=1)
                        elif args.constr == "latency_pp":
                            budget = proxy.predict_model_ms(mmap, ref_scheme, batch_tokens=512)
                        print(f"Derived {args.constr} budget from official {args.target_preset}: {budget:.4f}")
                    if not args.skip_official_baselines:
                        summary_rows.append(
                            _bench_and_ppl_row(f"official_{p}", p_path, wt2_test, ngl=ngl, ppl_chunks=args.ppl_chunks)
                        )

    assert budget is not None, "Could not determine search budget"

    # Load HF model & WikiText-2 train calibration batches
    tokenizer = AutoTokenizer.from_pretrained(args.hf_model, local_files_only=True)
    calib = _load_wikitext2_calib(
        tokenizer,
        split="train",
        n_samples=args.calib_samples,
        seq_len=args.calib_seq_len,
        batch_size=4,
    )
    hf_model = AutoModelForCausalLM.from_pretrained(
        args.hf_model,
        dtype=torch.float16,
        local_files_only=True,
    )
    evaluator = GGUFEval(
        hf_model,
        mmap,
        calib,
        latency_proxy=proxy,
        pp_tokens=512,
        fake_quant_backend=args.fq_backend,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    print(f"FP16 teacher calibration PPL: {evaluator.fp_ppl:.3f}")

    dim_trans = (
        RoleInBlockGroupTransform(mmap, n_groups=args.n_groups)
        if args.granularity == "role"
        else BlockCoarseTransform(mmap)
    )
    print(f"Using transform: {dim_trans.summary()}")

    greedy_scheme, greedy_score, _ = greedy_sensitivity_search(
        evaluator,
        dim_trans,
        constr=args.constr,
        constr_value=budget,
        target="neg_kl",
        verbose=False,
    )
    print(f"Greedy sensitivity baseline finished (neg_kl={greedy_score:+.5f})")

    greedy_coarse = [None] * dim_trans.in_dim
    for t_idx, c_idx in enumerate(dim_trans.tensor_to_coarse):
        greedy_coarse[c_idx] = greedy_scheme[t_idx]

    t0 = time.time()
    searcher = GGUFSearcher(
        evaluator,
        dim_trans=dim_trans,
        n_inits=args.n_inits,
        initial_method="orth",
        regressor="rf",
        ucb=True,
        ucb_beta=0.5,
        decay_ucb=True,
        num_samples=1000,
        seed=args.seed,
    )
    mico_scheme, mico_score = searcher.search(
        n_iter=args.n_iter,
        target="neg_kl",
        constr=args.constr,
        constr_value=budget,
        seed_schemes=[greedy_coarse] if args.warm_start else None,
        verbose=True,
    )
    mico_sec = time.time() - t0
    mode_tag = "warm-start" if args.warm_start else "cold-start orth"
    print(f"MiCoGGUF ({mode_tag}) search finished in {mico_sec:.1f}s (best neg_kl={mico_score:+.5f})")

    # Free GPU memory before running llama-perplexity / llama-bench
    del evaluator, hf_model
    torch.cuda.empty_cache()

    # Export directly from HF safetensors (zero intermediate F16 GGUF!)
    export_source = args.base_gguf if (use_existing_base and args.keep_intermediate_f16) else args.hf_model

    print("\n=== Evaluating Greedy & MiCoGGUF (direct HF-to-GGUF export) ===")
    greedy_gguf = args.out_dir / f"qwen3-0.6b-greedy-{args.constr}.gguf"
    with temporary_gguf(greedy_gguf, keep=args.keep_temp_ggufs) as g_path:
        export_gguf(
            export_source,
            g_path,
            mmap,
            greedy_scheme,
            keep_intermediate_f16=args.keep_intermediate_f16,
            verify=True,
        )
        summary_rows.append(
            _bench_and_ppl_row("greedy_sens", g_path, wt2_test, ngl=ngl, ppl_chunks=args.ppl_chunks)
        )

    # Always keep the winning MiCoGGUF output artifact
    mico_gguf = args.out_dir / f"qwen3-0.6b-micogguf-{args.constr}.gguf"
    export_gguf(
        export_source,
        mico_gguf,
        mmap,
        mico_scheme,
        keep_intermediate_f16=args.keep_intermediate_f16,
        verify=True,
    )
    summary_rows.append(
        _bench_and_ppl_row("MiCoGGUF", mico_gguf, wt2_test, ngl=ngl, ppl_chunks=args.ppl_chunks)
    )

    (args.out_dir / "micogguf_recipe.json").write_text(
        json.dumps(
            {
                "hf_model": args.hf_model,
                "constr": args.constr,
                "budget": budget,
                "score": mico_score,
                "bpw": mmap.estimate_bpw(mico_scheme),
                "tensor_types": mmap.to_gguf_qtype_dict(mico_scheme),
                "scheme": mico_scheme,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    out_summary = args.out_dir / "comparison_summary.json"
    out_summary.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    print(f"\nSaved comparison summary to {out_summary}")


if __name__ == "__main__":
    main()
