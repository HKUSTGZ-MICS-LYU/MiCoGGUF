#!/usr/bin/env python3
"""Unified CLI for MiCoGGUF: profile, search, export, and verify.

Defaults to zero-intermediate-F16 direct streaming export from HuggingFace
safetensors; pass ``--base-gguf`` or ``--keep-intermediate-f16`` to retain/reuse
an intermediate F16 ``.gguf``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

_EXT_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _EXT_DIR.parent if _EXT_DIR.name == "ext" else _EXT_DIR
for _p in (str(_REPO_ROOT), str(_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from MiCoGGUF.dim_transform import (
    BlockCoarseTransform,
    IdentityPerTensorTransform,
    RoleInBlockGroupTransform,
)
from MiCoGGUF.evaluator import GGUFEval
from MiCoGGUF.exporter import export_gguf, verify_gguf_types
from MiCoGGUF.profiler.bench_runner import profile_mul_mat_ops, run_llama_bench
from MiCoGGUF.profiler.gguf_proxy import GGUFLatencyProxy
from MiCoGGUF.qtypes import DEFAULT_EMBED_QTYPES, DEFAULT_LINEAR_QTYPES, TIER1_QTYPES
from MiCoGGUF.searcher import GGUFSearcher, greedy_sensitivity_search
from MiCoGGUF.tensor_map import build_model_map_from_gguf, build_model_map_from_hf_dir


def _parse_qtypes(raw: Optional[str], default: tuple) -> List[str]:
    if not raw:
        return list(default)
    return [x.strip() for x in raw.split(",") if x.strip()]


def _load_model_map(
    *,
    hf_model: Optional[str],
    base_gguf: Optional[str],
    linear_qtypes,
    embed_qtypes,
    local_only: bool = True,
):
    if base_gguf and Path(base_gguf).is_file():
        return build_model_map_from_gguf(
            base_gguf, linear_qtypes=linear_qtypes, embed_qtypes=embed_qtypes
        )
    if hf_model:
        return build_model_map_from_hf_dir(
            hf_model,
            linear_qtypes=linear_qtypes,
            embed_qtypes=embed_qtypes,
            local_files_only=local_only,
        )
    raise ValueError("Must specify either --hf-model or an existing --base-gguf")


def _load_wikitext2_calib(
    tokenizer,
    *,
    split: str = "train",
    n_samples: int = 32,
    seq_len: int = 256,
    batch_size: int = 4,
):
    import torch
    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(x["text"] for x in ds if x["text"].strip())
    token_ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    needed = n_samples * seq_len
    if token_ids.numel() < needed:
        raise ValueError(f"Not enough tokens ({token_ids.numel()}) for {n_samples}x{seq_len}")
    chunks = token_ids[:needed].view(n_samples, seq_len)
    return [chunks[i : i + batch_size] for i in range(0, n_samples, batch_size)]


def cmd_profile(args: argparse.Namespace) -> None:
    qtypes = _parse_qtypes(args.qtypes, TIER1_QTYPES)
    mmap = _load_model_map(
        hf_model=args.hf_model,
        base_gguf=args.base_gguf,
        linear_qtypes=qtypes,
        embed_qtypes=qtypes,
        local_only=args.local_only,
    )
    shapes = mmap.unique_linear_shapes()
    block_shapes = [s for s in shapes if s[0] < 65536]
    head_shapes = [s for s in shapes if s[0] >= 65536]

    records = profile_mul_mat_ops(
        block_shapes, qtypes, batch_sizes=(1, args.pp), backend=args.backend
    )
    if head_shapes:
        records.extend(
            profile_mul_mat_ops(head_shapes, qtypes, batch_sizes=(1,), backend=args.backend)
        )
    proxy = GGUFLatencyProxy(backend=args.backend, records=records)
    proxy.save_csv(args.out_csv)
    print(f"Saved {len(records)} {args.backend} operator timings to {args.out_csv}")


def cmd_search(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    linear_qtypes = _parse_qtypes(args.linear_qtypes, DEFAULT_LINEAR_QTYPES)
    embed_qtypes = _parse_qtypes(args.embed_qtypes, DEFAULT_EMBED_QTYPES)
    mmap = _load_model_map(
        hf_model=args.hf_model,
        base_gguf=args.base_gguf,
        linear_qtypes=linear_qtypes,
        embed_qtypes=embed_qtypes,
        local_only=args.local_only,
    )

    proxy = None
    if args.profile_csv:
        proxy = GGUFLatencyProxy.from_csv(args.profile_csv, backend=args.backend)
        if args.tg_overhead_us is not None:
            proxy.overhead_us_by_batch[1] = args.tg_overhead_us
        if args.pp_overhead_us is not None:
            proxy.overhead_us_by_batch[args.pp] = args.pp_overhead_us

    tokenizer = AutoTokenizer.from_pretrained(args.hf_model, local_files_only=args.local_only)
    calib = _load_wikitext2_calib(
        tokenizer,
        split="train",
        n_samples=args.calib_samples,
        seq_len=args.calib_seq_len,
        batch_size=args.calib_batch_size,
    )

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    hf_model = AutoModelForCausalLM.from_pretrained(
        args.hf_model,
        dtype=dtype,
        local_files_only=args.local_only,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    evaluator = GGUFEval(
        hf_model,
        mmap,
        calib,
        latency_proxy=proxy,
        pp_tokens=args.pp,
        fake_quant_backend=args.fq_backend,
        device=device,
    )
    print(f"FP16 teacher calibration PPL: {evaluator.fp_ppl:.3f}")

    if args.granularity == "role":
        dim_trans = RoleInBlockGroupTransform(mmap, n_groups=args.n_groups)
    elif args.granularity == "block":
        dim_trans = BlockCoarseTransform(mmap)
    else:
        dim_trans = IdentityPerTensorTransform(mmap)
    print(f"Search space: {dim_trans.summary()}")

    if args.method == "greedy":
        best_scheme, best_score, _ = greedy_sensitivity_search(
            evaluator,
            dim_trans,
            constr=args.constr,
            constr_value=args.budget,
            target=args.target,
        )
    else:
        searcher = GGUFSearcher(
            evaluator,
            dim_trans=dim_trans,
            n_inits=args.n_inits,
            regressor=args.regressor,
            ucb=not args.no_ucb,
            num_samples=args.num_samples,
            seed=args.seed,
        )
        best_scheme, best_score = searcher.search(
            n_iter=args.n_iter,
            target=args.target,
            constr=args.constr,
            constr_value=args.budget,
        )

    metrics = evaluator.eval_metrics(best_scheme)
    recipe = {
        "hf_model": args.hf_model,
        "base_gguf": str(args.base_gguf) if args.base_gguf else None,
        "backend": args.backend,
        "method": args.method,
        "target": args.target,
        "constr": args.constr,
        "budget": args.budget,
        "realized_constr": evaluator.constr(best_scheme),
        "bpw": mmap.estimate_bpw(best_scheme),
        "estimated_payload_bytes": mmap.estimate_nbytes(best_scheme),
        "calib_metrics": metrics,
        "fp_calib_ppl": evaluator.fp_ppl,
        "tensor_types": mmap.to_gguf_qtype_dict(best_scheme),
        "scheme": best_scheme,
    }
    out_json = Path(args.out_recipe)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    print(f"Saved recipe to {out_json} (score={best_score:+.5f}, bpw={recipe['bpw']:.3f})")

    if args.export_gguf:
        export_source = args.base_gguf if (args.base_gguf and Path(args.base_gguf).is_file()) else args.hf_model
        res = export_gguf(
            export_source,
            args.export_gguf,
            mmap,
            best_scheme,
            imatrix_path=args.imatrix,
            keep_intermediate_f16=args.keep_intermediate_f16,
            intermediate_f16_path=args.base_gguf,
            local_files_only=args.local_only,
            verify=True,
        )
        print(
            f"Exported verified GGUF to {res.output_path} "
            f"({res.file_bytes / 1e6:.2f} MB, {res.n_checked_tensors} tensors matched)"
        )


def cmd_export(args: argparse.Namespace) -> None:
    recipe = json.loads(Path(args.recipe).read_text(encoding="utf-8"))
    hf_model = args.hf_model or recipe.get("hf_model")
    base_gguf = args.base_gguf or recipe.get("base_gguf")
    scheme = recipe["scheme"]
    mmap = _load_model_map(
        hf_model=hf_model,
        base_gguf=base_gguf,
        linear_qtypes=TIER1_QTYPES,
        embed_qtypes=TIER1_QTYPES,
        local_only=args.local_only,
    )
    source = base_gguf if (base_gguf and Path(base_gguf).is_file()) else hf_model
    res = export_gguf(
        source,
        args.out_gguf,
        mmap,
        scheme,
        imatrix_path=args.imatrix,
        keep_intermediate_f16=args.keep_intermediate_f16,
        intermediate_f16_path=base_gguf,
        local_files_only=args.local_only,
        verify=True,
    )
    print(
        f"Exported {res.output_path}: {res.file_bytes / 1e6:.2f} MB "
        f"(payload est {res.estimated_payload_bytes / 1e6:.2f} MB, "
        f"{res.n_checked_tensors}/{res.n_checked_tensors} tensors verified)"
    )


def cmd_verify(args: argparse.Namespace) -> None:
    recipe = json.loads(Path(args.recipe).read_text(encoding="utf-8"))
    hf_model = args.hf_model or recipe.get("hf_model")
    base_gguf = args.base_gguf or recipe.get("base_gguf")
    scheme = recipe["scheme"]
    mmap = _load_model_map(
        hf_model=hf_model,
        base_gguf=base_gguf,
        linear_qtypes=TIER1_QTYPES,
        embed_qtypes=TIER1_QTYPES,
        local_only=args.local_only,
    )
    res = verify_gguf_types(args.gguf, mmap, scheme)
    print(
        f"Type verification: exact_match={res.exact_type_match} "
        f"({res.n_checked_tensors - len(res.mismatches)}/{res.n_checked_tensors}), "
        f"file={res.file_bytes / 1e6:.2f} MB"
    )
    if args.bench:
        ngl = 99 if args.backend.startswith("CUDA") else 0
        b = run_llama_bench(args.gguf, pp_tokens=args.pp, tg_tokens=args.tg, n_gpu_layers=ngl)
        print(
            f"llama-bench ({args.backend}): pp{args.pp}={b.pp_tok_per_sec:.1f} t/s "
            f"({b.pp_total_ms:.2f} ms), tg{args.tg}={b.tg_tok_per_sec:.1f} t/s "
            f"({b.tg_ms_per_tok:.3f} ms/tok)"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mico-gguf", description="MiCoGGUF CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_prof = sub.add_parser("profile", help="Profile MUL_MAT operator latencies on target backend")
    p_prof.add_argument("--hf-model", default=None, help="HF model ID or local dir (skips F16 GGUF)")
    p_prof.add_argument("--base-gguf", default=None, help="Optional existing F16 GGUF")
    p_prof.add_argument("--local-only", action="store_true")
    p_prof.add_argument("--backend", default="CUDA0")
    p_prof.add_argument("--pp", type=int, default=512)
    p_prof.add_argument("--qtypes", default=None)
    p_prof.add_argument("--out-csv", required=True)
    p_prof.set_defaults(func=cmd_profile)

    p_search = sub.add_parser("search", help="Search optimal mixed-precision GGUF recipe")
    p_search.add_argument("--hf-model", required=True)
    p_search.add_argument("--base-gguf", default=None, help="Optional existing F16 GGUF (omitted = zero-F16 direct export)")
    p_search.add_argument("--profile-csv", default=None)
    p_search.add_argument("--backend", default="CUDA0")
    p_search.add_argument("--tg-overhead-us", type=float, default=None)
    p_search.add_argument("--pp-overhead-us", type=float, default=None)
    p_search.add_argument("--method", choices=("mico", "greedy"), default="mico")
    p_search.add_argument("--granularity", choices=("role", "block", "tensor"), default="role")
    p_search.add_argument("--n-groups", type=int, default=4)
    p_search.add_argument("--target", default="neg_kl")
    p_search.add_argument("--constr", default="latency_tg")
    p_search.add_argument("--budget", type=float, required=True)
    p_search.add_argument("--linear-qtypes", default=None)
    p_search.add_argument("--embed-qtypes", default=None)
    p_search.add_argument("--fq-backend", choices=("torch", "ggml", "auto"), default="torch")
    p_search.add_argument("--n-inits", type=int, default=16)
    p_search.add_argument("--n-iter", type=int, default=36)
    p_search.add_argument("--regressor", choices=("rf", "xgb"), default="rf")
    p_search.add_argument("--no-ucb", action="store_true")
    p_search.add_argument("--num-samples", type=int, default=1000)
    p_search.add_argument("--calib-samples", type=int, default=32)
    p_search.add_argument("--calib-seq-len", type=int, default=256)
    p_search.add_argument("--calib-batch-size", type=int, default=4)
    p_search.add_argument("--pp", type=int, default=512)
    p_search.add_argument("--seed", type=int, default=42)
    p_search.add_argument("--local-only", action="store_true")
    p_search.add_argument("--imatrix", default=None)
    p_search.add_argument("--keep-intermediate-f16", action="store_true", help="Write & keep intermediate F16 GGUF")
    p_search.add_argument("--out-recipe", required=True)
    p_search.add_argument("--export-gguf", default=None)
    p_search.set_defaults(func=cmd_search)

    p_exp = sub.add_parser("export", help="Export a saved JSON recipe to .gguf")
    p_exp.add_argument("--recipe", required=True)
    p_exp.add_argument("--out-gguf", required=True)
    p_exp.add_argument("--hf-model", default=None)
    p_exp.add_argument("--base-gguf", default=None)
    p_exp.add_argument("--local-only", action="store_true")
    p_exp.add_argument("--imatrix", default=None)
    p_exp.add_argument("--keep-intermediate-f16", action="store_true", help="Write & keep intermediate F16 GGUF")
    p_exp.set_defaults(func=cmd_export)

    p_ver = sub.add_parser("verify", help="Verify exported .gguf against recipe and optionally bench")
    p_ver.add_argument("--recipe", required=True)
    p_ver.add_argument("--gguf", required=True)
    p_ver.add_argument("--hf-model", default=None)
    p_ver.add_argument("--base-gguf", default=None)
    p_ver.add_argument("--local-only", action="store_true")
    p_ver.add_argument("--bench", action="store_true")
    p_ver.add_argument("--backend", default="CUDA0")
    p_ver.add_argument("--pp", type=int, default=512)
    p_ver.add_argument("--tg", type=int, default=128)
    p_ver.set_defaults(func=cmd_verify)

    return parser


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
