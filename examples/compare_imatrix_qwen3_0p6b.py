#!/usr/bin/env python3
"""Fair head-to-head comparison: Official GGUF vs +imatrix vs MiCoGGUF vs MiCoGGUF+imatrix.

Calibration: WikiText-2 train split (same data for both llama-imatrix and MiCoGGUF).
Evaluation:  Held-out WikiText-2 test split (llama-perplexity) + RTX 3080 llama-bench.
Uses ``temporary_gguf(..., keep=False)`` so zero temporary GGUF files remain on disk.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

_EXT_DIR = Path(__file__).resolve().parents[2]
_REPO_ROOT = _EXT_DIR.parent if _EXT_DIR.name == "ext" else _EXT_DIR
for _p in (str(_REPO_ROOT), str(_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from MiCoGGUF.examples.search_qwen3_0p6b import ensure_wikitext2_test_file, run_llama_perplexity
from MiCoGGUF.exporter import convert_hf_to_f16_gguf, export_gguf, temporary_gguf
from MiCoGGUF.profiler.bench_runner import find_llama_cpp_bin, run_llama_bench
from MiCoGGUF.qtypes import TIER1_QTYPES
from MiCoGGUF.tensor_map import build_model_map_from_hf_dir


def ensure_wikitext2_train_file(out_path: Path, max_chars: int = 200000) -> Path:
    if out_path.is_file() and out_path.stat().st_size > 1000:
        return out_path
    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    text = "\n\n".join(x["text"] for x in ds if x["text"].strip())
    if max_chars > 0:
        text = text[:max_chars]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    return out_path


def generate_imatrix(
    f16_gguf: Path,
    train_txt: Path,
    out_imatrix: Path,
    *,
    chunks: int = 32,
    ctx_size: int = 512,
    ngl: int = 99,
) -> Path:
    if out_imatrix.is_file() and out_imatrix.stat().st_size > 1024:
        return out_imatrix
    exe = find_llama_cpp_bin("llama-imatrix")
    out_imatrix.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(exe),
        "-m",
        str(f16_gguf),
        "-f",
        str(train_txt),
        "-o",
        str(out_imatrix),
        "-c",
        str(ctx_size),
        "--chunks",
        str(chunks),
        "-ngl",
        str(ngl),
        "--no-ppl",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
    if proc.returncode != 0 or not out_imatrix.is_file():
        raise RuntimeError(
            f"llama-imatrix failed (rc={proc.returncode}):\n"
            f"{proc.stdout[-800:]}\n{proc.stderr[-800:]}"
        )
    return out_imatrix


def quantize_official(
    f16_gguf: Path,
    out_gguf: Path,
    preset: str,
    imatrix_path: Optional[Path] = None,
) -> Path:
    exe = find_llama_cpp_bin("llama-quantize")
    cmd = [str(exe)]
    if imatrix_path is not None:
        cmd.extend(["--imatrix", str(imatrix_path)])
    cmd.extend([str(f16_gguf), str(out_gguf), preset])
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return out_gguf


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare MiCoGGUF vs llama-imatrix on Qwen3-0.6B")
    parser.add_argument("--hf-model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--recipe", type=Path, default=Path("ext/MiCoGGUF/output/qwen3_0p6b_exp/micogguf_recipe.json"))
    parser.add_argument("--base-gguf", type=Path, default=Path("ext/MiCoGGUF/output/qwen3-0.6b-f16.gguf"))
    parser.add_argument("--out-dir", type=Path, default=Path("ext/MiCoGGUF/output/imatrix_cmp"))
    parser.add_argument("--imatrix-chunks", type=int, default=32)
    parser.add_argument("--ppl-chunks", type=int, default=24)
    parser.add_argument("--ngl", type=int, default=99)
    parser.add_argument("--keep-temp-ggufs", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    wt2_train = ensure_wikitext2_train_file(args.out_dir / "wikitext2_train.txt")
    wt2_test = ensure_wikitext2_test_file(args.out_dir / "wikitext2_test.txt")

    recipe = json.loads(args.recipe.read_text(encoding="utf-8"))
    mico_scheme = recipe["scheme"]
    mmap = build_model_map_from_hf_dir(
        args.hf_model, linear_qtypes=TIER1_QTYPES, embed_qtypes=TIER1_QTYPES, local_files_only=True
    )

    use_existing_f16 = args.base_gguf is not None and args.base_gguf.is_file()
    f16_target = args.base_gguf if use_existing_f16 else args.out_dir / "qwen3-0.6b-tmp-f16.gguf"

    rows: List[Dict[str, object]] = []

    with temporary_gguf(f16_target, keep=use_existing_f16) as f16_path:
        if not f16_path.is_file():
            convert_hf_to_f16_gguf(args.hf_model, f16_path, local_files_only=True)

        # 1. Generate WikiText-2 train imatrix once
        imatrix_path = generate_imatrix(
            f16_path, wt2_train, args.out_dir / "qwen3-0.6b-wt2-train.imatrix.gguf",
            chunks=args.imatrix_chunks, ngl=args.ngl,
        )
        print(f"Generated imatrix on WikiText-2 train ({args.imatrix_chunks}x512): {imatrix_path}")

        def _eval_one(label: str, path: Path) -> None:
            b = run_llama_bench(path, pp_tokens=512, tg_tokens=128, n_gpu_layers=args.ngl, repetitions=3)
            ppl = run_llama_perplexity(path, wt2_test, n_gpu_layers=args.ngl, ctx_size=512, chunks=args.ppl_chunks)
            row = {
                "label": label,
                "size_mb": round(b.file_bytes / 1e6, 2),
                "pp512_ts": round(b.pp_tok_per_sec, 1),
                "tg128_ts": round(b.tg_tok_per_sec, 1),
                "tg_ms": round(b.tg_ms_per_tok, 3),
                "wt2_test_ppl": round(ppl, 4),
            }
            rows.append(row)
            print(
                f"  {label:22s} | size={row['size_mb']:6.1f} MB | "
                f"pp512={row['pp512_ts']:7.1f} t/s | tg128={row['tg128_ts']:6.1f} t/s "
                f"({row['tg_ms']:.3f} ms) | WT2-PPL={row['wt2_test_ppl']:.4f}"
            )

        print("\n=== F16 Reference ===")
        _eval_one("F16_ref", f16_path)

        print("\n=== Official Static Presets (no imatrix vs +imatrix) ===")
        for preset in ("Q3_K_M", "Q4_0", "Q4_K_M", "Q5_K_M", "Q6_K"):
            for use_im in (False, True):
                suffix = "+imatrix" if use_im else ""
                label = f"{preset}{suffix}"
                tmp_path = args.out_dir / f"tmp_{preset.lower()}_{'im' if use_im else 'noim'}.gguf"
                with temporary_gguf(tmp_path, keep=args.keep_temp_ggufs) as p:
                    quantize_official(f16_path, p, preset, imatrix_path if use_im else None)
                    _eval_one(label, p)

        print("\n=== MiCoGGUF (no imatrix vs +imatrix) ===")
        for use_im in (False, True):
            label = "MiCoGGUF+imatrix" if use_im else "MiCoGGUF"
            tmp_path = args.out_dir / f"tmp_micogguf_{'im' if use_im else 'noim'}.gguf"
            with temporary_gguf(tmp_path, keep=args.keep_temp_ggufs) as p:
                if use_im:
                    export_gguf(f16_path, p, mmap, mico_scheme, imatrix_path=imatrix_path, verify=True)
                else:
                    export_gguf(args.hf_model, p, mmap, mico_scheme, keep_intermediate_f16=False, verify=True)
                _eval_one(label, p)

    out_json = args.out_dir / "imatrix_comparison.json"
    out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nSaved comparison to {out_json}")


if __name__ == "__main__":
    main()
