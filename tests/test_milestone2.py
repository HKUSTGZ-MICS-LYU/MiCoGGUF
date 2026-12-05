"""Milestone 2 tests for MiCoGGUF: profiler, GGUFLatencyProxy, and exporter helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_EXT_DIR = Path(__file__).resolve().parents[2]
_REPO_ROOT = _EXT_DIR.parent if _EXT_DIR.name == "ext" else _EXT_DIR
for _p in (str(_REPO_ROOT), str(_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from MiCoGGUF.exporter import temporary_gguf, write_tensor_type_file
from MiCoGGUF.profiler.bench_runner import format_mul_mat_test_line
from MiCoGGUF.profiler.gguf_proxy import GGUFLatencyProxy, OpLatencyRecord
from MiCoGGUF.tensor_map import GGUFModelMap, GGUFTensorInfo, build_model_map_from_hf_dir


def _dummy_model_map() -> GGUFModelMap:
    tensors = [
        GGUFTensorInfo("model.embed_tokens.weight", "model.embed_tokens", "token_embd.weight", "token_embd", None, (4096, 256), ("Q4_K", "Q8_0")),
        GGUFTensorInfo("model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.q_proj", "blk.0.attn_q.weight", "attn_q", 0, (512, 256), ("Q4_K", "Q8_0")),
        GGUFTensorInfo("model.layers.0.mlp.down_proj.weight", "model.layers.0.mlp.down_proj", "blk.0.ffn_down.weight", "ffn_down", 0, (256, 512), ("Q4_K", "Q8_0")),
        GGUFTensorInfo("lm_head.weight", "lm_head", "output.weight", "output", None, (4096, 256), ("Q4_K", "Q8_0")),
    ]
    return GGUFModelMap(
        model_type="qwen3",
        num_layers=1,
        tie_word_embeddings=False,
        searchable=tensors,
        fixed=[],
    )


def test_format_mul_mat_test_line_strides():
    line = format_mul_mat_test_line(1024, 3072, 1, "Q4_K", "test_op")
    parts = line.split()
    assert parts[0] == "28"  # GGML_OP_MUL_MAT
    assert parts[2:4] == ["1024", "1"]
    assert parts[8] == "12"  # Q4_K type id
    assert parts[9:11] == ["3072", "1024"]
    # nb0=144, nb1=(3072/256)*144=1728, nb2=1728*1024=1769472
    assert parts[13:16] == ["144", "1728", "1769472"]
    assert parts[-1] == "test_op"


def test_latency_proxy_lut_csv_calibration_and_parametric(tmp_path):
    records = [
        OpLatencyRecord("CUDA0", "Q4_K", 512, 256, 1, 10.0),
        OpLatencyRecord("CUDA0", "Q8_0", 512, 256, 1, 18.0),
        OpLatencyRecord("CUDA0", "Q4_K", 256, 512, 1, 11.0),
        OpLatencyRecord("CUDA0", "Q8_0", 256, 512, 1, 19.0),
        OpLatencyRecord("CUDA0", "Q4_K", 4096, 256, 1, 40.0),
        OpLatencyRecord("CUDA0", "Q8_0", 4096, 256, 1, 70.0),
        OpLatencyRecord("CUDA0", "Q4_K", 512, 256, 512, 80.0),
        OpLatencyRecord("CUDA0", "Q8_0", 512, 256, 512, 120.0),
        OpLatencyRecord("CUDA0", "Q4_K", 256, 512, 512, 85.0),
        OpLatencyRecord("CUDA0", "Q8_0", 256, 512, 512, 125.0),
    ]
    proxy = GGUFLatencyProxy("CUDA0", records=records)
    csv_path = tmp_path / "ops.csv"
    proxy.save_csv(csv_path)
    reloaded = GGUFLatencyProxy.from_csv(csv_path, backend="CUDA0")

    mmap = _dummy_model_map()
    q8_scheme = ["Q8_0"] * mmap.n_searchable
    q4_scheme = ["Q4_K"] * mmap.n_searchable

    # Decode: 18 + 19 + 70 = 107 us before overhead; calibrate against 157 us -> overhead=50 us
    ov_tg = reloaded.calibrate_overhead(mmap, q8_scheme, measured_total_us=157.0, batch_tokens=1)
    assert ov_tg == pytest.approx(50.0)
    assert reloaded.predict_model_us(mmap, q4_scheme, batch_tokens=1) == pytest.approx(50.0 + 10.0 + 11.0 + 40.0)

    # Prefill (pp512): LM head still uses batch=1 (70 us for Q8_0, 40 us for Q4_K)
    ov_pp = reloaded.calibrate_overhead(mmap, q8_scheme, measured_total_us=415.0, batch_tokens=512)
    assert ov_pp == pytest.approx(415.0 - (120.0 + 125.0 + 70.0))
    assert reloaded.predict_model_us(mmap, q4_scheme, batch_tokens=512) == pytest.approx(ov_pp + 80.0 + 85.0 + 40.0)

    # Parametric fallback on unseen shape (1024, 512)
    pred_unseen = reloaded.predict_op_us(1024, 512, "Q4_K", batch_tokens=1)
    assert pred_unseen > 0.0


def test_write_tensor_type_file_format(tmp_path):
    mmap = _dummy_model_map()
    scheme = ["Q8_0", "Q4_K", "Q4_K", "Q8_0"]
    out = write_tensor_type_file(mmap, scheme, tmp_path / "types.txt")
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines == [
        r"^token_embd\.weight$=q8_0",
        r"^blk\.0\.attn_q\.weight$=q4_k",
        r"^blk\.0\.ffn_down\.weight$=q4_k",
        r"^output\.weight$=q8_0",
    ]


def test_saved_qwen3_profiles_and_validation_if_present():
    val_path = _EXT_DIR / "MiCoGGUF" / "profiles" / "qwen3_0p6b_proxy_validation.json"
    if not val_path.is_file():
        pytest.skip("qwen3_0p6b_proxy_validation.json not generated yet")

    data = json.loads(val_path.read_text(encoding="utf-8"))
    assert "CUDA0" in data["backends"]
    cuda_stats = data["backends"]["CUDA0"]
    assert cuda_stats["tg_mape_pct"] < 10.0
    assert cuda_stats["pp_mape_pct"] < 15.0


def test_temporary_gguf_deletes_by_default_and_keeps_when_requested(tmp_path):
    p_del = tmp_path / "transient.gguf"
    with temporary_gguf(p_del, keep=False) as p:
        p.write_bytes(b"gguf-bytes")
        assert p.is_file()
    assert not p_del.exists()

    # Also deletes on exception when keep=False
    p_err = tmp_path / "on_error.gguf"
    with pytest.raises(RuntimeError):
        with temporary_gguf(p_err, keep=False) as p:
            p.write_bytes(b"gguf-bytes")
            raise RuntimeError("boom")
    assert not p_err.exists()

    # Retains file when keep=True
    p_keep = tmp_path / "retained.gguf"
    with temporary_gguf(p_keep, keep=True) as p:
        p.write_bytes(b"gguf-bytes")
    assert p_keep.is_file()


def test_build_model_map_from_hf_dir_qwen3_zero_weight_load():
    try:
        mmap = build_model_map_from_hf_dir("Qwen/Qwen3-0.6B", local_files_only=True)
    except Exception:
        pytest.skip("Qwen/Qwen3-0.6B not found in local HuggingFace cache")

    assert mmap.model_type == "qwen3"
    assert mmap.num_layers == 28
    # Matches convert_hf_to_gguf.py exactly: 1 token_embd + 196 linears + 1 output = 198
    assert mmap.n_searchable == 198
    assert mmap.searchable[0].gguf_name == "token_embd.weight"
    assert mmap.searchable[-1].gguf_name == "output.weight"
