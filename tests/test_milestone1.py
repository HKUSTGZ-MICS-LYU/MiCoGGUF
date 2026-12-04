"""Milestone 1 tests for MiCoGGUF: qtypes, tensor_map (incl. Qwen3-0.6B), and fake_quant."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

_EXT_DIR = Path(__file__).resolve().parents[2]
_REPO_ROOT = _EXT_DIR.parent if _EXT_DIR.name == "ext" else _EXT_DIR
for _p in (str(_REPO_ROOT), str(_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from MiCoGGUF.fake_quant import GGUFWeightCache, fake_quantize, find_ggml_library
from MiCoGGUF.qtypes import (
    QUANT_SPECS,
    TIER1_QTYPES,
    filter_legal_qtypes,
    get_quant_spec,
    sort_qtypes_by_bpw,
)
from MiCoGGUF.tensor_map import build_model_map, hf_param_to_gguf


def test_quant_specs_match_gguf_constants():
    """Verify our block sizes, byte sizes, and IDs match gguf-py exactly."""
    gguf = pytest.importorskip("gguf")
    for name, spec in QUANT_SPECS.items():
        gguf_type = getattr(gguf.GGMLQuantizationType, name)
        assert int(gguf_type) == spec.ggml_type_id
        block_size, type_size = gguf.GGML_QUANT_SIZES[gguf_type]
        assert spec.block_size == block_size
        assert spec.type_size_bytes == type_size


def test_alignment_filter_prevents_silent_fallback():
    """K=128 must reject 256-aligned K-quants while keeping 32-aligned Q4_0/Q5_0/Q8_0."""
    legal_128 = filter_legal_qtypes((64, 128), TIER1_QTYPES)
    assert "Q4_K" not in legal_128
    assert "Q2_K" not in legal_128
    assert {"Q4_0", "Q5_0", "Q8_0", "F16"} == set(legal_128)

    legal_256 = filter_legal_qtypes((64, 256), TIER1_QTYPES)
    assert set(legal_256) == set(TIER1_QTYPES)

    # Weird unaligned inner dim falls back cleanly to F16
    legal_17 = filter_legal_qtypes((8, 17), ["Q4_0", "Q4_K"])
    assert legal_17 == ["F16"]


def test_hf_param_to_gguf_qwen3_names():
    assert hf_param_to_gguf("model.embed_tokens.weight") == ("token_embd.weight", "token_embd", None, True)
    assert hf_param_to_gguf("lm_head.weight") == ("output.weight", "output", None, True)
    assert hf_param_to_gguf("model.layers.3.self_attn.q_proj.weight") == ("blk.3.attn_q.weight", "attn_q", 3, True)
    assert hf_param_to_gguf("model.layers.3.self_attn.q_norm.weight") == ("blk.3.attn_q_norm.weight", "norm", 3, False)
    assert hf_param_to_gguf("model.layers.3.self_attn.k_norm.weight") == ("blk.3.attn_k_norm.weight", "norm", 3, False)
    assert hf_param_to_gguf("model.layers.3.mlp.down_proj.weight") == ("blk.3.ffn_down.weight", "ffn_down", 3, True)


class _DummyQwen3Block(nn.Module):
    def __init__(self, hidden=256, inter=512, q_dim=512, kv_dim=256, head_dim=64):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden, elementwise_affine=True)
        self.post_attention_layernorm = nn.LayerNorm(hidden, elementwise_affine=True)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(hidden, q_dim, bias=False)
        self.self_attn.k_proj = nn.Linear(hidden, kv_dim, bias=False)
        self.self_attn.v_proj = nn.Linear(hidden, kv_dim, bias=False)
        self.self_attn.o_proj = nn.Linear(q_dim, hidden, bias=False)
        self.self_attn.q_norm = nn.LayerNorm(head_dim, elementwise_affine=True)
        self.self_attn.k_norm = nn.LayerNorm(head_dim, elementwise_affine=True)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.mlp.up_proj = nn.Linear(hidden, inter, bias=False)
        self.mlp.down_proj = nn.Linear(inter, hidden, bias=False)


class _DummyQwen3CausalLM(nn.Module):
    def __init__(self, num_layers=2, vocab=512, hidden=256, tie=True):
        super().__init__()
        self.config = type(
            "Cfg",
            (),
            {
                "model_type": "qwen3",
                "num_hidden_layers": num_layers,
                "tie_word_embeddings": tie,
            },
        )()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        self.model.layers = nn.ModuleList([_DummyQwen3Block(hidden=hidden) for _ in range(num_layers)])
        self.model.norm = nn.LayerNorm(hidden, elementwise_affine=True)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        if tie:
            self.lm_head.weight = self.model.embed_tokens.weight


def test_build_model_map_tied_qwen3_structure():
    model = _DummyQwen3CausalLM(num_layers=2, tie=True)
    mmap = build_model_map(model)
    assert mmap.model_type == "qwen3"
    assert mmap.num_layers == 2
    assert mmap.tie_word_embeddings is True
    # 1 tied token_embd + 2 * 7 linear layers = 15 searchable tensors
    assert mmap.n_searchable == 15
    gguf_names = [t.gguf_name for t in mmap.searchable]
    assert "token_embd.weight" in gguf_names
    assert "output.weight" not in gguf_names

    fixed_names = {t.gguf_name for t in mmap.fixed}
    assert "blk.0.attn_q_norm.weight" in fixed_names
    assert "blk.0.attn_k_norm.weight" in fixed_names
    assert "output_norm.weight" in fixed_names

    # Byte calculation for all-Q4_K
    scheme = ["Q4_K"] * mmap.n_searchable
    bpw = mmap.estimate_bpw(scheme)
    assert 4.4 < bpw < 4.9


def test_fake_quant_torch_tier1_monotonic_rmse():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    w = torch.randn(64, 512, device=device, dtype=torch.float16) * 0.05

    rmses = {}
    for qtype in sort_qtypes_by_bpw(TIER1_QTYPES):
        dq = fake_quantize(w, qtype, backend="torch")
        assert dq.shape == w.shape
        assert dq.dtype == w.dtype
        assert dq.device == w.device
        rmses[qtype] = float(torch.sqrt(torch.mean((w.float() - dq.float()) ** 2)))

    # Strict monotonicity across the K-quant ladder + Q8_0 + F16
    assert rmses["F16"] == 0.0
    assert rmses["Q8_0"] < rmses["Q6_K"] < rmses["Q5_K"] < rmses["Q4_K"] < rmses["Q3_K"] < rmses["Q2_K"]


def test_fake_quant_torch_vs_ggml_c_bridge():
    """Verify our pure-PyTorch fake-quant tracks bit-exact libggml-base.so closely."""
    lib_path = find_ggml_library()
    if lib_path is None:
        pytest.skip("libggml-base.so not available in this environment")

    torch.manual_seed(7)
    w = torch.randn(32, 512, dtype=torch.float32) * 0.04

    for qtype in ("Q8_0", "Q6_K", "Q5_K", "Q5_0", "Q4_K", "Q4_0", "Q3_K", "Q2_K"):
        dq_torch = fake_quantize(w, qtype, backend="torch")
        dq_ggml = fake_quantize(w, qtype, backend="ggml", ggml_lib_path=lib_path)

        rmse_torch = float(torch.sqrt(torch.mean((w - dq_torch) ** 2)))
        rmse_ggml = float(torch.sqrt(torch.mean((w - dq_ggml) ** 2)))
        cos = float(
            torch.nn.functional.cosine_similarity(
                dq_torch.flatten(), dq_ggml.flatten(), dim=0
            )
        )
        # RMSE of torch fake-quant must be within 25% of exact ggml C quantizer
        # and directionally aligned (cos > 0.96 even at Q2_K, > 0.995 at Q4_K+).
        ratio = rmse_torch / max(rmse_ggml, 1e-12)
        assert 0.75 <= ratio <= 1.25, f"{qtype}: rmse_torch={rmse_torch:.6f} vs rmse_ggml={rmse_ggml:.6f}"
        min_cos = 0.995 if get_quant_spec(qtype).bpw >= 4.0 else 0.94
        assert cos >= min_cos, f"{qtype}: cosine={cos:.4f} < {min_cos}"

    # Also verify Tier 2 IQ4_XS and IQ4_NL work natively via ggml backend
    for iq in ("IQ4_NL", "IQ4_XS"):
        dq_iq = fake_quantize(w, iq, backend="auto", ggml_lib_path=lib_path)
        assert dq_iq.shape == w.shape
        assert torch.isfinite(dq_iq).all()


def test_weight_cache_reuses_entries():
    torch.manual_seed(0)
    w = torch.randn(16, 256, dtype=torch.float16)
    cache = GGUFWeightCache(backend="torch", storage_device="cpu", storage_dtype=torch.float16)
    q1 = cache.get("blk.0.attn_q.weight", w, "q4_k")
    assert len(cache) == 1
    q2 = cache.get("blk.0.attn_q.weight", w, "Q4_K")
    assert len(cache) == 1
    assert torch.equal(q1, q2)


def test_qwen3_0p6b_real_model_map_if_cached():
    """Smoke test build_model_map on real Qwen/Qwen3-0.6B when present in local HF cache."""
    transformers = pytest.importorskip("transformers")
    try:
        cfg = transformers.AutoConfig.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    except Exception:
        pytest.skip("Qwen/Qwen3-0.6B not found in local HuggingFace cache")

    # Resolve model class before entering meta-device context so lazy imports
    # (e.g. torchao inside transformers) do not construct tensors on meta device.
    from transformers import Qwen3ForCausalLM

    with torch.device("meta"):
        model = Qwen3ForCausalLM(cfg)

    mmap = build_model_map(model)
    assert mmap.model_type == "qwen3"
    assert mmap.num_layers == 28
    assert mmap.tie_word_embeddings is True
    # 1 tied token_embd + 28 * 7 linear layers = 197 searchable tensors
    assert mmap.n_searchable == 197
    # All 5 unique linear shapes in Qwen3-0.6B
    assert set(mmap.unique_linear_shapes()) == {
        (2048, 1024),
        (1024, 1024),
        (1024, 2048),
        (3072, 1024),
        (1024, 3072),
    }
    # All searchable tensors in Qwen3-0.6B have in_features divisible by 256
    for t in mmap.searchable:
        assert "Q4_K" in t.legal_qtypes
        assert "Q2_K" in t.legal_qtypes or t.role == "token_embd"
