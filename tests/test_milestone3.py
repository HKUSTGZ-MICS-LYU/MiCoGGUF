"""Milestone 3 tests for MiCoGGUF: dim_transform, GGUFEval, GGUFSearcher, and greedy baseline."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

_EXT_DIR = Path(__file__).resolve().parents[2]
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
from MiCoGGUF.profiler.gguf_proxy import GGUFLatencyProxy, OpLatencyRecord
from MiCoGGUF.searcher import GGUFSearcher, greedy_sensitivity_search
from MiCoGGUF.tensor_map import build_model_map


class _TinyBlock(nn.Module):
    def __init__(self, hidden=256, inter=512):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden)
        self.post_attention_layernorm = nn.LayerNorm(hidden)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.mlp.up_proj = nn.Linear(hidden, inter, bias=False)
        self.mlp.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x):
        h = self.input_layernorm(x)
        attn = self.self_attn.o_proj(
            self.self_attn.q_proj(h) + self.self_attn.k_proj(h) + self.self_attn.v_proj(h)
        )
        x = x + attn * 0.1
        h2 = self.post_attention_layernorm(x)
        mlp = self.mlp.down_proj(torch.nn.functional.silu(self.mlp.gate_proj(h2)) * self.mlp.up_proj(h2))
        return x + mlp * 0.1


class _TinyCausalLM(nn.Module):
    def __init__(self, num_layers=4, vocab=256, hidden=256, inter=512):
        super().__init__()
        self.config = SimpleNamespace(
            model_type="qwen3",
            num_hidden_layers=num_layers,
            tie_word_embeddings=False,
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        self.model.layers = nn.ModuleList([_TinyBlock(hidden, inter) for _ in range(num_layers)])
        self.model.norm = nn.LayerNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids, use_cache=False):
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = layer(x)
        x = self.model.norm(x)
        return SimpleNamespace(logits=self.lm_head(x))


def _make_dummy_proxy(qtypes) -> GGUFLatencyProxy:
    # Synthetic latency table with intentional Q5_K > Q6_K inversion to test latency awareness
    cost_factor = {
        "Q2_K": 0.70,
        "Q3_K": 0.85,
        "Q4_0": 0.65,  # fast SIMD/MMVQ
        "Q4_K": 0.78,
        "Q5_0": 0.92,
        "Q5_K": 1.15,  # slow unpack
        "Q6_K": 1.05,
        "Q8_0": 1.30,
        "F16": 2.00,
    }
    records = []
    for shape in [(256, 256), (512, 256), (256, 512)]:
        for q in qtypes:
            base = (shape[0] * shape[1]) / 1e4
            records.append(OpLatencyRecord("CUDA0", q, shape[0], shape[1], 1, base * cost_factor[q]))
            records.append(OpLatencyRecord("CUDA0", q, shape[0], shape[1], 64, base * 8.0 * cost_factor[q]))
    return GGUFLatencyProxy("CUDA0", records=records)


def test_dim_transforms_preserve_legal_choices():
    torch.manual_seed(0)
    model = _TinyCausalLM(num_layers=4)
    mmap = build_model_map(model, linear_qtypes=["Q2_K", "Q4_0", "Q4_K", "Q8_0"], embed_qtypes=["Q4_K", "Q8_0"])

    # Identity: 1 emb + 4*7 linears + 1 lm_head = 30
    id_tf = IdentityPerTensorTransform(mmap)
    assert id_tf.in_dim == 30
    assert id_tf.out_dim == 30

    # BlockCoarse: 4 blocks + emb + output = 6
    blk_tf = BlockCoarseTransform(mmap)
    assert blk_tf.in_dim == 6
    expanded = blk_tf(["Q8_0", "Q4_K", "Q4_0", "Q2_K", "Q4_K", "Q8_0"])
    assert len(expanded) == 30
    assert expanded[0] == "Q8_0" and expanded[-1] == "Q8_0"

    # RoleInBlockGroup (n_groups=2): 2*7 + 2 = 16
    role_tf = RoleInBlockGroupTransform(mmap, n_groups=2)
    assert role_tf.in_dim == 16
    expanded_r = role_tf([c[0] for c in role_tf.coarse_choices])
    assert len(expanded_r) == 30


def test_gguf_eval_and_searcher_end_to_end():
    torch.manual_seed(123)
    model = _TinyCausalLM(num_layers=4)
    qtypes = ["Q2_K", "Q4_0", "Q4_K", "Q5_K", "Q6_K", "Q8_0"]
    mmap = build_model_map(model, linear_qtypes=qtypes, embed_qtypes=["Q4_K", "Q6_K", "Q8_0"])
    proxy = _make_dummy_proxy(qtypes)

    calib = [torch.randint(0, 256, (2, 16)) for _ in range(2)]
    evaluator = GGUFEval(
        model,
        mmap,
        calib,
        latency_proxy=proxy,
        pp_tokens=64,
        fake_quant_backend="torch",
        device="cpu",
    )

    # All-Q8_0 must achieve much lower KL (higher neg_kl) than all-Q2_K
    q8_scheme = ["Q8_0"] * mmap.n_searchable
    q2_scheme = [t.legal_qtypes[0] for t in mmap.searchable]
    m_q8 = evaluator.eval_metrics(q8_scheme)
    m_q2 = evaluator.eval_metrics(q2_scheme)
    assert m_q8["kl"] < m_q2["kl"]
    assert m_q8["top1_agreement"] >= m_q2["top1_agreement"]

    # Run GGUFSearcher under a latency_tg constraint midway between min and max
    tf = BlockCoarseTransform(mmap)
    evaluator.set_constraint("latency_tg")
    max_lat = evaluator.constr(q8_scheme)
    min_lat = evaluator.constr([min(t.legal_qtypes, key=lambda q: proxy.predict_op_us(t.out_features, t.in_features, q, 1)) for t in mmap.searchable])
    target_lat = 0.5 * (min_lat + max_lat)

    searcher = GGUFSearcher(
        evaluator,
        dim_trans=tf,
        n_inits=6,
        regressor="rf",
        ucb=True,
        num_samples=80,
        seed=7,
    )
    best_scheme, best_score = searcher.search(
        n_iter=6,
        target="neg_kl",
        constr="latency_tg",
        constr_value=target_lat,
        verbose=False,
    )
    assert len(best_scheme) == mmap.n_searchable
    assert evaluator.constr(best_scheme) <= target_lat + 1e-9
    assert best_score <= 0.0
    assert len(searcher.best_trace) == 7

    # Also verify greedy_sensitivity_search baseline satisfies the same constraint
    g_scheme, g_score, sens = greedy_sensitivity_search(
        evaluator,
        tf,
        constr="latency_tg",
        constr_value=target_lat,
        target="neg_kl",
        verbose=False,
    )
    assert len(g_scheme) == mmap.n_searchable
    assert evaluator.constr(g_scheme) <= target_lat + 1e-9
    assert len(sens) == tf.in_dim


def test_orthogonal_grid_sample_and_adaptive_rf_hyperparams():
    torch.manual_seed(0)
    model = _TinyCausalLM(num_layers=4)
    qtypes = ["Q2_K", "Q4_0", "Q4_K", "Q6_K", "Q8_0"]
    mmap = build_model_map(model, linear_qtypes=qtypes, embed_qtypes=["Q4_K", "Q6_K", "Q8_0"])
    proxy = _make_dummy_proxy(qtypes)
    calib = [torch.randint(0, 256, (2, 16))]
    evaluator = GGUFEval(model, mmap, calib, latency_proxy=proxy, pp_tokens=64, device="cpu")

    # in_dim = 30 (> 20) triggers MiCo's adaptive RF depth/estimators regularization
    id_tf = IdentityPerTensorTransform(mmap)
    searcher = GGUFSearcher(evaluator, dim_trans=id_tf, n_inits=16, initial_method="orth", seed=42)
    rf = searcher._build_rf_model(16)
    assert rf.n_estimators == 250
    assert rf.max_depth == 5

    # Orthogonal grid probes should cover every dimension in disjoint drops from high
    probes = searcher._grid_sample_orthogonal(10)
    assert len(probes) == 10
    high = [c[-1] for c in searcher.choices_by_dim]
    perturbed_dims = set()
    for p in probes:
        diff = [i for i, (a, b) in enumerate(zip(p, high)) if a != b]
        assert 1 <= len(diff) <= 4
        perturbed_dims.update(diff)
    assert len(perturbed_dims) == id_tf.in_dim
