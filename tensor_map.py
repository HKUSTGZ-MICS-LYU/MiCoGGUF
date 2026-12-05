"""Mapping between HuggingFace PyTorch modules/parameters and GGUF tensor names.

Supports decoder-only Transformer architectures including Qwen3 (with per-head
``q_norm`` / ``k_norm`` and tied embeddings), Qwen2, Llama, Mistral, Gemma,
and SmolLM.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch.nn as nn

from .qtypes import (
    DEFAULT_EMBED_QTYPES,
    DEFAULT_LINEAR_QTYPES,
    filter_legal_qtypes,
    get_quant_spec,
    sort_qtypes_by_bpw,
)

# Canonical 7 transformer linear roles in execution order inside a block.
TRANSFORMER_LINEAR_ROLES: Tuple[str, ...] = (
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
)

_HF_LAYER_PATTERNS: Tuple[Tuple[re.Pattern, str, str], ...] = (
    (re.compile(r"^model\.layers\.(\d+)\.self_attn\.q_proj\.weight$"), "blk.{i}.attn_q.weight", "attn_q"),
    (re.compile(r"^model\.layers\.(\d+)\.self_attn\.k_proj\.weight$"), "blk.{i}.attn_k.weight", "attn_k"),
    (re.compile(r"^model\.layers\.(\d+)\.self_attn\.v_proj\.weight$"), "blk.{i}.attn_v.weight", "attn_v"),
    (re.compile(r"^model\.layers\.(\d+)\.self_attn\.o_proj\.weight$"), "blk.{i}.attn_output.weight", "attn_output"),
    (re.compile(r"^model\.layers\.(\d+)\.mlp\.gate_proj\.weight$"), "blk.{i}.ffn_gate.weight", "ffn_gate"),
    (re.compile(r"^model\.layers\.(\d+)\.mlp\.up_proj\.weight$"), "blk.{i}.ffn_up.weight", "ffn_up"),
    (re.compile(r"^model\.layers\.(\d+)\.mlp\.down_proj\.weight$"), "blk.{i}.ffn_down.weight", "ffn_down"),
)

_HF_NORM_PATTERNS: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"^model\.layers\.(\d+)\.input_layernorm\.weight$"), "blk.{i}.attn_norm.weight"),
    (re.compile(r"^model\.layers\.(\d+)\.post_attention_layernorm\.weight$"), "blk.{i}.ffn_norm.weight"),
    # Qwen3 per-head Q/K RMSNorms (always kept in F32 in GGUF)
    (re.compile(r"^model\.layers\.(\d+)\.self_attn\.q_norm\.weight$"), "blk.{i}.attn_q_norm.weight"),
    (re.compile(r"^model\.layers\.(\d+)\.self_attn\.k_norm\.weight$"), "blk.{i}.attn_k_norm.weight"),
)

_HF_BIAS_PATTERNS: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"^model\.layers\.(\d+)\.self_attn\.q_proj\.bias$"), "blk.{i}.attn_q.bias"),
    (re.compile(r"^model\.layers\.(\d+)\.self_attn\.k_proj\.bias$"), "blk.{i}.attn_k.bias"),
    (re.compile(r"^model\.layers\.(\d+)\.self_attn\.v_proj\.bias$"), "blk.{i}.attn_v.bias"),
    (re.compile(r"^model\.layers\.(\d+)\.self_attn\.o_proj\.bias$"), "blk.{i}.attn_output.bias"),
)


@dataclass(frozen=True)
class GGUFTensorInfo:
    """Descriptor for one searchable (quantizable) weight tensor."""

    hf_param_name: str
    hf_module_name: str
    gguf_name: str
    role: str
    layer_idx: Optional[int]
    shape: Tuple[int, ...]
    legal_qtypes: Tuple[str, ...]
    is_tied_embedding: bool = False

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def out_features(self) -> int:
        return self.shape[0]

    @property
    def in_features(self) -> int:
        return self.shape[-1]

    def nbytes(self, qtype: str) -> int:
        return get_quant_spec(qtype).nbytes(self.shape)


@dataclass(frozen=True)
class FixedTensorInfo:
    """Descriptor for non-quantized tensors (norms, biases) fixed at F32."""

    hf_param_name: str
    gguf_name: str
    shape: Tuple[int, ...]
    fixed_qtype: str = "F32"

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def nbytes(self) -> int:
        return get_quant_spec(self.fixed_qtype).nbytes(self.shape)


@dataclass
class GGUFModelMap:
    """Complete mapping of searchable and fixed tensors for a CausalLM."""

    model_type: str
    num_layers: int
    tie_word_embeddings: bool
    searchable: List[GGUFTensorInfo]
    fixed: List[FixedTensorInfo]

    @property
    def n_searchable(self) -> int:
        return len(self.searchable)

    @property
    def choices_by_dim(self) -> List[List[str]]:
        return [list(t.legal_qtypes) for t in self.searchable]

    @property
    def fixed_nbytes(self) -> int:
        return sum(t.nbytes for t in self.fixed)

    @property
    def total_numel(self) -> int:
        return sum(t.numel for t in self.searchable) + sum(t.numel for t in self.fixed)

    @property
    def searchable_numel(self) -> int:
        return sum(t.numel for t in self.searchable)

    def estimate_nbytes(self, scheme: Sequence[str], header_bytes: int = 0) -> int:
        """Exact weight payload size in bytes for a per-tensor ``scheme``."""
        if len(scheme) != len(self.searchable):
            raise ValueError(
                f"Expected scheme of length {len(self.searchable)}, got {len(scheme)}"
            )
        quant_bytes = sum(
            tensor.nbytes(qtype)
            for tensor, qtype in zip(self.searchable, scheme)
        )
        return header_bytes + self.fixed_nbytes + quant_bytes

    def estimate_bpw(self, scheme: Sequence[str]) -> float:
        """Effective bits per weight across all model parameters."""
        return (self.estimate_nbytes(scheme) * 8.0) / self.total_numel

    def unique_linear_shapes(self) -> List[Tuple[int, int]]:
        """Unique ``(out_features, in_features)`` shapes of searchable linear layers."""
        seen = []
        for t in self.searchable:
            if t.role in TRANSFORMER_LINEAR_ROLES or t.role == "output":
                shape_2d = (t.out_features, t.in_features)
                if shape_2d not in seen:
                    seen.append(shape_2d)
        return seen

    def to_gguf_qtype_dict(self, scheme: Sequence[str]) -> Dict[str, str]:
        """Map each GGUF tensor name to its assigned ggml_type."""
        if len(scheme) != len(self.searchable):
            raise ValueError(
                f"Expected scheme of length {len(self.searchable)}, got {len(scheme)}"
            )
        return {
            tensor.gguf_name: get_quant_spec(qtype).name
            for tensor, qtype in zip(self.searchable, scheme)
        }


def hf_param_to_gguf(param_name: str) -> Tuple[Optional[str], Optional[str], Optional[int], bool]:
    """Translate a HuggingFace parameter name to GGUF metadata.

    Returns ``(gguf_name, role, layer_idx, is_searchable)``.
    """
    if param_name == "model.embed_tokens.weight":
        return "token_embd.weight", "token_embd", None, True
    if param_name == "lm_head.weight":
        return "output.weight", "output", None, True
    if param_name == "model.norm.weight":
        return "output_norm.weight", "output_norm", None, False

    for pattern, template, role in _HF_LAYER_PATTERNS:
        m = pattern.match(param_name)
        if m:
            idx = int(m.group(1))
            return template.format(i=idx), role, idx, True

    for pattern, template in _HF_NORM_PATTERNS:
        m = pattern.match(param_name)
        if m:
            idx = int(m.group(1))
            return template.format(i=idx), "norm", idx, False

    for pattern, template in _HF_BIAS_PATTERNS:
        m = pattern.match(param_name)
        if m:
            idx = int(m.group(1))
            return template.format(i=idx), "bias", idx, False

    return None, None, None, False


def build_model_map(
    hf_model: nn.Module,
    linear_qtypes: Iterable[str] = DEFAULT_LINEAR_QTYPES,
    embed_qtypes: Iterable[str] = DEFAULT_EMBED_QTYPES,
    include_embedding: bool = True,
    include_lm_head: bool = True,
) -> GGUFModelMap:
    """Inspect a HuggingFace CausalLM and build its ``GGUFModelMap``.

    If ``tie_word_embeddings`` is True (e.g. Qwen3-0.6B), ``lm_head.weight``
    aliases ``model.embed_tokens.weight`` in PyTorch and in GGUF only
    ``token_embd.weight`` is stored on disk, so we avoid double-counting bytes
    and mark ``token_embd.weight`` with ``is_tied_embedding=True``.
    """
    # Unwrap MiCo's HuggingFaceModel wrapper (which stores the HF PreTrainedModel
    # in `.model` and does not itself define `.config`).
    if (
        not hasattr(hf_model, "config")
        and hasattr(hf_model, "model")
        and hasattr(hf_model.model, "config")
    ):
        hf_model = hf_model.model

    cfg = getattr(hf_model, "config", None)
    model_type = getattr(cfg, "model_type", "unknown") if cfg is not None else "unknown"
    num_layers = int(getattr(cfg, "num_hidden_layers", 0)) if cfg is not None else 0
    tie_embeddings = bool(getattr(cfg, "tie_word_embeddings", False)) if cfg is not None else False

    lin_candidates = sort_qtypes_by_bpw(linear_qtypes)
    emb_candidates = sort_qtypes_by_bpw(embed_qtypes)

    searchable: List[GGUFTensorInfo] = []
    fixed: List[FixedTensorInfo] = []

    seen_data_ptrs = set()
    for param_name, param in hf_model.named_parameters(remove_duplicate=False):
        gguf_name, role, layer_idx, is_searchable = hf_param_to_gguf(param_name)
        if gguf_name is None:
            continue

        ptr = param.data_ptr()
        if param_name == "lm_head.weight" and (
            tie_embeddings or (ptr != 0 and ptr in seen_data_ptrs)
        ):
            # In GGUF, tied lm_head is omitted on disk and reuses token_embd.weight.
            continue
        if ptr != 0:
            seen_data_ptrs.add(ptr)

        shape = tuple(int(d) for d in param.shape)
        if not is_searchable:
            fixed.append(FixedTensorInfo(param_name, gguf_name, shape, "F32"))
            continue

        if role == "token_embd":
            if include_embedding:
                legal = tuple(filter_legal_qtypes(shape, emb_candidates))
                searchable.append(
                    GGUFTensorInfo(
                        hf_param_name=param_name,
                        hf_module_name=param_name.rsplit(".", 1)[0],
                        gguf_name=gguf_name,
                        role=role,
                        layer_idx=None,
                        shape=shape,
                        legal_qtypes=legal,
                        is_tied_embedding=tie_embeddings,
                    )
                )
            else:
                fixed.append(FixedTensorInfo(param_name, gguf_name, shape, "F16"))
        elif role == "output":
            if include_lm_head:
                legal = tuple(filter_legal_qtypes(shape, emb_candidates))
                searchable.append(
                    GGUFTensorInfo(
                        hf_param_name=param_name,
                        hf_module_name=param_name.rsplit(".", 1)[0],
                        gguf_name=gguf_name,
                        role=role,
                        layer_idx=None,
                        shape=shape,
                        legal_qtypes=legal,
                        is_tied_embedding=False,
                    )
                )
            else:
                fixed.append(FixedTensorInfo(param_name, gguf_name, shape, "F16"))
        else:
            legal = tuple(filter_legal_qtypes(shape, lin_candidates))
            searchable.append(
                GGUFTensorInfo(
                    hf_param_name=param_name,
                    hf_module_name=param_name.rsplit(".", 1)[0],
                    gguf_name=gguf_name,
                    role=role,
                    layer_idx=layer_idx,
                    shape=shape,
                    legal_qtypes=legal,
                    is_tied_embedding=False,
                )
            )

    if num_layers == 0:
        layer_indices = [t.layer_idx for t in searchable if t.layer_idx is not None]
        num_layers = (max(layer_indices) + 1) if layer_indices else 0

    return GGUFModelMap(
        model_type=model_type,
        num_layers=num_layers,
        tie_word_embeddings=tie_embeddings,
        searchable=searchable,
        fixed=fixed,
    )


_GGUF_BLK_RE = re.compile(r"^blk\.(\d+)\.([a-z0-9_]+)\.weight$")


def build_model_map_from_gguf(
    gguf_path: str,
    linear_qtypes: Iterable[str] = DEFAULT_LINEAR_QTYPES,
    embed_qtypes: Iterable[str] = DEFAULT_EMBED_QTYPES,
    include_embedding: bool = True,
    include_lm_head: bool = True,
) -> GGUFModelMap:
    """Build a ``GGUFModelMap`` directly from a base F16/BF16/F32 ``.gguf`` file.

    This guarantees 100% agreement with the actual tensors present on disk
    (for instance, ``convert_hf_to_gguf.py`` writes both ``token_embd.weight``
    and ``output.weight`` for Qwen3-0.6B even though HF ties them).
    """
    import gguf

    reader = gguf.GGUFReader(str(gguf_path))
    arch_field = reader.get_field("general.architecture")
    model_type = str(arch_field.contents()) if arch_field is not None else "unknown"

    lin_candidates = sort_qtypes_by_bpw(linear_qtypes)
    emb_candidates = sort_qtypes_by_bpw(embed_qtypes)

    searchable: List[GGUFTensorInfo] = []
    fixed: List[FixedTensorInfo] = []

    has_output = any(t.name == "output.weight" for t in reader.tensors)

    for t in reader.tensors:
        name = t.name
        # GGUF stores dimensions in ggml order (ne0 = in_features, ne1 = out_features).
        # Reverse to PyTorch (out_features, in_features) convention.
        ggml_shape = tuple(int(d) for d in t.shape)
        pt_shape = tuple(reversed(ggml_shape)) if len(ggml_shape) >= 2 else ggml_shape

        if name == "token_embd.weight":
            if include_embedding:
                legal = tuple(filter_legal_qtypes(pt_shape, emb_candidates))
                searchable.append(
                    GGUFTensorInfo(
                        hf_param_name="model.embed_tokens.weight",
                        hf_module_name="model.embed_tokens",
                        gguf_name=name,
                        role="token_embd",
                        layer_idx=None,
                        shape=pt_shape,
                        legal_qtypes=legal,
                        is_tied_embedding=not has_output,
                    )
                )
            else:
                fixed.append(FixedTensorInfo("model.embed_tokens.weight", name, pt_shape, "F16"))
            continue

        if name == "output.weight":
            if include_lm_head:
                legal = tuple(filter_legal_qtypes(pt_shape, emb_candidates))
                searchable.append(
                    GGUFTensorInfo(
                        hf_param_name="lm_head.weight",
                        hf_module_name="lm_head",
                        gguf_name=name,
                        role="output",
                        layer_idx=None,
                        shape=pt_shape,
                        legal_qtypes=legal,
                        is_tied_embedding=False,
                    )
                )
            else:
                fixed.append(FixedTensorInfo("lm_head.weight", name, pt_shape, "F16"))
            continue

        m = _GGUF_BLK_RE.match(name)
        if m and m.group(2) in TRANSFORMER_LINEAR_ROLES:
            layer_idx = int(m.group(1))
            role = m.group(2)
            role_to_hf = {
                "attn_q": f"model.layers.{layer_idx}.self_attn.q_proj",
                "attn_k": f"model.layers.{layer_idx}.self_attn.k_proj",
                "attn_v": f"model.layers.{layer_idx}.self_attn.v_proj",
                "attn_output": f"model.layers.{layer_idx}.self_attn.o_proj",
                "ffn_gate": f"model.layers.{layer_idx}.mlp.gate_proj",
                "ffn_up": f"model.layers.{layer_idx}.mlp.up_proj",
                "ffn_down": f"model.layers.{layer_idx}.mlp.down_proj",
            }
            mod_name = role_to_hf[role]
            legal = tuple(filter_legal_qtypes(pt_shape, lin_candidates))
            searchable.append(
                GGUFTensorInfo(
                    hf_param_name=f"{mod_name}.weight",
                    hf_module_name=mod_name,
                    gguf_name=name,
                    role=role,
                    layer_idx=layer_idx,
                    shape=pt_shape,
                    legal_qtypes=legal,
                    is_tied_embedding=False,
                )
            )
        else:
            fixed.append(FixedTensorInfo(name, name, pt_shape, t.tensor_type.name))

    # Deterministic canonical order: token_embd -> blk.{0..L-1} roles -> output
    role_order = {r: idx for idx, r in enumerate(TRANSFORMER_LINEAR_ROLES)}

    def _sort_key(info: GGUFTensorInfo):
        if info.role == "token_embd":
            return (0, -1, 0)
        if info.role == "output":
            return (2, 10**6, 0)
        return (1, info.layer_idx if info.layer_idx is not None else 0, role_order.get(info.role, 99))

    searchable.sort(key=_sort_key)
    layer_indices = [t.layer_idx for t in searchable if t.layer_idx is not None]
    num_layers = (max(layer_indices) + 1) if layer_indices else 0

    return GGUFModelMap(
        model_type=model_type,
        num_layers=num_layers,
        tie_word_embeddings=not has_output,
        searchable=searchable,
        fixed=fixed,
    )


def resolve_hf_model_dir(
    hf_model_or_dir: str,
    *,
    local_files_only: bool = True,
) -> "Path":
    """Resolve a local HuggingFace model directory or cached HF repo ID to a ``Path``."""
    from pathlib import Path

    candidate = Path(hf_model_or_dir)
    if candidate.is_dir():
        return candidate.resolve()

    from huggingface_hub import snapshot_download

    resolved = snapshot_download(
        repo_id=hf_model_or_dir,
        local_files_only=local_files_only,
    )
    return Path(resolved).resolve()


def _read_safetensors_shapes(model_dir: "Path") -> Dict[str, Tuple[int, ...]]:
    """Read tensor shapes directly from safetensors headers without loading weights."""
    import json
    import struct

    shapes: Dict[str, Tuple[int, ...]] = {}
    st_files = sorted(model_dir.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

    for st_path in st_files:
        with st_path.open("rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(header_len).decode("utf-8"))
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            shapes[name] = tuple(int(d) for d in meta["shape"])
    return shapes


def build_model_map_from_hf_dir(
    hf_model_or_dir: str,
    linear_qtypes: Iterable[str] = DEFAULT_LINEAR_QTYPES,
    embed_qtypes: Iterable[str] = DEFAULT_EMBED_QTYPES,
    include_embedding: bool = True,
    include_lm_head: bool = True,
    local_files_only: bool = True,
) -> GGUFModelMap:
    """Build a ``GGUFModelMap`` directly from HF ``config.json`` + safetensors headers.

    Loads zero weight bytes into RAM and requires no intermediate F16 ``.gguf`` file.
    Matches the exact tensor set exported by ``llama.cpp/convert_hf_to_gguf.py``.
    """
    import json

    model_dir = resolve_hf_model_dir(hf_model_or_dir, local_files_only=local_files_only)
    cfg_path = model_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    model_type = str(cfg.get("model_type", "unknown"))
    num_layers = int(cfg.get("num_hidden_layers", 0))
    tie_embeddings = bool(cfg.get("tie_word_embeddings", False))

    st_shapes = _read_safetensors_shapes(model_dir)
    has_output = "lm_head.weight" in st_shapes

    lin_candidates = sort_qtypes_by_bpw(linear_qtypes)
    emb_candidates = sort_qtypes_by_bpw(embed_qtypes)

    searchable: List[GGUFTensorInfo] = []
    fixed: List[FixedTensorInfo] = []

    for param_name, shape in st_shapes.items():
        gguf_name, role, layer_idx, is_searchable = hf_param_to_gguf(param_name)
        if gguf_name is None:
            continue

        if not is_searchable:
            fixed.append(FixedTensorInfo(param_name, gguf_name, shape, "F32"))
            continue

        if role == "token_embd":
            if include_embedding:
                legal = tuple(filter_legal_qtypes(shape, emb_candidates))
                searchable.append(
                    GGUFTensorInfo(
                        hf_param_name=param_name,
                        hf_module_name=param_name.rsplit(".", 1)[0],
                        gguf_name=gguf_name,
                        role=role,
                        layer_idx=None,
                        shape=shape,
                        legal_qtypes=legal,
                        is_tied_embedding=tie_embeddings and (not has_output),
                    )
                )
            else:
                fixed.append(FixedTensorInfo(param_name, gguf_name, shape, "F16"))
        elif role == "output":
            if include_lm_head:
                legal = tuple(filter_legal_qtypes(shape, emb_candidates))
                searchable.append(
                    GGUFTensorInfo(
                        hf_param_name=param_name,
                        hf_module_name=param_name.rsplit(".", 1)[0],
                        gguf_name=gguf_name,
                        role=role,
                        layer_idx=None,
                        shape=shape,
                        legal_qtypes=legal,
                        is_tied_embedding=False,
                    )
                )
            else:
                fixed.append(FixedTensorInfo(param_name, gguf_name, shape, "F16"))
        else:
            legal = tuple(filter_legal_qtypes(shape, lin_candidates))
            searchable.append(
                GGUFTensorInfo(
                    hf_param_name=param_name,
                    hf_module_name=param_name.rsplit(".", 1)[0],
                    gguf_name=gguf_name,
                    role=role,
                    layer_idx=layer_idx,
                    shape=shape,
                    legal_qtypes=legal,
                    is_tied_embedding=False,
                )
            )

    role_order = {r: idx for idx, r in enumerate(TRANSFORMER_LINEAR_ROLES)}

    def _sort_key(info: GGUFTensorInfo):
        if info.role == "token_embd":
            return (0, -1, 0)
        if info.role == "output":
            return (2, 10**6, 0)
        return (1, info.layer_idx if info.layer_idx is not None else 0, role_order.get(info.role, 99))

    searchable.sort(key=_sort_key)
    if num_layers == 0:
        layer_indices = [t.layer_idx for t in searchable if t.layer_idx is not None]
        num_layers = (max(layer_indices) + 1) if layer_indices else 0

    return GGUFModelMap(
        model_type=model_type,
        num_layers=num_layers,
        tie_word_embeddings=not has_output,
        searchable=searchable,
        fixed=fixed,
    )
