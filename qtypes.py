"""GGML quantization type metadata, alignment checks, and byte-size accounting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple


@dataclass(frozen=True)
class GGMLQuantSpec:
    """Metadata describing a single ``ggml_type`` weight format."""

    name: str
    ggml_type_id: int
    block_size: int
    type_size_bytes: int
    cli_name: str
    is_kquant: bool = False
    is_iquant: bool = False
    is_float: bool = False
    tier: int = 1

    @property
    def bpw(self) -> float:
        """Effective bits per weight (excluding GGUF file header)."""
        return (self.type_size_bytes * 8.0) / self.block_size

    def supports_shape(self, shape: Sequence[int]) -> bool:
        """Return whether a tensor shape satisfies ggml inner-dim alignment."""
        if not shape:
            return False
        inner = int(shape[-1])
        return inner > 0 and (inner % self.block_size == 0)

    def nbytes(self, shape: Sequence[int]) -> int:
        """Exact quantized payload size in bytes for ``shape``."""
        if not self.supports_shape(shape):
            raise ValueError(
                f"Shape {tuple(shape)} is not aligned to block_size={self.block_size} "
                f"for ggml type {self.name}"
            )
        numel = 1
        for dim in shape:
            numel *= int(dim)
        return (numel // self.block_size) * self.type_size_bytes

    def physical_features(self) -> Tuple[float, float, float, float]:
        """Numeric feature vector for surrogate models (avoiding raw enum order)."""
        return (
            self.bpw,
            float(self.block_size),
            1.0 if self.is_kquant else 0.0,
            1.0 if self.is_iquant else 0.0,
        )


# Official ggml_type IDs and (block_size, type_size_bytes) from ggml/include/ggml.h
QUANT_SPECS: Dict[str, GGMLQuantSpec] = {
    "F32": GGMLQuantSpec("F32", 0, 1, 4, "f32", is_float=True, tier=1),
    "F16": GGMLQuantSpec("F16", 1, 1, 2, "f16", is_float=True, tier=1),
    "BF16": GGMLQuantSpec("BF16", 30, 1, 2, "bf16", is_float=True, tier=1),
    "Q4_0": GGMLQuantSpec("Q4_0", 2, 32, 18, "q4_0", tier=1),
    "Q5_0": GGMLQuantSpec("Q5_0", 6, 32, 22, "q5_0", tier=1),
    "Q8_0": GGMLQuantSpec("Q8_0", 8, 32, 34, "q8_0", tier=1),
    "Q2_K": GGMLQuantSpec("Q2_K", 10, 256, 84, "q2_k", is_kquant=True, tier=1),
    "Q3_K": GGMLQuantSpec("Q3_K", 11, 256, 110, "q3_k", is_kquant=True, tier=1),
    "Q4_K": GGMLQuantSpec("Q4_K", 12, 256, 144, "q4_k", is_kquant=True, tier=1),
    "Q5_K": GGMLQuantSpec("Q5_K", 13, 256, 176, "q5_k", is_kquant=True, tier=1),
    "Q6_K": GGMLQuantSpec("Q6_K", 14, 256, 210, "q6_k", is_kquant=True, tier=1),
    # Tier 2: I-quants (supported natively via ggml C backend and llama-quantize)
    "IQ2_XXS": GGMLQuantSpec("IQ2_XXS", 16, 256, 66, "iq2_xxs", is_iquant=True, tier=2),
    "IQ2_XS": GGMLQuantSpec("IQ2_XS", 17, 256, 74, "iq2_xs", is_iquant=True, tier=2),
    "IQ3_XXS": GGMLQuantSpec("IQ3_XXS", 18, 256, 98, "iq3_xxs", is_iquant=True, tier=2),
    "IQ3_S": GGMLQuantSpec("IQ3_S", 21, 256, 110, "iq3_s", is_iquant=True, tier=2),
    "IQ4_NL": GGMLQuantSpec("IQ4_NL", 20, 32, 18, "iq4_nl", is_iquant=True, tier=2),
    "IQ4_XS": GGMLQuantSpec("IQ4_XS", 23, 256, 136, "iq4_xs", is_iquant=True, tier=2),
}

TIER1_QTYPES: Tuple[str, ...] = (
    "Q2_K",
    "Q3_K",
    "Q4_0",
    "Q4_K",
    "Q5_0",
    "Q5_K",
    "Q6_K",
    "Q8_0",
    "F16",
)

DEFAULT_LINEAR_QTYPES: Tuple[str, ...] = (
    "Q2_K",
    "Q3_K",
    "Q4_0",
    "Q4_K",
    "Q5_0",
    "Q5_K",
    "Q6_K",
    "Q8_0",
)

DEFAULT_EMBED_QTYPES: Tuple[str, ...] = (
    "Q4_K",
    "Q5_K",
    "Q6_K",
    "Q8_0",
)


def normalize_qtype(name: str) -> str:
    """Normalize a ggml type name (e.g. ``'q4_k'`` -> ``'Q4_K'``)."""
    key = name.strip().upper()
    if key not in QUANT_SPECS:
        raise ValueError(
            f"Unsupported ggml quantization type {name!r}. "
            f"Known types: {sorted(QUANT_SPECS.keys())}"
        )
    return key


def get_quant_spec(name: str) -> GGMLQuantSpec:
    """Look up a ``GGMLQuantSpec`` by case-insensitive name."""
    return QUANT_SPECS[normalize_qtype(name)]


def filter_legal_qtypes(
    shape: Sequence[int],
    candidates: Iterable[str],
    fallback: str = "F16",
) -> List[str]:
    """Filter candidate ggml types to those legally aligned with ``shape``."""
    legal: List[str] = []
    for raw in candidates:
        spec = get_quant_spec(raw)
        if spec.supports_shape(shape) and spec.name not in legal:
            legal.append(spec.name)
    if not legal:
        fb = get_quant_spec(fallback)
        if not fb.supports_shape(shape):
            raise ValueError(
                f"Neither candidates nor fallback {fallback!r} support shape {tuple(shape)}"
            )
        legal.append(fb.name)
    return legal


def sort_qtypes_by_bpw(qtypes: Iterable[str]) -> List[str]:
    """Return normalized qtypes ordered from lowest to highest BPW."""
    return sorted(
        {normalize_qtype(q) for q in qtypes},
        key=lambda q: (QUANT_SPECS[q].bpw, QUANT_SPECS[q].ggml_type_id),
    )
