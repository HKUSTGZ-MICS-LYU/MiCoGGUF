"""GGUF weight fake-quantization with dual backends:

1. ``backend="torch"``: Vectorized PyTorch (GPU/CPU) block quantization matching
   ``ggml`` super-block/sub-block structures for all Tier 1 types
   (``F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q5_0, Q4_K, Q4_0, Q3_K, Q2_K``).
   Requires no external binaries.
2. ``backend="ggml"``: Bit-exact ``ctypes`` bridge to ``libggml-base.so``
   (``ggml_quantize_chunk`` + ``ggml_type_traits.to_float``), supporting every
   ``ggml_type`` including Tier 2 ``IQ*`` codebooks and ``imatrix`` weighting.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from .qtypes import get_quant_spec, normalize_qtype


# =========================================================================
# PyTorch vectorized fake-quant (Tier 1)
# =========================================================================


def _round_half_away(x: torch.Tensor) -> torch.Tensor:
    """Match ggml's ``nearest_int(fval) = (int)(fval + 12582912.f) - 12582912`` closely."""
    return torch.round(x)


def _fp16_roundtrip(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float16).to(torch.float32)


def _signed_absmax(x: torch.Tensor, dim: int = -1, keepdim: bool = True) -> torch.Tensor:
    """Return the element with largest absolute value, preserving its sign."""
    idx = x.abs().argmax(dim=dim, keepdim=True)
    val = torch.gather(x, dim, idx)
    if not keepdim:
        val = val.squeeze(dim)
    return val


def _fq_q8_0(x: torch.Tensor) -> torch.Tensor:
    # block=32, symmetric signed [-127, 127], fp16 scale
    blocks = x.reshape(-1, 32)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    d = _fp16_roundtrip(amax / 127.0)
    inv_d = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
    q = _round_half_away(blocks * inv_d).clamp(-127.0, 127.0)
    return (q * d).reshape_as(x)


def _fq_q4_0(x: torch.Tensor) -> torch.Tensor:
    # block=32, signed [-8, 7] via signed absmax / -8, fp16 scale
    blocks = x.reshape(-1, 32)
    smax = _signed_absmax(blocks, dim=-1, keepdim=True)
    d = _fp16_roundtrip(smax / -8.0)
    inv_d = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
    q = torch.trunc(blocks * inv_d + 8.5).clamp(0.0, 15.0) - 8.0
    return (q * d).reshape_as(x)


def _fq_q5_0(x: torch.Tensor) -> torch.Tensor:
    # block=32, signed [-16, 15] via signed absmax / -16, fp16 scale
    blocks = x.reshape(-1, 32)
    smax = _signed_absmax(blocks, dim=-1, keepdim=True)
    d = _fp16_roundtrip(smax / -16.0)
    inv_d = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
    q = _round_half_away(blocks * inv_d + 16.0).clamp(0.0, 31.0) - 16.0
    return (q * d).reshape_as(x)


def _solve_symmetric_subblock_scale(
    sub: torch.Tensor,
    qmax: int,
    qmin: int,
    n_refine: int = 1,
) -> torch.Tensor:
    """Vectorized approximation of ggml ``make_qx_quants`` / ``make_q3_quants``.

    Computes initial signed absmax scale then refines with L2-optimal scale
    ``sum(x * q) / sum(q * q)`` over each sub-block.
    """
    smax = _signed_absmax(sub, dim=-1, keepdim=True)
    scale = smax / float(-qmax)
    for _ in range(n_refine):
        inv = torch.where(scale != 0, 1.0 / scale, torch.zeros_like(scale))
        q = _round_half_away(sub * inv).clamp(float(qmin), float(qmax))
        qq = (q * q).sum(dim=-1, keepdim=True)
        xq = (sub * q).sum(dim=-1, keepdim=True)
        scale = torch.where(qq > 0, xq / qq, scale)
    return scale


def _solve_asymmetric_subblock(
    sub: torch.Tensor,
    nmax: int,
    weight_mode: str = "rms",
    n_refine: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vectorized approximation of ggml ``make_qkx2_quants``.

    Returns ``(scales, mins)`` with ``scales >= 0``, ``mins >= 0`` such that
    ``x ≈ scales * q - mins`` with ``q in [0, nmax]``.
    """
    if weight_mode == "rms":
        av_x = torch.sqrt((sub * sub).mean(dim=-1, keepdim=True))
        w = av_x + sub.abs()
    else:
        w = sub.abs().clamp_min(1e-8)

    xmin = sub.amin(dim=-1, keepdim=True).clamp_max(0.0)
    xmax = sub.amax(dim=-1, keepdim=True)
    span = xmax - xmin
    scale = torch.where(span > 0, span / float(nmax), torch.zeros_like(span))
    mins = -xmin

    sum_w = w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    sum_wx = (w * sub).sum(dim=-1, keepdim=True)

    for _ in range(n_refine):
        inv = torch.where(scale > 0, 1.0 / scale, torch.zeros_like(scale))
        q = _round_half_away((sub + mins) * inv).clamp(0.0, float(nmax))
        sum_wq = (w * q).sum(dim=-1, keepdim=True)
        sum_wq2 = (w * q * q).sum(dim=-1, keepdim=True)
        sum_wxq = (w * sub * q).sum(dim=-1, keepdim=True)
        # Weighted least squares for x ≈ s * q - m
        denom = sum_w * sum_wq2 - sum_wq * sum_wq
        valid = denom > 1e-12
        s_new = torch.where(valid, (sum_w * sum_wxq - sum_wx * sum_wq) / denom.clamp_min(1e-12), scale)
        m_new = torch.where(valid, (s_new * sum_wq - sum_wx) / sum_w, mins)
        # Keep non-negative scale and min (ggml stores unsigned scales & mins)
        keep = valid & (s_new > 0) & (m_new >= 0)
        scale = torch.where(keep, s_new, scale)
        mins = torch.where(keep, m_new, mins)

    return scale.clamp_min(0.0), mins.clamp_min(0.0)


def _fq_k_symmetric(
    x: torch.Tensor,
    sub_size: int,
    qmin: int,
    qmax: int,
    scale_qmax: int,
    scale_qmin: int,
) -> torch.Tensor:
    """Symmetric K-quant (Q6_K, Q3_K): super-block 256 -> sub-blocks of ``sub_size``."""
    n_sub = 256 // sub_size
    sb = x.reshape(-1, n_sub, sub_size)
    # Initial sub-block scales [nb, n_sub, 1]
    sub_scales = _solve_symmetric_subblock_scale(sb, qmax=-qmin, qmin=qmin, n_refine=1)
    # Super-block signed max scale [nb, 1, 1]
    max_scale = _signed_absmax(sub_scales, dim=1, keepdim=True)
    nonzero = max_scale.abs() > 1e-15
    iscale = torch.where(nonzero, float(scale_qmin) / max_scale, torch.zeros_like(max_scale))
    d = _fp16_roundtrip(torch.where(nonzero, 1.0 / iscale, torch.zeros_like(iscale)))
    ls = _round_half_away(iscale * sub_scales).clamp(float(scale_qmin), float(scale_qmax))
    d_sub = d * ls
    inv_d = torch.where(d_sub != 0, 1.0 / d_sub, torch.zeros_like(d_sub))
    q = _round_half_away(sb * inv_d).clamp(float(qmin), float(qmax))
    return (q * d_sub).reshape_as(x)


def _fq_k_asymmetric(
    x: torch.Tensor,
    sub_size: int,
    qmax: int,
    scale_bits: int,
    weight_mode: str = "rms",
) -> torch.Tensor:
    """Asymmetric K-quant (Q4_K, Q5_K, Q2_K): super-block 256 with double-quantized scale/min."""
    n_sub = 256 // sub_size
    s_qmax = float((1 << scale_bits) - 1)
    sb = x.reshape(-1, n_sub, sub_size)
    sub_scales, sub_mins = _solve_asymmetric_subblock(sb, nmax=qmax, weight_mode=weight_mode)

    max_scale = sub_scales.amax(dim=1, keepdim=True)
    max_min = sub_mins.amax(dim=1, keepdim=True)

    inv_s = torch.where(max_scale > 0, s_qmax / max_scale, torch.zeros_like(max_scale))
    inv_m = torch.where(max_min > 0, s_qmax / max_min, torch.zeros_like(max_min))

    ls = _round_half_away(inv_s * sub_scales).clamp(0.0, s_qmax)
    lm = _round_half_away(inv_m * sub_mins).clamp(0.0, s_qmax)

    d = _fp16_roundtrip(max_scale / s_qmax)
    dmin = _fp16_roundtrip(max_min / s_qmax)

    d_sub = d * ls
    dm_sub = dmin * lm
    inv_d = torch.where(d_sub > 0, 1.0 / d_sub, torch.zeros_like(d_sub))
    q = _round_half_away((sb + dm_sub) * inv_d).clamp(0.0, float(qmax))
    out = torch.where(d_sub > 0, q * d_sub - dm_sub, -dm_sub)
    return out.reshape_as(x)


def _fq_q6_k(x: torch.Tensor) -> torch.Tensor:
    return _fq_k_symmetric(x, sub_size=16, qmin=-32, qmax=31, scale_qmax=127, scale_qmin=-128)


def _fq_q3_k(x: torch.Tensor) -> torch.Tensor:
    return _fq_k_symmetric(x, sub_size=16, qmin=-4, qmax=3, scale_qmax=31, scale_qmin=-32)


def _fq_q5_k(x: torch.Tensor) -> torch.Tensor:
    return _fq_k_asymmetric(x, sub_size=32, qmax=31, scale_bits=6, weight_mode="rms")


def _fq_q4_k(x: torch.Tensor) -> torch.Tensor:
    return _fq_k_asymmetric(x, sub_size=32, qmax=15, scale_bits=6, weight_mode="rms")


def _fq_q2_k(x: torch.Tensor) -> torch.Tensor:
    return _fq_k_asymmetric(x, sub_size=16, qmax=3, scale_bits=4, weight_mode="abs")


_TORCH_FQ_DISPATCH = {
    "Q8_0": _fq_q8_0,
    "Q4_0": _fq_q4_0,
    "Q5_0": _fq_q5_0,
    "Q6_K": _fq_q6_k,
    "Q5_K": _fq_q5_k,
    "Q4_K": _fq_q4_k,
    "Q3_K": _fq_q3_k,
    "Q2_K": _fq_q2_k,
}


# =========================================================================
# Bit-exact libggml-base.so ctypes bridge
# =========================================================================


_GGML_TO_FLOAT_FN = ctypes.CFUNCTYPE(
    None, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64
)
_GGML_FROM_FLOAT_FN = ctypes.CFUNCTYPE(
    None, ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_int64
)


class _GGMLTypeTraits(ctypes.Structure):
    _fields_ = [
        ("type_name", ctypes.c_char_p),
        ("blck_size", ctypes.c_int64),
        ("blck_size_interleave", ctypes.c_int64),
        ("type_size", ctypes.c_size_t),
        ("is_quantized", ctypes.c_bool),
        ("to_float", _GGML_TO_FLOAT_FN),
        ("from_float_ref", _GGML_FROM_FLOAT_FN),
    ]


class _GGMLBridge:
    """Thin ctypes wrapper around ``libggml-base.so`` quantize/dequantize API."""

    def __init__(self, lib_path: str):
        self.lib_path = lib_path
        self.lib = ctypes.CDLL(lib_path)

        self.lib.ggml_quantize_chunk.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
        self.lib.ggml_quantize_chunk.restype = ctypes.c_size_t

        self.lib.ggml_get_type_traits.argtypes = [ctypes.c_int]
        self.lib.ggml_get_type_traits.restype = ctypes.POINTER(_GGMLTypeTraits)

    def quantize_raw(
        self,
        weight_f32_np: np.ndarray,
        qtype: str,
        imatrix_np: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Run exact ``ggml_quantize_chunk`` and return raw quantized ``uint8`` bytes."""
        spec = get_quant_spec(qtype)
        arr = np.ascontiguousarray(weight_f32_np, dtype=np.float32)
        orig_shape = arr.shape
        n_per_row = int(orig_shape[-1])
        nrows = int(arr.size // n_per_row)

        expected_bytes = spec.nbytes(orig_shape)
        dst = np.empty(expected_bytes, dtype=np.uint8)

        im_ptr = None
        if imatrix_np is not None:
            im_arr = np.ascontiguousarray(imatrix_np, dtype=np.float32)
            if im_arr.size != n_per_row:
                raise ValueError(
                    f"imatrix length {im_arr.size} does not match n_per_row={n_per_row}"
                )
            im_ptr = im_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        written = int(
            self.lib.ggml_quantize_chunk(
                spec.ggml_type_id,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                dst.ctypes.data_as(ctypes.c_void_p),
                0,
                nrows,
                n_per_row,
                im_ptr,
            )
        )
        if written != expected_bytes:
            raise RuntimeError(
                f"ggml_quantize_chunk({spec.name}) wrote {written} bytes, "
                f"expected {expected_bytes}"
            )
        return dst

    def quantize_and_dequantize(
        self,
        weight_f32_np: np.ndarray,
        qtype: str,
        imatrix_np: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, int]:
        """Run exact ``ggml_quantize_chunk`` + ``to_float`` on a contiguous float32 array."""
        spec = get_quant_spec(qtype)
        arr = np.ascontiguousarray(weight_f32_np, dtype=np.float32)
        orig_shape = arr.shape
        dst = self.quantize_raw(arr, qtype, imatrix_np=imatrix_np)

        traits_ptr = self.lib.ggml_get_type_traits(spec.ggml_type_id)
        if not traits_ptr:
            raise RuntimeError(f"ggml_get_type_traits returned NULL for {spec.name}")
        to_float = traits_ptr.contents.to_float
        out = np.empty(arr.size, dtype=np.float32)
        to_float(
            dst.ctypes.data_as(ctypes.c_void_p),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            arr.size,
        )
        return out.reshape(orig_shape), int(dst.nbytes)


_CACHED_BRIDGES: Dict[str, _GGMLBridge] = {}


def find_ggml_library(explicit_path: Optional[str] = None) -> Optional[str]:
    """Locate ``libggml-base.so`` from explicit path, ``LLAMA_CPP_DIR``, or common paths."""
    candidates = []
    if explicit_path:
        p = Path(explicit_path)
        if p.is_file():
            return str(p)
        candidates.extend([p / "libggml-base.so", p / "bin" / "libggml-base.so"])

    env_dir = os.environ.get("LLAMA_CPP_DIR")
    if env_dir:
        base = Path(env_dir)
        candidates.extend(
            [
                base / "build-cuda" / "bin" / "libggml-base.so",
                base / "build" / "bin" / "libggml-base.so",
                base / "bin" / "libggml-base.so",
            ]
        )

    # Local convenience fallback
    home_llama = Path.home() / "private" / "llama.cpp"
    candidates.extend(
        [
            home_llama / "build-cuda" / "bin" / "libggml-base.so",
            home_llama / "build" / "bin" / "libggml-base.so",
        ]
    )

    for c in candidates:
        if c.is_file():
            return str(c)
    return None


def _get_ggml_bridge(ggml_lib_path: Optional[str] = None) -> _GGMLBridge:
    resolved = find_ggml_library(ggml_lib_path)
    if resolved is None:
        raise FileNotFoundError(
            "Could not locate libggml-base.so. Set LLAMA_CPP_DIR or pass ggml_lib_path."
        )
    if resolved not in _CACHED_BRIDGES:
        _CACHED_BRIDGES[resolved] = _GGMLBridge(resolved)
    return _CACHED_BRIDGES[resolved]


# =========================================================================
# Public API
# =========================================================================


@torch.no_grad()
def fake_quantize(
    weight: torch.Tensor,
    qtype: str,
    *,
    backend: str = "torch",
    imatrix: Optional[torch.Tensor] = None,
    ggml_lib_path: Optional[str] = None,
) -> torch.Tensor:
    """Fake-quantize ``weight`` to ``qtype`` and return a tensor of the same shape/dtype/device.

    Args:
        weight: Input floating-point weight tensor whose last dimension is a
            multiple of the ``ggml_type`` block size.
        qtype: Case-insensitive ``ggml_type`` name (e.g. ``'Q4_K'``, ``'q6_k'``).
        backend: ``'torch'`` (fast GPU/CPU vectorized Tier 1), ``'ggml'``
            (bit-exact ``libggml-base.so`` C bridge), or ``'auto'`` (uses
            ``'ggml'`` when ``imatrix`` is given or for Tier 2 ``IQ*`` types,
            otherwise ``'torch'``).
        imatrix: Optional 1D activation-importance vector of length ``in_features``
            (used by ``backend='ggml'``).
        ggml_lib_path: Optional path to ``libggml-base.so`` or build directory.
    """
    norm = normalize_qtype(qtype)
    spec = get_quant_spec(norm)
    if not spec.supports_shape(weight.shape):
        raise ValueError(
            f"Weight shape {tuple(weight.shape)} not aligned to block_size={spec.block_size} "
            f"for {spec.name}"
        )

    orig_dtype = weight.dtype
    orig_device = weight.device

    if norm == "F32":
        return weight.to(torch.float32).to(orig_dtype)
    if norm == "F16":
        return weight.to(torch.float16).to(orig_dtype)
    if norm == "BF16":
        return weight.to(torch.bfloat16).to(orig_dtype)

    selected = backend
    if selected == "auto":
        if imatrix is not None or norm not in _TORCH_FQ_DISPATCH:
            selected = "ggml"
        else:
            selected = "torch"

    if selected == "torch":
        if norm not in _TORCH_FQ_DISPATCH:
            raise ValueError(
                f"backend='torch' does not support {norm}; use backend='ggml' or 'auto'."
            )
        w_f32 = weight.detach().to(torch.float32)
        dq = _TORCH_FQ_DISPATCH[norm](w_f32)
        return dq.to(dtype=orig_dtype, device=orig_device)

    if selected == "ggml":
        bridge = _get_ggml_bridge(ggml_lib_path)
        w_np = weight.detach().to(device="cpu", dtype=torch.float32).numpy()
        im_np = None
        if imatrix is not None:
            im_np = imatrix.detach().to(device="cpu", dtype=torch.float32).numpy()
        dq_np, _ = bridge.quantize_and_dequantize(w_np, norm, imatrix_np=im_np)
        return torch.from_numpy(dq_np).to(device=orig_device, dtype=orig_dtype)

    raise ValueError(f"Unknown backend {backend!r}; expected 'torch', 'ggml', or 'auto'.")


class GGUFWeightCache:
    """LRU/in-memory cache of ``(tensor_name, qtype) -> dequantized weight``.

    Because PTQ search evaluates many combinations over static base weights,
    caching each quantized tensor once avoids redundant quantization across
    search iterations.
    """

    def __init__(
        self,
        *,
        backend: str = "torch",
        storage_device: str = "cpu",
        storage_dtype: torch.dtype = torch.float16,
        ggml_lib_path: Optional[str] = None,
    ):
        self.backend = backend
        self.storage_device = torch.device(storage_device)
        self.storage_dtype = storage_dtype
        self.ggml_lib_path = ggml_lib_path
        self._cache: Dict[Tuple[str, str], torch.Tensor] = {}

    def get(
        self,
        name: str,
        base_weight: torch.Tensor,
        qtype: str,
        *,
        imatrix: Optional[torch.Tensor] = None,
        target_device: Optional[torch.device] = None,
        target_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        norm = normalize_qtype(qtype)
        key = (name, norm)
        cached = self._cache.get(key)
        if cached is None:
            dq = fake_quantize(
                base_weight,
                norm,
                backend=self.backend,
                imatrix=imatrix,
                ggml_lib_path=self.ggml_lib_path,
            )
            cached = dq.to(device=self.storage_device, dtype=self.storage_dtype).contiguous()
            self._cache[key] = cached

        dev = target_device if target_device is not None else base_weight.device
        dt = target_dtype if target_dtype is not None else base_weight.dtype
        return cached.to(device=dev, dtype=dt, non_blocking=True)

    def clear(self) -> None:
        self._cache.clear()

    def __len__(self) -> int:
        return len(self._cache)
