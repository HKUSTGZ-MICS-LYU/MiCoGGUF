"""Hardware latency proxy for GGUF mixed-precision models.

Combines:
1. Exact lookup table (LUT) for profiled ``(n_out, n_in, batch_tokens, qtype)``
   tuples (zero extrapolation error on a known model family like Qwen3-0.6B).
2. Parametric ``LogXGBRegressor`` from MiCo-python's ``MiCoProxy`` for unseen
   shapes / cross-model generalization.
3. Optional non-matmul overhead calibration (Attention, KV cache, RMSNorm, RoPE)
   anchored to a single whole-model ``llama-bench`` measurement.
"""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

_EXT_DIR = Path(__file__).resolve().parents[2]
_REPO_ROOT = _EXT_DIR.parent if _EXT_DIR.name == "ext" else _EXT_DIR
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ..qtypes import get_quant_spec, normalize_qtype
from ..tensor_map import GGUFModelMap, TRANSFORMER_LINEAR_ROLES


@dataclass(frozen=True)
class OpLatencyRecord:
    """Single ``MUL_MAT`` operator latency observation."""

    backend: str
    qtype: str
    n_out: int
    n_in: int
    batch_tokens: int
    latency_us: float


def _op_feature_vector(n_out: int, n_in: int, batch_tokens: int, qtype: str) -> List[float]:
    spec = get_quant_spec(qtype)
    nbytes = float(spec.nbytes((n_out, n_in)))
    macs = float(n_out) * float(n_in) * float(batch_tokens)
    bpw, block_size, is_k, is_i = spec.physical_features()
    return [
        float(n_out),
        float(n_in),
        float(batch_tokens),
        bpw,
        block_size,
        is_k,
        is_i,
        nbytes,
        macs,
    ]


class GGUFLatencyProxy:
    """Predict per-layer and whole-model prefill/decode latency for a GGUF scheme."""

    def __init__(
        self,
        backend: str = "CUDA0",
        records: Optional[Iterable[OpLatencyRecord]] = None,
        overhead_us_by_batch: Optional[Dict[int, float]] = None,
    ):
        self.backend = backend
        self.lut: Dict[Tuple[int, int, int, str], float] = {}
        self.overhead_us_by_batch: Dict[int, float] = dict(overhead_us_by_batch or {})
        self.scale_by_batch: Dict[int, float] = {}
        self._records: List[OpLatencyRecord] = []
        self._regressor = None

        if records is not None:
            self.add_records(records)

    def add_records(self, records: Iterable[OpLatencyRecord]) -> None:
        for rec in records:
            if rec.backend != self.backend:
                continue
            q = normalize_qtype(rec.qtype)
            norm_rec = OpLatencyRecord(
                backend=rec.backend,
                qtype=q,
                n_out=int(rec.n_out),
                n_in=int(rec.n_in),
                batch_tokens=int(rec.batch_tokens),
                latency_us=float(rec.latency_us),
            )
            self._records.append(norm_rec)
            key = (norm_rec.n_out, norm_rec.n_in, norm_rec.batch_tokens, q)
            self.lut[key] = norm_rec.latency_us
        self._regressor = None

    def fit_parametric(self) -> None:
        """Fit a ``LogXGBRegressor`` from MiCoProxy over collected records."""
        if len(self._records) < 4:
            return
        from MiCoProxy import LogXGBRegressor

        X = np.array(
            [
                _op_feature_vector(r.n_out, r.n_in, r.batch_tokens, r.qtype)
                for r in self._records
            ],
            dtype=np.float64,
        )
        y = np.array([r.latency_us for r in self._records], dtype=np.float64)
        reg = LogXGBRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.08,
            random_state=42,
        )
        reg.fit(X, y)
        self._regressor = reg

    def predict_op_us(
        self,
        n_out: int,
        n_in: int,
        qtype: str,
        batch_tokens: int = 1,
    ) -> float:
        """Predict latency (microseconds) for one ``MUL_MAT`` op."""
        q = normalize_qtype(qtype)
        key = (int(n_out), int(n_in), int(batch_tokens), q)
        if key in self.lut:
            return self.lut[key]

        if self._regressor is None and len(self._records) >= 4:
            self.fit_parametric()
        if self._regressor is not None:
            feat = np.array(
                [_op_feature_vector(n_out, n_in, batch_tokens, q)],
                dtype=np.float64,
            )
            return max(0.0, float(self._regressor.predict(feat)[0]))

        raise KeyError(
            f"No LUT entry for {key} and not enough records ({len(self._records)}) "
            f"to fit parametric regressor."
        )

    def predict_model_us(
        self,
        model_map: GGUFModelMap,
        scheme: Sequence[str],
        batch_tokens: int = 1,
        include_lm_head: bool = True,
    ) -> float:
        """Predict total forward-pass latency (microseconds) for a GGUF scheme."""
        if len(scheme) != model_map.n_searchable:
            raise ValueError(
                f"Expected scheme length {model_map.n_searchable}, got {len(scheme)}"
            )
        matmul_us = 0.0
        for tensor, qtype in zip(model_map.searchable, scheme):
            if tensor.role in TRANSFORMER_LINEAR_ROLES:
                matmul_us += self.predict_op_us(
                    tensor.out_features, tensor.in_features, qtype, batch_tokens
                )
            elif include_lm_head and (tensor.role == "output" or tensor.is_tied_embedding):
                # Standard llama.cpp inference (incl. llama-bench pp/tg) computes
                # LM head logits only for the last token (batch=1), not all prompt tokens.
                matmul_us += self.predict_op_us(
                    tensor.out_features, tensor.in_features, qtype, 1
                )
        scale = float(self.scale_by_batch.get(batch_tokens, 1.0))
        overhead = float(self.overhead_us_by_batch.get(batch_tokens, 0.0))
        return scale * matmul_us + overhead

    def predict_model_ms(
        self,
        model_map: GGUFModelMap,
        scheme: Sequence[str],
        batch_tokens: int = 1,
        include_lm_head: bool = True,
    ) -> float:
        return self.predict_model_us(
            model_map, scheme, batch_tokens=batch_tokens, include_lm_head=include_lm_head
        ) / 1000.0

    def calibrate_overhead(
        self,
        model_map: GGUFModelMap,
        anchor_scheme: Sequence[str],
        measured_total_us: float,
        batch_tokens: int = 1,
        include_lm_head: bool = True,
    ) -> float:
        """Calibrate fixed non-matmul overhead (attention, norms, RoPE) from one measurement."""
        self.scale_by_batch[batch_tokens] = 1.0
        self.overhead_us_by_batch[batch_tokens] = 0.0
        matmul_us = self.predict_model_us(
            model_map, anchor_scheme, batch_tokens=batch_tokens, include_lm_head=include_lm_head
        )
        overhead = max(0.0, float(measured_total_us) - matmul_us)
        self.overhead_us_by_batch[batch_tokens] = overhead
        return overhead

    def calibrate_affine(
        self,
        model_map: GGUFModelMap,
        anchor_schemes: Sequence[Sequence[str]],
        measured_total_us: Sequence[float],
        batch_tokens: int = 1,
        include_lm_head: bool = True,
    ) -> Tuple[float, float]:
        """Fit ``total_us ≈ scale * sum_lut_us + overhead_us`` from >=2 anchor measurements."""
        if len(anchor_schemes) < 2 or len(anchor_schemes) != len(measured_total_us):
            raise ValueError("calibrate_affine requires >= 2 matching (scheme, measured_us) pairs")
        self.scale_by_batch[batch_tokens] = 1.0
        self.overhead_us_by_batch[batch_tokens] = 0.0
        x = np.array(
            [
                self.predict_model_us(
                    model_map, s, batch_tokens=batch_tokens, include_lm_head=include_lm_head
                )
                for s in anchor_schemes
            ],
            dtype=np.float64,
        )
        y = np.array(measured_total_us, dtype=np.float64)
        scale, overhead = np.polyfit(x, y, 1)
        self.scale_by_batch[batch_tokens] = float(scale)
        self.overhead_us_by_batch[batch_tokens] = float(overhead)
        return float(scale), float(overhead)

    def save_csv(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["backend", "qtype", "n_out", "n_in", "batch_tokens", "latency_us"])
            for r in self._records:
                writer.writerow([r.backend, r.qtype, r.n_out, r.n_in, r.batch_tokens, f"{r.latency_us:.4f}"])

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        backend: str = "CUDA0",
        overhead_us_by_batch: Optional[Dict[int, float]] = None,
    ) -> "GGUFLatencyProxy":
        records: List[OpLatencyRecord] = []
        with Path(path).open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                records.append(
                    OpLatencyRecord(
                        backend=row["backend"],
                        qtype=row["qtype"],
                        n_out=int(row["n_out"]),
                        n_in=int(row["n_in"]),
                        batch_tokens=int(row["batch_tokens"]),
                        latency_us=float(row["latency_us"]),
                    )
                )
        return cls(backend=backend, records=records, overhead_us_by_batch=overhead_us_by_batch)
