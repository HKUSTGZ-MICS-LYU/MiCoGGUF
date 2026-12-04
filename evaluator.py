"""Fast in-memory evaluator for GGUF mixed-precision quantization search.

Caches FP16 teacher top-K log-probabilities once on a calibration batch set so
each candidate GGUF configuration is scored in a single quantized forward pass
without exporting ``.gguf`` files to disk during search.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fake_quant import GGUFWeightCache
from .profiler.gguf_proxy import GGUFLatencyProxy
from .qtypes import normalize_qtype
from .tensor_map import GGUFModelMap


@dataclass
class _TeacherBatchCache:
    """Compact teacher distribution cache (top-K indices/probs + residual tail mass)."""

    input_ids: torch.Tensor
    topk_indices: torch.Tensor  # [B, T-1, K] int32/int64
    topk_probs: torch.Tensor    # [B, T-1, K] float16
    topk_log_probs: torch.Tensor  # [B, T-1, K] float16
    tail_prob: torch.Tensor     # [B, T-1] float16
    top1_ids: torch.Tensor      # [B, T-1] int64


class GGUFEval:
    """Evaluator compatible with ``GGUFSearcher`` / ``MiCoSearcher`` conventions.

    Objective metrics (higher is better):
      - ``neg_kl`` (default): ``-KL(P_fp || P_quant)`` using cached top-K + tail mass
      - ``top1_agreement``: fraction of next-token argmax matching FP teacher
      - ``neg_ppl``: negative perplexity on calibration batches

    Constraint metrics (lower is better):
      - ``size_bytes``: exact quantized GGUF weight payload size in bytes
      - ``bpw``: effective bits per weight across all model parameters
      - ``latency_tg``: predicted single-token decode latency (ms/tok)
      - ``latency_pp``: predicted prefill latency (ms) for ``pp_tokens``
      - ``latency_e2e``: ``pp_weight * latency_pp + tg_tokens * latency_tg``
    """

    def __init__(
        self,
        hf_model: nn.Module,
        model_map: GGUFModelMap,
        calib_batches: Sequence[torch.Tensor],
        *,
        latency_proxy: Optional[GGUFLatencyProxy] = None,
        pp_tokens: int = 512,
        tg_tokens: int = 128,
        fake_quant_backend: str = "torch",
        cache_device: str = "cpu",
        ggml_lib_path: Optional[str] = None,
        teacher_top_k: int = 128,
        device: Optional[str | torch.device] = None,
    ):
        # Unwrap MiCo's HuggingFaceModel if needed
        if (
            not hasattr(hf_model, "config")
            and hasattr(hf_model, "model")
            and hasattr(hf_model.model, "config")
        ):
            hf_model = hf_model.model

        self.model = hf_model
        self.model_map = model_map
        self.n_layers = model_map.n_searchable
        self.dim = model_map.n_searchable
        self.latency_proxy = latency_proxy
        self.pp_tokens = pp_tokens
        self.tg_tokens = tg_tokens
        self.teacher_top_k = teacher_top_k

        if device is None:
            first_param = next(self.model.parameters())
            self.device = first_param.device
        else:
            self.device = torch.device(device)
            self.model.to(self.device)
        self.model.eval()

        # If GGUF stores token_embd and output separately while HF ties them,
        # untie lm_head.weight so both can be quantized independently during search.
        has_separate_output = any(t.role == "output" for t in model_map.searchable)
        if (
            has_separate_output
            and hasattr(self.model, "lm_head")
            and hasattr(self.model, "model")
            and hasattr(self.model.model, "embed_tokens")
            and self.model.lm_head.weight is self.model.model.embed_tokens.weight
        ):
            self.model.lm_head.weight = nn.Parameter(
                self.model.model.embed_tokens.weight.detach().clone(),
                requires_grad=False,
            )

        self._param_by_name: Dict[str, nn.Parameter] = dict(
            self.model.named_parameters(remove_duplicate=False)
        )
        # Keep clean FP16/base shadow copy on CPU (or chosen cache_device)
        self._base_weights: Dict[str, torch.Tensor] = {}
        self._param_dtypes: Dict[str, torch.dtype] = {}
        for t in model_map.searchable:
            if t.hf_param_name not in self._param_by_name:
                raise KeyError(
                    f"Parameter {t.hf_param_name!r} (GGUF {t.gguf_name!r}) not found in model"
                )
            p = self._param_by_name[t.hf_param_name]
            self._param_dtypes[t.hf_param_name] = p.dtype
            self._base_weights[t.hf_param_name] = p.detach().to(
                device=cache_device, dtype=p.dtype
            ).clone()

        self.weight_cache = GGUFWeightCache(
            backend=fake_quant_backend,
            storage_device=cache_device,
            storage_dtype=torch.float16,
            ggml_lib_path=ggml_lib_path,
        )
        self._applied_scheme: Optional[List[str]] = None

        self.eval_target = "neg_kl"
        self.constr_type = "bpw"

        # Precompute FP teacher statistics once
        self._teacher_cache: List[_TeacherBatchCache] = []
        self.fp_ppl: float = self._build_teacher_cache(calib_batches)

    @torch.no_grad()
    def _build_teacher_cache(self, calib_batches: Sequence[torch.Tensor]) -> float:
        total_nll = 0.0
        total_tokens = 0
        for batch in calib_batches:
            ids = batch.to(self.device)
            if ids.ndim == 1:
                ids = ids.unsqueeze(0)
            out = self.model(input_ids=ids, use_cache=False)
            logits = out.logits[:, :-1, :].float()  # [B, T-1, V]
            targets = ids[:, 1:]

            nll = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                reduction="sum",
            )
            total_nll += float(nll.item())
            total_tokens += int(targets.numel())

            log_probs = F.log_softmax(logits, dim=-1)
            k = min(self.teacher_top_k, logits.size(-1))
            topk_lp, topk_idx = torch.topk(log_probs, k=k, dim=-1)
            topk_p = topk_lp.exp()
            tail_p = (1.0 - topk_p.sum(dim=-1)).clamp_min(1e-7)

            self._teacher_cache.append(
                _TeacherBatchCache(
                    input_ids=ids.cpu(),
                    topk_indices=topk_idx.to(torch.int32).cpu(),
                    topk_probs=topk_p.to(torch.float16).cpu(),
                    topk_log_probs=topk_lp.to(torch.float16).cpu(),
                    tail_prob=tail_p.to(torch.float16).cpu(),
                    top1_ids=topk_idx[..., 0].cpu(),
                )
            )
        return math.exp(total_nll / max(1, total_tokens))

    @torch.no_grad()
    def apply_scheme(self, scheme: Sequence[str]) -> None:
        """Apply a per-tensor ggml_type scheme in-place, updating only changed tensors."""
        norm_scheme = [normalize_qtype(q) for q in scheme]
        if len(norm_scheme) != self.model_map.n_searchable:
            raise ValueError(
                f"Expected scheme length {self.model_map.n_searchable}, got {len(norm_scheme)}"
            )

        for idx, (t, qtype) in enumerate(zip(self.model_map.searchable, norm_scheme)):
            if self._applied_scheme is not None and self._applied_scheme[idx] == qtype:
                continue
            p = self._param_by_name[t.hf_param_name]
            base_w = self._base_weights[t.hf_param_name]
            q_w = self.weight_cache.get(
                t.gguf_name,
                base_w.to(self.device) if self.weight_cache.backend == "torch" else base_w,
                qtype,
                target_device=self.device,
                target_dtype=self._param_dtypes[t.hf_param_name],
            )
            p.data.copy_(q_w)

        self._applied_scheme = norm_scheme

    @torch.no_grad()
    def restore_fp(self) -> None:
        """Restore original unquantized FP weights into the model."""
        for t in self.model_map.searchable:
            p = self._param_by_name[t.hf_param_name]
            p.data.copy_(self._base_weights[t.hf_param_name].to(self.device))
        self._applied_scheme = None

    def set_eval(self, target: str) -> None:
        valid = {"neg_kl", "top1_agreement", "neg_ppl"}
        if target not in valid:
            raise ValueError(f"Unsupported eval target {target!r}; choose from {sorted(valid)}")
        self.eval_target = target

    def set_constraint(self, constr: str) -> None:
        valid = {"size_bytes", "bpw", "latency_tg", "latency_pp", "latency_e2e"}
        if constr not in valid:
            raise ValueError(f"Unsupported constraint {constr!r}; choose from {sorted(valid)}")
        if constr.startswith("latency_") and self.latency_proxy is None:
            raise ValueError(f"Constraint {constr!r} requires a latency_proxy")
        self.constr_type = constr

    def constr(self, scheme: Sequence[str]) -> float:
        if self.constr_type == "size_bytes":
            return float(self.model_map.estimate_nbytes(scheme))
        if self.constr_type == "bpw":
            return float(self.model_map.estimate_bpw(scheme))
        if self.constr_type == "latency_tg":
            return float(self.latency_proxy.predict_model_ms(self.model_map, scheme, batch_tokens=1))
        if self.constr_type == "latency_pp":
            return float(
                self.latency_proxy.predict_model_ms(
                    self.model_map, scheme, batch_tokens=self.pp_tokens
                )
            )
        if self.constr_type == "latency_e2e":
            pp_ms = self.latency_proxy.predict_model_ms(
                self.model_map, scheme, batch_tokens=self.pp_tokens
            )
            tg_ms = self.latency_proxy.predict_model_ms(
                self.model_map, scheme, batch_tokens=1
            )
            return float(pp_ms + self.tg_tokens * tg_ms)
        raise ValueError(f"Unknown constraint {self.constr_type!r}")

    @torch.no_grad()
    def eval_metrics(self, scheme: Sequence[str]) -> Dict[str, float]:
        """Compute KL divergence, Top-1 teacher agreement, and PPL in a single pass."""
        self.apply_scheme(scheme)

        total_kl = 0.0
        total_top1 = 0
        total_nll = 0.0
        total_tokens = 0

        for tc in self._teacher_cache:
            ids = tc.input_ids.to(self.device)
            out = self.model(input_ids=ids, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            targets = ids[:, 1:]

            log_q = F.log_softmax(logits, dim=-1)

            # Top-K + residual tail KL(P || Q)
            idx = tc.topk_indices.to(device=self.device, dtype=torch.long)
            p_k = tc.topk_probs.to(device=self.device, dtype=torch.float32)
            lp_k = tc.topk_log_probs.to(device=self.device, dtype=torch.float32)
            p_tail = tc.tail_prob.to(device=self.device, dtype=torch.float32)

            lq_k = torch.gather(log_q, dim=-1, index=idx)
            q_tail = (1.0 - lq_k.exp().sum(dim=-1)).clamp_min(1e-7)
            kl_tok = (p_k * (lp_k - lq_k)).sum(dim=-1) + p_tail * (
                torch.log(p_tail) - torch.log(q_tail)
            )
            total_kl += float(kl_tok.clamp_min(0.0).sum().item())

            pred_top1 = logits.argmax(dim=-1)
            total_top1 += int((pred_top1 == tc.top1_ids.to(self.device)).sum().item())

            nll = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                reduction="sum",
            )
            total_nll += float(nll.item())
            total_tokens += int(targets.numel())

        avg_kl = total_kl / max(1, total_tokens)
        top1_acc = total_top1 / max(1, total_tokens)
        ppl = math.exp(total_nll / max(1, total_tokens))
        return {
            "kl": avg_kl,
            "neg_kl": -avg_kl,
            "top1_agreement": top1_acc,
            "ppl": ppl,
            "neg_ppl": -ppl,
        }

    def eval(self, scheme: Sequence[str]) -> float:
        metrics = self.eval_metrics(scheme)
        return float(metrics[self.eval_target])
