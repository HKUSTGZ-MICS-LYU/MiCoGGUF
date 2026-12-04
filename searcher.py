"""Hardware-aware mixed-precision GGUF searcher built on MiCoSearcher's surrogate design."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from .dim_transform import GGUFDimTransform, IdentityPerTensorTransform
from .evaluator import GGUFEval
from .qtypes import get_quant_spec, sort_qtypes_by_bpw


@dataclass
class SearchRecord:
    """Single evaluated candidate in the search trace."""

    iteration: int
    coarse_scheme: List[str]
    score: float
    constraint_value: float
    bpw: float
    feasible: bool


class GGUFSearcher:
    """Surrogate-assisted discrete optimizer for per-tensor/grouped ``ggml_type`` schemes.

    Follows MiCoSearcher's RF-UCB / XGBoost + near-constraint genetic sampling loop,
    extended for:
      1. Heterogeneous per-dimension ``choices_by_dim`` (handling 256/32 block alignment
         and separate embedding/LM-head candidate sets).
      2. Physical feature encoding of categorical ``ggml_type`` values (BPW, byte share,
         K-quant/I-quant indicators, and proxy op latencies) instead of raw enum IDs.
    """

    def __init__(
        self,
        evaluator: GGUFEval,
        *,
        dim_trans: Optional[GGUFDimTransform] = None,
        n_inits: int = 12,
        regressor: str = "rf",
        ucb: bool = True,
        ucb_beta: float = 0.5,
        roi: float = 0.08,
        max_roi: float = 0.25,
        num_samples: int = 1000,
        seed: int = 42,
    ):
        self.evaluator = evaluator
        self.dim_trans = (
            dim_trans if dim_trans is not None else IdentityPerTensorTransform(evaluator.model_map)
        )
        self.choices_by_dim: List[List[str]] = [
            sort_qtypes_by_bpw(c) for c in self.dim_trans.coarse_choices
        ]
        self.in_dim = self.dim_trans.in_dim
        self.n_inits = int(n_inits)
        self.regressor = regressor
        self.ucb = ucb
        self.ucb_beta = float(ucb_beta)
        self.roi_start = float(roi)
        self.max_roi = float(max_roi)
        self.num_samples = int(num_samples)
        self.seed = int(seed)
        self._rng = random.Random(self.seed)

        if regressor not in ("rf", "xgb"):
            raise ValueError(f"Unsupported regressor {regressor!r}; expected 'rf' or 'xgb'")

        # Precompute parameter share per coarse knob for physical feature encoding
        total_numel = max(1, evaluator.model_map.searchable_numel)
        self._knob_param_shares = np.zeros(self.in_dim, dtype=np.float64)
        self._knob_tensors: List[List[int]] = [[] for _ in range(self.in_dim)]
        for t_idx, c_idx in enumerate(self.dim_trans.tensor_to_coarse):
            self._knob_tensors[c_idx].append(t_idx)
            self._knob_param_shares[c_idx] += (
                evaluator.model_map.searchable[t_idx].numel / total_numel
            )

        self.history: List[SearchRecord] = []
        self.best_trace: List[float] = []
        self.constr_value: Optional[float] = None

    def expand(self, coarse_scheme: Sequence[str]) -> List[str]:
        return self.dim_trans(coarse_scheme)

    def constr(self, coarse_scheme: Sequence[str]) -> float:
        return float(self.evaluator.constr(self.expand(coarse_scheme)))

    def eval(self, coarse_scheme: Sequence[str]) -> float:
        return float(self.evaluator.eval(self.expand(coarse_scheme)))

    def _featurize_one(self, coarse_scheme: Sequence[str]) -> List[float]:
        feats: List[float] = []
        bpws = []
        proxy = self.evaluator.latency_proxy
        mmap = self.evaluator.model_map

        for c_idx, qname in enumerate(coarse_scheme):
            spec = get_quant_spec(qname)
            bpw, _, is_k, is_i = spec.physical_features()
            bpws.append(bpw)
            share = float(self._knob_param_shares[c_idx])
            feats.extend([bpw, bpw * share, is_k, is_i])
            if proxy is not None:
                tg_us = 0.0
                for t_idx in self._knob_tensors[c_idx]:
                    t = mmap.searchable[t_idx]
                    if t.role != "token_embd":
                        tg_us += proxy.predict_op_us(t.out_features, t.in_features, qname, 1)
                feats.append(tg_us / 1000.0)

        full = self.expand(coarse_scheme)
        feats.append(mmap.estimate_bpw(full))
        feats.append(float(min(bpws)))
        feats.append(float(np.mean(bpws)))
        if self.constr_value is not None:
            feats.append(self.constr(coarse_scheme) / max(self.constr_value, 1e-12))
        return feats

    def featurize(self, schemes: Sequence[Sequence[str]]) -> np.ndarray:
        return np.array([self._featurize_one(s) for s in schemes], dtype=np.float64)

    def _random_candidate(self) -> List[str]:
        return [self._rng.choice(choices) for choices in self.choices_by_dim]

    def _homogeneous_candidate(self, target_qtype: str) -> List[str]:
        target_bpw = get_quant_spec(target_qtype).bpw
        out = []
        for choices in self.choices_by_dim:
            if target_qtype in choices:
                out.append(target_qtype)
            else:
                # Pick closest legal qtype by BPW
                best = min(choices, key=lambda q: abs(get_quant_spec(q).bpw - target_bpw))
                out.append(best)
        return out

    def _project_to_feasible(
        self,
        candidate: List[str],
        constr_value: float,
        max_steps: int = 512,
    ) -> Optional[List[str]]:
        """Greedily switch random knobs to strictly lower-constraint choices until feasible.

        Handles non-monotonic hardware latency inversions (e.g. Q3_K or Q5_K slower
        than Q4_0/Q4_K on RTX 3080 CUDA) by scanning all legal choices for a knob
        rather than assuming constraint monotonicity in BPW order.
        """
        cand = list(candidate)
        cur = self.constr(cand)
        steps = 0
        while cur > constr_value and steps < max_steps:
            steps += 1
            indices = list(range(self.in_dim))
            self._rng.shuffle(indices)
            progressed = False
            for idx in indices:
                cur_q = cand[idx]
                better = []
                for q in self.choices_by_dim[idx]:
                    if q == cur_q:
                        continue
                    cand[idx] = q
                    c = self.constr(cand)
                    if c < cur - 1e-12:
                        better.append((q, c))
                cand[idx] = cur_q
                if better:
                    chosen_q, chosen_c = self._rng.choice(better)
                    cand[idx] = chosen_q
                    cur = chosen_c
                    progressed = True
                    break
            if not progressed:
                return None
        return cand if cur <= constr_value else None

    def _upgrade_toward_budget(
        self,
        candidate: List[str],
        constr_value: float,
        max_attempts: int = 64,
    ) -> List[str]:
        """Stochastically upgrade knobs while staying <= ``constr_value``."""
        cand = list(candidate)
        for _ in range(max_attempts):
            upgradable = [
                i
                for i, q in enumerate(cand)
                if self.choices_by_dim[i].index(q) + 1 < len(self.choices_by_dim[i])
            ]
            if not upgradable:
                break
            idx = self._rng.choice(upgradable)
            pos = self.choices_by_dim[idx].index(cand[idx])
            nxt = self.choices_by_dim[idx][pos + 1]
            old = cand[idx]
            cand[idx] = nxt
            if self.constr(cand) > constr_value:
                cand[idx] = old
        return cand

    def _initial_population(self, constr_value: Optional[float]) -> List[List[str]]:
        samples: List[List[str]] = []
        seen = set()

        def _add(s: Optional[List[str]]) -> None:
            if s is None:
                return
            t = tuple(s)
            if t not in seen:
                seen.add(t)
                samples.append(s)

        # Always seed with lowest and highest legal endpoints + homogeneous ladders
        low = [c[0] for c in self.choices_by_dim]
        high = [c[-1] for c in self.choices_by_dim]
        _add(low)
        for q in ("Q3_K", "Q4_0", "Q4_K", "Q5_K", "Q6_K", "Q8_0"):
            if len(samples) >= max(2, self.n_inits // 2):
                break
            cand = self._homogeneous_candidate(q)
            if constr_value is None or self.constr(cand) <= constr_value:
                _add(cand)
        if constr_value is None or self.constr(high) <= constr_value:
            _add(high)

        # Fill remainder with feasible near-boundary samples when constrained
        attempts = 0
        while len(samples) < self.n_inits and attempts < self.n_inits * 40:
            attempts += 1
            cand = self._random_candidate()
            if constr_value is not None:
                cand = self._project_to_feasible(cand, constr_value)
                if cand is not None:
                    cand = self._upgrade_toward_budget(cand, constr_value, max_attempts=self.in_dim)
            _add(cand)

        return samples[: self.n_inits]

    def _sample_near_constraint(
        self,
        n_samples: int,
        constr_value: Optional[float],
        roi: float,
    ) -> List[List[str]]:
        if constr_value is None:
            return [self._random_candidate() for _ in range(n_samples)]

        # Seed parents from top feasible history records
        feasible = [r for r in self.history if r.feasible]
        feasible.sort(key=lambda r: r.score, reverse=True)
        parents = [list(r.coarse_scheme) for r in feasible[: max(2, len(feasible) // 3)]]
        if not parents:
            low = [c[0] for c in self.choices_by_dim]
            parents = [self._upgrade_toward_budget(low, constr_value, max_attempts=self.in_dim)]

        roi_lb = constr_value * max(0.0, 1.0 - roi)
        pool: List[List[str]] = []
        seen = set()
        attempts = 0
        max_attempts = n_samples * 15

        while len(pool) < n_samples and attempts < max_attempts:
            attempts += 1
            if len(parents) >= 2 and self._rng.random() < 0.75:
                p1, p2 = self._rng.sample(parents, 2)
                cand = [
                    p2[i] if self._rng.random() < 0.35 else p1[i]
                    for i in range(self.in_dim)
                ]
            else:
                cand = list(self._rng.choice(parents))

            # Point mutations (1 to 3 knobs)
            n_mut = self._rng.randint(1, max(1, min(4, self.in_dim // 4 + 1)))
            for idx in self._rng.sample(range(self.in_dim), n_mut):
                cand[idx] = self._rng.choice(self.choices_by_dim[idx])

            cval = self.constr(cand)
            if cval > constr_value:
                cand = self._project_to_feasible(cand, constr_value, max_steps=self.in_dim * 2)
                if cand is None:
                    continue
                cval = self.constr(cand)
            if cval < roi_lb:
                cand = self._upgrade_toward_budget(cand, constr_value, max_attempts=self.in_dim)
                cval = self.constr(cand)

            if cval <= constr_value:
                key = tuple(cand)
                if key not in seen:
                    seen.add(key)
                    pool.append(cand)

        return pool

    def _predict_scores(
        self,
        train_schemes: Sequence[Sequence[str]],
        train_y: np.ndarray,
        cand_schemes: Sequence[Sequence[str]],
    ) -> np.ndarray:
        X_train = self.featurize(train_schemes)
        X_cand = self.featurize(cand_schemes)

        # For strictly negative loss-like targets (e.g. neg_kl where Q2_K can be -6.4
        # while good schemes lie in [-0.20, -0.06]), regress on -log(-y) so extreme
        # low-bit outliers do not blow up RF tree variance and drown out exploitation.
        if np.all(train_y < 0.0):
            y_fit = -np.log(np.maximum(-train_y, 1e-9))
        else:
            y_fit = train_y

        if self.regressor == "rf":
            model = RandomForestRegressor(
                n_estimators=100,
                max_features="sqrt",
                random_state=self.seed + len(train_schemes),
            )
            model.fit(X_train, y_fit)
            if self.ucb:
                tree_preds = np.stack([t.predict(X_cand) for t in model.estimators_], axis=0)
                mean = tree_preds.mean(axis=0)
                std = tree_preds.std(axis=0)
                return mean + self.ucb_beta * std
            return model.predict(X_cand)

        model = XGBRegressor(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.08,
            random_state=self.seed + len(train_schemes),
        )
        model.fit(X_train, y_fit)
        return model.predict(X_cand)

    def search(
        self,
        n_iter: int,
        target: str = "neg_kl",
        constr: Optional[str] = "bpw",
        constr_value: Optional[float] = None,
        seed_schemes: Optional[Sequence[Sequence[str]]] = None,
        verbose: bool = True,
    ) -> Tuple[List[str], float]:
        """Run surrogate-assisted mixed-precision GGUF search.

        Returns ``(best_full_per_tensor_scheme, best_score)``.
        """
        self.evaluator.set_eval(target)
        if constr is not None:
            self.evaluator.set_constraint(constr)
            self.constr_value = constr_value
        else:
            self.constr_value = None

        self.history = []
        self.best_trace = []
        evaluated_keys = set()

        best_coarse: Optional[List[str]] = None
        best_score: Optional[float] = None

        init_schemes: List[List[str]] = []
        if seed_schemes:
            for s in seed_schemes:
                s_list = list(s)
                if len(s_list) == self.in_dim and s_list not in init_schemes:
                    init_schemes.append(s_list)
        for s in self._initial_population(constr_value):
            if len(init_schemes) >= self.n_inits:
                break
            if s not in init_schemes:
                init_schemes.append(s)
        for idx, scheme in enumerate(init_schemes):
            cval = self.constr(scheme) if constr is not None else 0.0
            feasible = True if constr_value is None else (cval <= constr_value)
            score = self.eval(scheme)
            bpw = self.evaluator.model_map.estimate_bpw(self.expand(scheme))
            rec = SearchRecord(
                iteration=-len(init_schemes) + idx,
                coarse_scheme=list(scheme),
                score=score,
                constraint_value=cval,
                bpw=bpw,
                feasible=feasible,
            )
            self.history.append(rec)
            evaluated_keys.add(tuple(scheme))
            if feasible and (best_score is None or score > best_score):
                best_score = score
                best_coarse = list(scheme)
            if verbose:
                print(
                    f"[init {idx+1:2d}/{len(init_schemes)}] score={score:+.5f} "
                    f"constr={cval:.4f} bpw={bpw:.3f} feasible={feasible}"
                )

        if best_score is not None:
            self.best_trace.append(best_score)

        for it in range(n_iter):
            roi = self.roi_start + (self.max_roi - self.roi_start) * (it / max(1, n_iter))
            candidates = self._sample_near_constraint(self.num_samples, constr_value, roi)
            fresh = [c for c in candidates if tuple(c) not in evaluated_keys]
            if not fresh:
                fresh = candidates
            if not fresh:
                raise ValueError(
                    "Cannot find any feasible GGUF configuration under constraint "
                    f"{constr}={constr_value}."
                )

            train_schemes = [r.coarse_scheme for r in self.history]
            train_y = np.array([r.score for r in self.history], dtype=np.float64)
            pred_scores = self._predict_scores(train_schemes, train_y, fresh)
            best_idx = int(np.argmax(pred_scores))
            chosen = list(fresh[best_idx])

            cval = self.constr(chosen) if constr is not None else 0.0
            feasible = True if constr_value is None else (cval <= constr_value)
            score = self.eval(chosen)
            bpw = self.evaluator.model_map.estimate_bpw(self.expand(chosen))
            rec = SearchRecord(
                iteration=it,
                coarse_scheme=chosen,
                score=score,
                constraint_value=cval,
                bpw=bpw,
                feasible=feasible,
            )
            self.history.append(rec)
            evaluated_keys.add(tuple(chosen))

            if feasible and (best_score is None or score > best_score):
                best_score = score
                best_coarse = list(chosen)
            if best_score is not None:
                self.best_trace.append(best_score)

            if verbose:
                print(
                    f"[iter {it+1:3d}/{n_iter}] score={score:+.5f} (pred={pred_scores[best_idx]:+.5f}) "
                    f"best={best_score:+.5f} constr={cval:.4f} bpw={bpw:.3f}"
                )

        if best_coarse is None or best_score is None:
            raise ValueError(
                f"No feasible configuration found under {constr} <= {constr_value}"
            )
        return self.expand(best_coarse), best_score


def greedy_sensitivity_search(
    evaluator: GGUFEval,
    dim_trans: GGUFDimTransform,
    *,
    constr: str,
    constr_value: float,
    target: str = "neg_kl",
    verbose: bool = True,
) -> Tuple[List[str], float, Dict[str, float]]:
    """Single-knob sensitivity greedy baseline (analogous to imatrix-greedy allocation).

    Starts from the highest legal qtype per knob, measures the marginal quality drop
    per unit of constraint saved for stepping each knob down, and greedily downgrades
    the least-sensitive knobs until ``constr <= constr_value``.
    """
    evaluator.set_eval(target)
    evaluator.set_constraint(constr)

    choices_by_dim = [sort_qtypes_by_bpw(c) for c in dim_trans.coarse_choices]
    coarse = [c[-1] for c in choices_by_dim]
    base_score = evaluator.eval(dim_trans(coarse))

    # Measure single-knob sensitivity to stepping from max -> min qtype
    sensitivities: Dict[str, float] = {}
    for d in range(dim_trans.in_dim):
        if len(choices_by_dim[d]) <= 1:
            sensitivities[dim_trans.coarse_names[d]] = float("inf")
            continue
        probe = list(coarse)
        probe[d] = choices_by_dim[d][0]
        probe_score = evaluator.eval(dim_trans(probe))
        drop = max(1e-9, base_score - probe_score)
        sensitivities[dim_trans.coarse_names[d]] = drop
        if verbose:
            print(
                f"[greedy-sens {d+1:2d}/{dim_trans.in_dim}] {dim_trans.coarse_names[d]:18s} "
                f"drop={drop:.5f}"
            )

    # Greedily step to any legal choice that strictly reduces constraint with minimal
    # quality-drop-per-cost-saved (handles non-monotonic latency inversions).
    cur_constr = evaluator.constr(dim_trans(coarse))
    while cur_constr > constr_value:
        best_step = None
        best_ratio = float("inf")
        for d in range(dim_trans.in_dim):
            cur_q = coarse[d]
            cur_bpw = get_quant_spec(cur_q).bpw
            bpw_hi = get_quant_spec(choices_by_dim[d][-1]).bpw
            bpw_lo = get_quant_spec(choices_by_dim[d][0]).bpw
            for nxt in choices_by_dim[d]:
                if nxt == cur_q:
                    continue
                cand = list(coarse)
                cand[d] = nxt
                nxt_constr = evaluator.constr(dim_trans(cand))
                saved = cur_constr - nxt_constr
                if saved <= 1e-12:
                    continue
                bpw_drop = max(0.0, cur_bpw - get_quant_spec(nxt).bpw)
                frac = bpw_drop / max(1e-6, bpw_hi - bpw_lo)
                ratio = (sensitivities[dim_trans.coarse_names[d]] * frac) / saved
                if ratio < best_ratio:
                    best_ratio = ratio
                    best_step = (d, nxt, nxt_constr)
        if best_step is None:
            break
        d, nxt, nxt_constr = best_step
        coarse[d] = nxt
        cur_constr = nxt_constr

    full = dim_trans(coarse)
    final_score = evaluator.eval(full)
    return full, final_score, sensitivities
