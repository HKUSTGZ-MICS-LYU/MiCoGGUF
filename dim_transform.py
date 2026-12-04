"""Search-space dimensionality reduction transforms for GGUF mixed-precision search."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Sequence, Tuple

from .qtypes import sort_qtypes_by_bpw
from .tensor_map import GGUFModelMap, TRANSFORMER_LINEAR_ROLES


class GGUFDimTransform(ABC):
    """Maps a coarse discrete ggml_type vector to a full per-tensor GGUF scheme."""

    def __init__(self, model_map: GGUFModelMap):
        self.model_map = model_map
        self.out_dim = model_map.n_searchable
        self.coarse_names: List[str] = []
        self.coarse_choices: List[List[str]] = []
        self.tensor_to_coarse: List[int] = []

    @property
    def in_dim(self) -> int:
        return len(self.coarse_names)

    def _finalize_groups(
        self,
        coarse_names: List[str],
        tensor_to_coarse: List[int],
    ) -> None:
        if len(tensor_to_coarse) != self.out_dim:
            raise ValueError(
                f"tensor_to_coarse length {len(tensor_to_coarse)} != out_dim {self.out_dim}"
            )
        self.coarse_names = coarse_names
        self.tensor_to_coarse = tensor_to_coarse

        # Intersection of legal qtypes across all tensors controlled by each knob
        groups: Dict[int, List[set]] = {i: [] for i in range(len(coarse_names))}
        for t_idx, c_idx in enumerate(tensor_to_coarse):
            groups[c_idx].append(set(self.model_map.searchable[t_idx].legal_qtypes))

        self.coarse_choices = []
        for c_idx in range(len(coarse_names)):
            sets = groups[c_idx]
            if not sets:
                raise ValueError(f"Coarse knob {c_idx} ({coarse_names[c_idx]}) owns 0 tensors")
            common = set.intersection(*sets)
            if not common:
                raise ValueError(
                    f"Coarse knob {c_idx} ({coarse_names[c_idx]}) has empty legal qtype intersection"
                )
            self.coarse_choices.append(sort_qtypes_by_bpw(common))

    def __call__(self, coarse_scheme: Sequence[str]) -> List[str]:
        if len(coarse_scheme) != self.in_dim:
            raise ValueError(
                f"Expected coarse scheme length {self.in_dim}, got {len(coarse_scheme)}"
            )
        return [str(coarse_scheme[c_idx]) for c_idx in self.tensor_to_coarse]

    def summary(self) -> str:
        return (
            f"{self.__class__.__name__}(in_dim={self.in_dim} -> out_dim={self.out_dim})"
        )


class IdentityPerTensorTransform(GGUFDimTransform):
    """Full per-tensor search space (one knob per searchable GGUF tensor)."""

    def __init__(self, model_map: GGUFModelMap):
        super().__init__(model_map)
        names = [t.gguf_name for t in model_map.searchable]
        mapping = list(range(model_map.n_searchable))
        self._finalize_groups(names, mapping)


class BlockCoarseTransform(GGUFDimTransform):
    """One knob per transformer block plus separate knobs for token_embd and output."""

    def __init__(self, model_map: GGUFModelMap):
        super().__init__(model_map)
        name_to_idx: Dict[str, int] = {}
        names: List[str] = []
        mapping: List[int] = []

        for t in model_map.searchable:
            if t.layer_idx is not None:
                key = f"blk.{t.layer_idx}"
            else:
                key = t.role
            if key not in name_to_idx:
                name_to_idx[key] = len(names)
                names.append(key)
            mapping.append(name_to_idx[key])

        self._finalize_groups(names, mapping)


class RoleInBlockGroupTransform(GGUFDimTransform):
    """Split transformer blocks into ``n_groups`` depth stages, keeping 7 linear roles distinct.

    For example, Qwen3-0.6B (28 layers, 198 tensors) with ``n_groups=4`` yields
    ``4 * 7 + 2 = 30`` knobs: preserving sensitivity differences between
    ``attn_v`` / ``ffn_down`` and ``attn_q`` / ``ffn_up`` across early/mid/late
    layers while keeping the search dimension ideal for surrogate models.
    """

    def __init__(self, model_map: GGUFModelMap, n_groups: int = 4):
        super().__init__(model_map)
        if n_groups < 1:
            raise ValueError("n_groups must be >= 1")
        self.n_groups = min(n_groups, max(1, model_map.num_layers))

        num_layers = max(1, model_map.num_layers)
        name_to_idx: Dict[str, int] = {}
        names: List[str] = []
        mapping: List[int] = []

        for t in model_map.searchable:
            if t.layer_idx is not None and t.role in TRANSFORMER_LINEAR_ROLES:
                g = min(self.n_groups - 1, (t.layer_idx * self.n_groups) // num_layers)
                key = f"grp{g}.{t.role}"
            else:
                key = t.role
            if key not in name_to_idx:
                name_to_idx[key] = len(names)
                names.append(key)
            mapping.append(name_to_idx[key])

        self._finalize_groups(names, mapping)
