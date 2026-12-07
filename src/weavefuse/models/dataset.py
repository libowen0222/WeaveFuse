from __future__ import annotations

import torch
from torch import nn

from weavefuse.utils.seed import _dig


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int, dropout: float):
        super().__init__()
        self.blocks = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
        )
        self.head = nn.Sequential(nn.Linear(hidden, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.head(self.blocks(x))
        return out if out.shape[-1] > 1 else out.squeeze(-1)


def parameter_count(in_dim: int, hidden: int, out_dim: int) -> int:
    return ((in_dim * hidden + hidden) + (hidden * hidden + hidden)
            + (hidden * out_dim + out_dim))


def solve_hidden(in_dim: int, out_dim: int, target: int, lo: int = 8, hi: int = 1024) -> int:
    """Smallest hidden width whose parameter count reaches ``target``."""
    best = lo
    for hidden in range(lo, hi + 1):
        best = hidden
        if parameter_count(in_dim, hidden, out_dim) >= target:
            break
    return best


def build_model(meta: dict, cfg: dict, scale: str) -> tuple[MLP, dict]:
    scales = {s["name"]: int(s["target_parameters"]) for s in cfg["scales"]}
    target = scales[scale]
    in_dim = int(meta["input_dim"])
    out_dim = int(meta["output_dim"])
    lo = int(_dig(cfg, "model.minimum_hidden_width") or 8)
    hi = int(_dig(cfg, "model.maximum_hidden_width") or 1024)
    hidden = solve_hidden(in_dim, out_dim, target, lo, hi)
    dropout = float(_dig(cfg, "model.dropout") or 0.0)
    model = MLP(in_dim, hidden, out_dim, dropout)
    spec = {"input_dim": in_dim, "hidden": hidden, "out_dim": out_dim,
            "parameter_count": parameter_count(in_dim, hidden, out_dim),
            "target_parameters": target, "scale": scale}
    return model, spec


def rebuild(meta: dict, spec: dict, dropout: float = 0.0) -> MLP:
    return MLP(int(spec["input_dim"]), int(spec["hidden"]), int(spec["out_dim"]), dropout)