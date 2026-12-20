"""Read path: a gate on each hidden state selects the LM head or the memory head."""

import torch
from einops import rearrange
from torch import nn

from fwem.models.store import Store, rms_norm


class Reader(nn.Module):
    """Gate and memory head. Both read the hidden state that the LM head reads."""

    def __init__(self, dim: int, scale: float):
        """Builds the gate and the memory head."""
        super().__init__()
        self.scale = scale
        self.query = nn.Linear(dim, dim, bias=False)
        self.out = nn.utils.skip_init(nn.Linear, dim, dim, bias=False)
        self.gate = nn.Linear(dim, 1)
        nn.init.eye_(self.query.weight)
        nn.init.eye_(self.out.weight)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def logit(self, hidden: torch.Tensor) -> torch.Tensor:
        """Gate logit: [..., dim] -> [...]. Above 0, the next input is a memory token."""
        return rearrange(self.gate(rms_norm(hidden)), "... 1 -> ...")

    def forward(self, hidden: torch.Tensor, store: Store) -> torch.Tensor:
        """Memory tokens: [..., dim] -> [..., dim]. They are the next LM inputs."""
        return rms_norm(self.out(store.read(self.query(rms_norm(hidden))))) * self.scale
