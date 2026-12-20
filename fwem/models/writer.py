"""Write path: the LM reads the store as tokens, and a head gives the weight update."""

from collections.abc import Callable

import torch
import torch.nn.functional as F
from einops import pack, rearrange, unpack
from torch import nn
from torch.utils.checkpoint import checkpoint

from fwem.config import ModelConfig
from fwem.models.store import Store, rms_norm


class Layer(nn.Module):
    """One transformer layer over the states of the neurons: attention, then a SwiGLU MLP."""

    def __init__(self, dim: int, heads: int, hidden: int):
        """Builds the layer."""
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.down.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Mixes the states of the neurons: [..., neurons, dim] -> [..., neurons, dim], fp32."""
        x, batch = pack([x], "* n d")
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            y = rms_norm(x)
            q = rearrange(self.q(y), "b n (h d) -> b h n d", h=self.heads)
            k = rearrange(self.k(y), "b n (h d) -> b h n d", h=self.heads)
            v = rearrange(self.v(y), "b n (h d) -> b h n d", h=self.heads)
            mixed = F.scaled_dot_product_attention(q, k, v)
            x = x + self.out(rearrange(mixed, "b h n d -> b n (h d)"))
            y = rms_norm(x)
            x = x + self.down(F.silu(self.gate(y)) * self.up(y))
        return unpack(x, batch, "* n d")[0]


class Writer(nn.Module):
    """Neuron embedding (store -> LM inputs) and FWP head (LM hidden states -> update)."""

    def __init__(self, dim: int, scale: float, cfg: ModelConfig):
        """Builds the neuron embedding and the FWP head."""
        super().__init__()
        self.dim, self.scale = dim, scale
        self.checkpointing = True
        self.emb = nn.Sequential(
            nn.Linear(2 * dim, cfg.emb_hidden), nn.GELU(), nn.Linear(cfg.emb_hidden, dim)
        )
        self.layers = nn.ModuleList(
            Layer(dim, cfg.layer_heads, cfg.layer_hidden) for _ in range(cfg.head_layers)
        )
        self.head = nn.Sequential(
            nn.Linear(dim, cfg.head_hidden), nn.GELU(), nn.Linear(cfg.head_hidden, 2 * dim)
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def _run(self, part: Callable, *args: object):
        """Calls `part`, using activation checkpointing only when enabled and needed."""
        if self.checkpointing and torch.is_grad_enabled():
            return checkpoint(part, *args, use_reentrant=False)
        return part(*args)

    def tokens(self, store: Store) -> torch.Tensor:
        """Returns the LM inputs of the store: [neurons, dim], or [B, neurons, dim] for B stores."""
        return self._run(self._embed, store.w1, store.w2)

    def _embed(self, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
        """Embeds the neurons: W1 [..., neurons, dim] and W2 [..., dim, neurons] -> tokens."""
        pair = torch.cat([w1, rearrange(w2, "... d n -> ... n d")], -1)
        with torch.autocast(pair.device.type, dtype=torch.bfloat16, enabled=pair.is_cuda):
            out = self.emb(rms_norm(pair))
        return rms_norm(out) * self.scale

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the update of each neuron from the last hidden states of the neuron tokens."""
        states = rms_norm(hidden)
        for layer in self.layers:
            states = self._run(layer, states)
        return self._run(self._update, states)

    def _update(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Maps the state of each neuron to its update: `forward` without the layers."""
        with torch.autocast(states.device.type, dtype=torch.bfloat16, enabled=states.is_cuda):
            delta = self.head(rms_norm(states))
        delta = delta.float() / self.dim**0.5
        dw1, dw2 = delta.split(self.dim, -1)
        return dw1, rearrange(dw2, "... n d -> ... d n")
