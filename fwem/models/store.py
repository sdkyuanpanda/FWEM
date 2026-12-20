"""External memory MLP store."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from einops import pack, unpack


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    """Scales each vector to RMS 1: [..., d] -> [..., d], fp32."""
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


@dataclass
class Store:
    """Weights of a memory MLP: y = x + W2 gelu(W1 norm(x)), in fp32."""

    w1: torch.Tensor
    w2: torch.Tensor

    def read(self, x: torch.Tensor) -> torch.Tensor:
        """Reads the memory: [..., dim] -> [..., dim]. B stores: [B, ..., dim]."""
        x = x.float()
        y = rms_norm(x)
        if self.w1.dim() == 2:
            hidden = F.gelu(y @ self.w1.T)
            return x + hidden @ self.w2.T
        if y.dim() == 3:
            hidden = F.gelu(y @ self.w1.mT)
            return x + hidden @ self.w2.mT
        flat, shape = pack([y], "b * d")
        hidden = F.gelu(flat @ self.w1.mT)
        return x + unpack(hidden @ self.w2.mT, shape, "b * d")[0]

    def add(self, dw1: torch.Tensor, dw2: torch.Tensor) -> "Store":
        """Returns the store after one write: W <- W + dW."""
        return Store(self.w1 + dw1, self.w2 + dw2)

    def detach(self) -> "Store":
        """Returns the same weights without a gradient graph."""
        return Store(self.w1.detach(), self.w2.detach())


def blank(dim: int, neurons: int, seed: int = 0) -> Store:
    """Returns a blank memory store: fixed random W1 and zero W2."""
    generator = torch.Generator().manual_seed(seed)
    w1 = torch.randn(neurons, dim, generator=generator) / dim**0.5
    return Store(w1, torch.zeros(dim, neurons))
