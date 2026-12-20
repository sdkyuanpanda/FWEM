"""FWEM: frozen LM backbone with an external memory MLP."""

import torch
from einops import rearrange
from torch import nn
from transformers.cache_utils import Cache

from fwem.config import ModelConfig
from fwem.models.backbone import Backbone
from fwem.models.cache import fork
from fwem.models.reader import Reader
from fwem.models.store import Store, blank
from fwem.models.writer import Writer


class FWEM(nn.Module):
    """Frozen backbone, writer (neuron embedding, FWP head), and reader (gate, memory head)."""

    def __init__(self, cfg: ModelConfig, backbone: Backbone):
        """Builds new trainable parts on the backbone."""
        super().__init__()
        if bool(cfg.lora) != (backbone.adapter is not None):
            have = "no adapter" if backbone.adapter is None else "an adapter"
            raise ValueError(f"ModelConfig.lora = {cfg.lora}, and the backbone has {have}.")
        self.cfg = cfg
        self.backbone = backbone
        dim = backbone.dim
        emb = backbone.lm.model.embed_tokens.weight
        scale = emb.float().pow(2).mean().sqrt().item()
        self.writer = Writer(dim, scale, cfg)
        self.reader = Reader(dim, scale)
        self.register_buffer("w1", blank(dim, cfg.expansion * dim).w1, persistent=False)
        self.to(emb.device)

    @classmethod
    def from_pretrained(cls, cfg: ModelConfig, device: torch.device) -> "FWEM":
        """Loads the backbone and builds new trainable parts."""
        return cls(cfg, Backbone.from_pretrained(cfg.lm, device, cfg.revision, cfg))

    def modules_to_save(self) -> dict[str, nn.Module]:
        """Returns the trainable parts by checkpoint key. "lora": only with an adapter."""
        parts = {"writer": self.writer, "reader": self.reader}
        if self.backbone.adapter is not None:
            parts["lora"] = self.backbone.adapter
        return parts

    def blank(self, batch: int | None = None) -> Store:
        """Returns a blank memory store, or a batch of `batch` blank stores."""
        w2 = self.w1.new_zeros(self.w1.shape[1], self.w1.shape[0])
        if batch is None:
            return Store(self.w1, w2)
        return Store(
            rearrange(self.w1, "n d -> 1 n d").expand(batch, -1, -1),
            rearrange(w2, "d n -> 1 d n").expand(batch, -1, -1),
        )

    def _neuron_tokens(self, store: Store) -> torch.Tensor:
        """Embeds `store` as neuron tokens. Broadcasts expanded shared stores (stride 0)."""
        if (
            store.w1.dim() == 3
            and len(store.w1) > 1
            and store.w1.stride(0) == 0
            and store.w2.stride(0) == 0
        ):
            one = self.writer.tokens(Store(store.w1[0], store.w2[0]))
            return rearrange(one, "n d -> 1 n d").expand(len(store.w1), -1, -1)
        return self.writer.tokens(store)

    def write(self, cache: Cache, store: Store) -> Store:
        """Writes the text in `cache` to the store: one LM pass over the neuron tokens."""
        return store.add(*self.writer(self.states(cache, store)))

    def states(self, cache: Cache, store: Store) -> torch.Tensor:
        """Runs the LM over the neuron tokens of `store` after the text in `cache`."""
        return self.backbone(self._neuron_tokens(store), fork(cache, frozen=True))

    def text_states(self, ids: torch.Tensor, store: Store) -> torch.Tensor:
        """Runs the LM over a text and the neuron tokens of `store` in one pass, with no cache."""
        text = self.backbone.embed(ids).float()
        if self.backbone.adapter is None:
            text = text.detach()
        tokens = self._neuron_tokens(store)
        hidden = self.backbone(torch.cat([text, tokens], -2))
        return hidden[..., ids.shape[-1] :, :]
