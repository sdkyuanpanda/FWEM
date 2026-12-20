"""Frozen Qwen3.5 backbone, with a LoRA adapter if the config has a rank."""

import contextlib
from collections.abc import Iterator

import torch
import torch.nn.functional as F
from einops import pack, rearrange, unpack
from torch import nn
from torch.nn.attention.bias import causal_lower_right
from transformers import AttentionInterface, AutoModelForCausalLM
from transformers.cache_utils import Cache

from fwem.config import ModelConfig
from fwem.models.cache import new_cache

ATTENTION = "fwem_sdpa"
NO_PEFT = "ModelConfig.lora requires peft==0.22.0. Install it with `pip install peft==0.22.0`."


def attend(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    **kwargs: object,
) -> tuple[torch.Tensor, None]:
    """Causal SDPA with native GQA and no 4-D mask allocation."""
    del module, attention_mask, kwargs
    q_len, kv_len = query.shape[-2], key.shape[-2]
    if q_len == 1:
        out = F.scaled_dot_product_attention(
            query, key, value, dropout_p=dropout, scale=scaling, enable_gqa=True
        )
    elif q_len == kv_len:
        out = F.scaled_dot_product_attention(
            query, key, value, is_causal=True, dropout_p=dropout, scale=scaling, enable_gqa=True
        )
    else:
        bias = causal_lower_right(q_len, kv_len)
        out = F.scaled_dot_product_attention(
            query, key, value, attn_mask=bias, dropout_p=dropout, scale=scaling, enable_gqa=True
        )
    return rearrange(out, "b h t d -> b t h d").contiguous(), None


AttentionInterface.register(ATTENTION, attend)


def adapt(lm: nn.Module, cfg: ModelConfig) -> nn.ParameterDict:
    """Puts a LoRA adapter on linear maps of the LM layers, in place (peft)."""
    try:
        import peft
        from peft.tuners.tuners_utils import cast_adapter_dtype
    except ImportError as error:
        raise ImportError(NO_PEFT) from error

    kinds = {name.split(".")[-1]: module for name, module in lm.model.layers.named_modules()}
    wrong = [name for name in cfg.lora_targets if not isinstance(kinds.get(name), nn.Linear)]
    if wrong:
        raise ValueError(f"ModelConfig.lora_targets: {wrong} are not linear maps of the LM layers.")
    config = peft.LoraConfig(
        r=cfg.lora, lora_alpha=cfg.lora_alpha, target_modules=list(cfg.lora_targets), lora_dropout=0
    )
    peft.inject_adapter_in_model(config, lm)
    cast_adapter_dtype(lm, "default")
    weights = {name.replace(".", "/"): p for name, p in lm.named_parameters() if p.requires_grad}
    return nn.ParameterDict(weights)


class Backbone(nn.Module):
    """Frozen causal LM. It gives the last hidden state of each input."""

    def __init__(self, lm: nn.Module, cfg: ModelConfig | None = None):
        """Wraps the LM."""
        super().__init__()
        self.lm = lm.requires_grad_(False)
        lm.set_attn_implementation(ATTENTION)
        self.adapter = adapt(lm, cfg) if cfg is not None and cfg.lora else None
        lm.gradient_checkpointing_enable({"use_reentrant": False, "preserve_rng_state": False})
        self._ckpt_on = True
        for layer in lm.model.layers:
            layer._can_checkpoint_with_cache = True
        lm.train()
        self._wrapped = [module for module in lm.modules() if hasattr(module, "lora_A")]
        linear = [p.numel() for p in lm.model.layers.parameters() if p.dim() == 2]
        self.token_flops = 2.0 * sum(linear)
        self.flops = 0.0

    @classmethod
    def from_pretrained(
        cls,
        name: str,
        device: torch.device,
        revision: str | None = None,
        cfg: ModelConfig | None = None,
    ) -> "Backbone":
        """Loads the text LM in bf16. The vision tower of the checkpoint is not loaded."""
        lm = AutoModelForCausalLM.from_pretrained(
            name, revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        return cls(lm.to(device), cfg)

    def train(self, mode: bool = True) -> "Backbone":
        """Keeps the LM in train mode. See `__init__`."""
        del mode
        return self

    @property
    def dim(self) -> int:
        """Hidden size of the LM."""
        return self.lm.config.hidden_size

    def cache(self, size: int | None = None) -> Cache:
        """Returns an empty cache."""
        return new_cache(self.lm.config, size)

    @contextlib.contextmanager
    def base(self) -> Iterator[None]:
        """Runs a block with the LoRA adapter off: the LM is then the base LM."""
        for module in self._wrapped:
            module.enable_adapters(False)
        try:
            yield
        finally:
            for module in self._wrapped:
                module.enable_adapters(True)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        """Token embeddings: [..., T] -> [..., T, dim]."""
        return self.lm.model.embed_tokens(ids)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """LM head: [..., T, dim] -> [..., T, V]."""
        passes = 2 if torch.is_grad_enabled() and hidden.requires_grad else 1
        tokens = hidden.shape[:-1].numel()
        self.flops += passes * 2.0 * tokens * self.lm.lm_head.weight.numel()
        return self.lm.lm_head(hidden)

    def forward(self, x: torch.Tensor, cache: Cache | None = None) -> torch.Tensor:
        """Runs the LM on new inputs after the cache."""
        if not x.is_floating_point():
            x = self.embed(x)
        grad = torch.is_grad_enabled() and (x.requires_grad or self.adapter is not None)
        if grad != self._ckpt_on:
            for layer in self.lm.model.layers:
                layer.gradient_checkpointing = grad
            self._ckpt_on = grad
        passes = 4 if grad else 1
        self.flops += passes * self.token_flops * x.shape[:-1].numel()
        x, batch = pack([x.to(self.lm.dtype)], "* t d")
        out = self.lm.model(inputs_embeds=x, past_key_values=cache, use_cache=cache is not None)
        return unpack(out.last_hidden_state, batch, "* t d")[0]
