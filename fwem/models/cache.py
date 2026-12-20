"""LM cache without in-place updates, so a cache can branch and can stay fixed."""

import copy

import torch
import torch.nn.functional as F
from transformers import PreTrainedConfig
from transformers.cache_utils import Cache, DynamicLayer, LinearAttentionLayer


class AttentionLayer(DynamicLayer):
    """Keys and values of one attention layer."""

    frozen = False

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the cached and the new keys and values. Keeps them if not frozen."""
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        keys = torch.cat([self.keys, key_states], -2)
        values = torch.cat([self.values, value_states], -2)
        if not self.frozen:
            self.keys, self.values = keys, values
        return keys, values


class BufferLayer(DynamicLayer):
    """Pre-allocated keys and values of one attention layer, for rollouts with no copy."""

    frozen = False

    def __init__(self, size: int) -> None:
        """Makes an empty buffer layer."""
        super().__init__()
        self.size, self.filled = max(1, size), 0

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        """Allocates [B, H, size, D] buffers in the dtype and device of the inputs."""
        super().lazy_initialization(key_states, value_states)
        batch, heads, seq, dim = key_states.shape
        self.size = max(self.size, seq)
        self.keys = key_states.new_empty(batch, heads, self.size, dim)
        self.values = value_states.new_empty(batch, heads, self.size, value_states.shape[-1])

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Appends keys and values in place when unfrozen and within capacity."""
        del args, kwargs
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        end = self.filled + key_states.shape[-2]
        if self.frozen or torch.is_grad_enabled() or end > self.size:
            keys = torch.cat([self.keys[..., : self.filled, :], key_states], -2)
            values = torch.cat([self.values[..., : self.filled, :], value_states], -2)
            if not self.frozen:
                self.keys, self.values = keys, values
                self.size = self.filled = end
            return keys, values
        self.keys[..., self.filled : end, :] = key_states
        self.values[..., self.filled : end, :] = value_states
        self.filled = end
        return self.keys[..., :end, :], self.values[..., :end, :]

    def get_seq_length(self) -> int:
        """Returns the number of cached tokens."""
        return self.filled


class DeltaLayer(LinearAttentionLayer):
    """Conv state and recurrent state of one Gated DeltaNet layer."""

    frozen = False

    @property
    def record_past(self) -> bool:
        """True when in-place conv updates are unsafe (frozen fork or autograd)."""
        return self.frozen or torch.is_grad_enabled()

    @record_past.setter
    def record_past(self, value: bool) -> None:
        del value

    def update_conv_state(
        self,
        conv_states: torch.Tensor,
        state_idx: int = 0,
        conv_kernel_size: int | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Returns the cached and the new conv inputs. Keeps the last ones if not frozen."""
        del kwargs
        new_tokens = conv_states.shape[-1]
        if self.has_previous_state[state_idx]:
            conv_states = torch.cat([self.conv_states[state_idx], conv_states], -1)
        if not self.frozen:
            state = (
                conv_states if conv_kernel_size is None else conv_states[..., -conv_kernel_size:]
            )
            if conv_kernel_size is not None and state.shape[-1] < conv_kernel_size:
                state = F.pad(state, (conv_kernel_size - state.shape[-1], 0))
            self.conv_states[state_idx] = state.contiguous().clone()
            self.has_previous_state[state_idx] = True
            if state_idx == 0 and hasattr(self, "cumulative_length_linear"):
                self.cumulative_length_linear = self.cumulative_length_linear + new_tokens
        return conv_states

    def increase_count(self, state_idx: int) -> None:
        """Increments token count on single-token conv updates when not frozen."""
        if not self.frozen and state_idx == 0 and hasattr(self, "cumulative_length_linear"):
            self.cumulative_length_linear = self.cumulative_length_linear + 1

    def update_recurrent_state(
        self, recurrent_states: torch.Tensor, state_idx: int = 0, **kwargs
    ) -> torch.Tensor:
        """Keeps the new recurrent state if not frozen. Returns it."""
        del kwargs
        if not self.frozen:
            self.recurrent_states[state_idx] = recurrent_states
        return recurrent_states


class HybridCache(Cache):
    """Cache whose default sequence length tracks the full-attention KV layers."""

    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Returns cached sequence length, using full-attention KV length for `layer_idx=0`."""
        if layer_idx == 0:
            for layer in self.layers:
                if not isinstance(layer, LinearAttentionLayer):
                    return int(layer.get_seq_length())
        length = super().get_seq_length(layer_idx)
        return int(length.item()) if torch.is_tensor(length) else int(length)


def new_cache(config: PreTrainedConfig, size: int | None = None) -> Cache:
    """Returns an empty cache for the LM of `config`."""
    layers = []
    for kind in config.layer_types:
        if kind == "full_attention":
            layers.append(BufferLayer(size) if size is not None else AttentionLayer())
        else:
            layers.append(DeltaLayer())
    return HybridCache(layers=layers)


def fork(cache: Cache, frozen: bool = False, size: int | None = None) -> Cache:
    """Returns a branch of `cache`. A forward pass on the branch does not change `cache`."""
    layers = []
    for source in cache.layers:
        if size is not None and isinstance(source, AttentionLayer | BufferLayer):
            filled = source.get_seq_length()
            layer = BufferLayer(filled + size)
            layer.frozen = frozen
            if source.is_initialized:
                keys = source.keys[..., :filled, :]
                values = source.values[..., :filled, :]
                layer.lazy_initialization(keys, values)
                layer.keys[..., :filled, :] = keys
                layer.values[..., :filled, :] = values
                layer.filled = filled
        elif isinstance(source, BufferLayer):
            layer = AttentionLayer()
            layer.frozen = frozen
            if source.is_initialized:
                layer.dtype = source.keys.dtype
                layer.device = source.keys.device
                layer.is_initialized = True
                layer.keys = source.keys[..., : source.filled, :]
                layer.values = source.values[..., : source.filled, :]
        else:
            layer = copy.copy(source)
            layer.frozen = frozen
            if isinstance(layer, DeltaLayer):
                layer.conv_states = {
                    k: (v.clone() if v is not None else None) for k, v in source.conv_states.items()
                }
                layer.recurrent_states = dict(source.recurrent_states)
                layer.has_previous_state = dict(source.has_previous_state)
                if hasattr(source, "cumulative_length_linear"):
                    layer.cumulative_length_linear = source.cumulative_length_linear.clone()
        layers.append(layer)
    return HybridCache(layers=layers)
