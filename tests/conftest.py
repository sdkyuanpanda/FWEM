import pytest
import torch

from fwem.config import ModelConfig
from fwem.models import FWEM, Backbone


def difference(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).norm() / b.norm()).item()


def tiny_lm():
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    torch.manual_seed(0)
    config = Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        max_position_embeddings=1024,
    )
    return Qwen3_5ForCausalLM(config)


@pytest.fixture
def backbone():
    return Backbone(tiny_lm())


@pytest.fixture
def model(backbone):
    torch.manual_seed(1)
    cfg = ModelConfig(emb_hidden=32, head_hidden=48, layer_heads=4, layer_hidden=96, max_reads=2)
    return FWEM(cfg, backbone)
