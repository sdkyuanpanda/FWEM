"""Model configuration and path helpers."""

import os
from dataclasses import dataclass
from pathlib import Path


def env_path(name: str, default: str) -> Path:
    """Returns a path from environment variable `name`, or `default`."""
    return Path(os.environ.get(name, default))


ATTN_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "out_proj",
)


@dataclass
class ModelConfig:
    """FWEM architecture configuration."""

    lm: str = "Qwen/Qwen3.5-4B"
    revision: str | None = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    expansion: int = 4
    emb_hidden: int = 5120
    head_hidden: int = 10240
    head_layers: int = 2
    layer_heads: int = 20
    layer_hidden: int = 6912
    max_reads: int = 64
    answer_reads: int = 128
    lora: int = 0
    lora_alpha: int = 32
    lora_targets: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_b",
        "in_proj_a",
        "out_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
