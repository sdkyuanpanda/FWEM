"""The streaming baseline: a sliding window with attention sinks."""

import json
import os
import time
from pathlib import Path

import torch
from einops import rearrange
from torch import nn
from transformers import AutoTokenizer, PreTrainedTokenizerBase
from transformers.cache_utils import Cache

from fwem.config import ModelConfig
from fwem.eval import benchmarks
from fwem.eval.baselines import THINK, opened, repair
from fwem.eval.config import Bench, HarnessConfig
from fwem.eval.sample import Sample, append_rows, done, row_fields
from fwem.format import ENDS
from fwem.models import Backbone
from fwem.models.cache import AttentionLayer, DeltaLayer, HybridCache

METHOD = "stream"
CHUNK = 4096


def rotate(keys: torch.Tensor, offset: int, rotary: nn.Module) -> torch.Tensor:
    """Rotates keys by a number of positions, with the rotary embedding of the LM."""
    place = torch.full((1, 1), offset, device=keys.device)
    cos, sin = rotary(keys, place)
    cos, sin = cos / rotary.attention_scaling, sin / rotary.attention_scaling
    dim = cos.shape[-1]
    turned, kept = keys[..., :dim], keys[..., dim:]
    first, second = turned.chunk(2, -1)
    half = torch.cat([-second, first], -1)
    return torch.cat([turned * cos + half * sin, kept], -1)


class SinkLayer(AttentionLayer):
    """Keys and values of one attention layer: the sinks and the last tokens."""

    def __init__(self, sinks: int, window: int, rotary: nn.Module):
        """Makes an empty layer."""
        super().__init__()
        self.sinks, self.window, self.rotary = sinks, window, rotary

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        """Makes empty keys in fp32 and empty values in the dtype of the LM."""
        super().lazy_initialization(key_states, value_states)
        self.keys = self.keys.float()

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args: object, **kwargs: object
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the cached and the new keys and values. Then keeps the sinks and the window."""
        del args, kwargs
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        keys = torch.cat([self.keys, key_states.float()], -2)
        values = torch.cat([self.values, value_states], -2)
        if not self.frozen:
            self.keys, self.values = self.evict(keys, values)
        return keys.to(values.dtype), values

    def evict(self, keys: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Keeps the sinks and the last `window` tokens. The tokens after the gap move back."""
        gone = keys.shape[-2] - self.sinks - self.window
        if gone <= 0:
            return keys, values
        sinks, rest = self.sinks, self.sinks + gone
        moved = rotate(keys[..., rest:, :], -gone, self.rotary)
        keys = torch.cat([keys[..., :sinks, :], moved], -2)
        values = torch.cat([values[..., :sinks, :], values[..., rest:, :]], -2)
        return keys, values


def sink_cache(backbone: Backbone, sinks: int, window: int) -> Cache:
    """Returns an empty cache of the streaming baseline."""
    rotary = backbone.lm.model.rotary_emb
    layers = []
    for kind in backbone.lm.config.layer_types:
        attention = kind == "full_attention"
        layers.append(SinkLayer(sinks, window, rotary) if attention else DeltaLayer())
    return HybridCache(layers=layers)


@torch.no_grad()
def prefill(backbone: Backbone, ids: torch.Tensor, cache: Cache) -> torch.Tensor:
    """Runs the LM over a prompt in chunks of `CHUNK` tokens."""
    for part in ids.split(CHUNK):
        hidden = backbone(part, cache)
    return hidden[-1]


@torch.no_grad()
def generate(
    backbone: Backbone, state: torch.Tensor, cache: Cache, ends: tuple[int, ...], limit: int
) -> list[int]:
    """Generates one answer greedy."""
    ids = []
    while len(ids) < limit:
        token = backbone.logits(state).argmax(-1)
        if token.item() in ends:
            break
        ids.append(token.item())
        state = backbone(rearrange(token, "-> 1"), cache)[0]
    return ids


def render(
    tokenizer: PreTrainedTokenizerBase, sample: Sample, thinking: bool = False
) -> tuple[list[int], int, int]:
    """Returns the prompt of a sample as token ids, and the sizes of its parts that stay."""
    messages = benchmarks.prompt(sample, sample.context, thinking=thinking)
    if messages[0]["role"] != "system":
        raise ValueError(f"{sample.bench}: the prompt has no system message first: no sinks.")
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
    )
    context = sample.context.strip()
    end = text.rfind(context)
    if not context or end < 0:
        raise ValueError(f"{sample.bench}: the prompt of sample {sample.id} has no context.")
    after = text[end + len(context) :]
    ids = tokenizer.encode(text, add_special_tokens=False)
    sinks = len(tokenizer.encode(text[:end], add_special_tokens=False))
    return ids, sinks, len(tokenizer.encode(after, add_special_tokens=False))


@torch.no_grad()
def answer(
    backbone: Backbone,
    tokenizer: PreTrainedTokenizerBase,
    bench: Bench,
    sample: Sample,
    cfg: HarnessConfig,
    ends: tuple[int, ...],
) -> dict:
    """Answers one sample with the streaming baseline, and scores the answer."""
    start = time.perf_counter()
    ids, sinks, after = render(tokenizer, sample, bench.thinking)
    cache = sink_cache(backbone, sinks, cfg.window + after)
    state = prefill(backbone, torch.tensor(ids, device=backbone.lm.device), cache)
    limit = cfg.answer_of(bench)
    out = generate(backbone, state, cache, ends, limit)
    text = tokenizer.decode(out, skip_special_tokens=True)
    if opened(tokenizer, ids):
        text = THINK + text
    row = row_fields(sample) | {"method": METHOD, "answer": text}
    row |= {"answer_tokens": len(out), "capped": len(out) == limit, "prompt_tokens": len(ids)}
    row["seconds"] = time.perf_counter() - start
    return row | benchmarks.score(sample, text)


def shard() -> tuple[int, int]:
    """Returns the shard of this process and the number of shards."""
    index = int(os.environ.get("FWEM_SHARD", "0"))
    count = int(os.environ.get("FWEM_SHARDS", "1"))
    if not 0 <= index < count:
        raise ValueError(f"FWEM_SHARD={index} is not in [0, FWEM_SHARDS={count}).")
    return index, count


def rows_path(cfg: HarnessConfig, bench: Bench, index: int, count: int) -> Path:
    """Returns the result file of one shard on one benchmark."""
    name = METHOD if count == 1 else f"{METHOD}.{index}"
    return cfg.out / cfg.plan / bench.name / f"{name}.jsonl"


def run(
    bench: Bench, cfg: HarnessConfig, backbone: Backbone, tokenizer: PreTrainedTokenizerBase
) -> int:
    """Answers the samples of one benchmark that the shard of this process has not done."""
    index, count = shard()
    path = rows_path(cfg, bench, index, count)
    repair(path)
    finished = done(path)
    ends = tuple(tokenizer.encode(end, add_special_tokens=False)[0] for end in ENDS)
    new = 0
    for sample in benchmarks.load(bench, cfg)[index::count]:
        if sample.id in finished:
            continue
        append_rows(path, [answer(backbone, tokenizer, bench, sample, cfg, ends)])
        new += 1
    return new


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main(cfg: HarnessConfig | None = None) -> None:
    """Runs the streaming baseline on each benchmark of the plan that has it."""
    cfg = cfg or HarnessConfig()
    benches = []
    for bench in cfg.benches:
        if METHOD not in cfg.methods_of(bench):
            continue
        model = cfg.model_of(bench)
        if model != (cfg.model, cfg.revision) or bench.temperature > 0:
            skipped = {"bench": bench.name, "method": METHOD, "skipped": model[0]}
            print(json.dumps(skipped | {"temperature": bench.temperature}), flush=True)
            continue
        benches.append(bench)
    if not benches:
        print(json.dumps({"plan": cfg.plan, "method": METHOD, "benches": 0}), flush=True)
        return
    device = _device()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model, revision=cfg.revision)
    model = ModelConfig(lm=cfg.model, revision=cfg.revision)
    backbone = Backbone.from_pretrained(model.lm, device, model.revision, model)
    for bench in benches:
        new = run(bench, cfg, backbone, tokenizer)
        print(json.dumps({"bench": bench.name, "method": METHOD, "new_rows": new}), flush=True)


if __name__ == "__main__":
    main()
