"""Efficiency profiling: peak GPU memory, prefill time, and decoding latency."""

import contextlib
import copy
import csv
import gc
import io
import os
import time
from collections.abc import Iterator
from pathlib import Path

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from torch.backends.cuda import SDPAParams, can_use_flash_attention
from torch.nn.attention.bias import causal_lower_right
from transformers import AttentionInterface
from transformers.cache_utils import Cache, DynamicLayer

from fwem.config import ModelConfig
from fwem.eval import fwem
from fwem.eval.config import COST_LENGTHS, HarnessConfig
from fwem.eval.stream import CHUNK, generate, prefill, sink_cache
from fwem.models import Backbone
from fwem.models.cache import DeltaLayer, HybridCache

METHODS = ("full", "nodoc", "window", "rag", "notes", "stream", "fwem")
COLUMNS = ("method", "context_len", "peak_gb", "prefill_s_per_1k", "decode_ms_per_token", "notes")
DECODE = 64
SINKS = 64
ATTENTION = "fwem_served"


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
    """Attention of the new tokens to the cache and to themselves, with no mask in memory."""
    del module, attention_mask, kwargs
    bias = causal_lower_right(query.shape[-2], key.shape[-2])
    out = F.scaled_dot_product_attention(
        query, key, value, attn_mask=bias, dropout_p=dropout, scale=scaling, enable_gqa=True
    )
    return rearrange(out, "b h t d -> b t h d").contiguous(), None


def serve(backbone: Backbone) -> None:
    """Gives the attention layers of the LM the attention of `attend`, in place."""
    AttentionInterface.register(ATTENTION, attend)
    backbone.lm.set_attn_implementation(ATTENTION)


def kernel(backbone: Backbone) -> str:
    """Returns the SDPA kernel of `attend` for a chunk after a cache on the device of the LM."""
    device, config = backbone.lm.device, backbone.lm.config
    if device.type != "cuda":
        return "math"
    shape = (1, config.num_attention_heads, CHUNK, config.head_dim)
    query = torch.zeros(shape, dtype=backbone.lm.dtype, device=device)
    key = query[:, : config.num_key_value_heads].repeat(1, 1, 2, 1)
    params = SDPAParams(query, key, key, None, 0.0, False, True)
    return "flash" if can_use_flash_attention(params) else "math"


class Buffer(DynamicLayer):
    """Keys and values of one attention layer in a buffer of a fixed size, as in a server."""

    def __init__(self, size: int):
        """Makes an empty layer."""
        super().__init__()
        self.size, self.filled = size, 0

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        """Makes the buffers: [B, K, size, D] each, in the dtype of the new keys and values."""
        super().lazy_initialization(key_states, value_states)
        batch, heads, _, dim = key_states.shape
        self.keys = key_states.new_empty(batch, heads, self.size, dim)
        self.values = value_states.new_empty(batch, heads, self.size, value_states.shape[-1])

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args: object, **kwargs: object
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Puts new keys and values after the old ones. Returns all of them."""
        del args, kwargs
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        end = self.filled + key_states.shape[-2]
        self.keys[..., self.filled : end, :] = key_states
        self.values[..., self.filled : end, :] = value_states
        self.filled = end
        return self.keys[..., :end, :], self.values[..., :end, :]

    def get_seq_length(self) -> int:
        """Returns the tokens in the layer."""
        return self.filled


def buffer_cache(backbone: Backbone, size: int) -> Cache:
    """Returns an empty cache with a `Buffer` of `size` tokens for each attention layer."""
    layers = []
    for kind in backbone.lm.config.layer_types:
        layers.append(Buffer(size) if kind == "full_attention" else DeltaLayer())
    return HybridCache(layers=layers)


@contextlib.contextmanager
def yarn(backbone: Backbone, factor: float, native: int) -> Iterator[None]:
    """Runs a block with YaRN in the rotary embedding of the LM. Then the LM is as it was."""
    model = backbone.lm.model
    rotary = model.rotary_emb
    config = copy.deepcopy(model.config)
    long = {"rope_type": "yarn", "factor": factor, "original_max_position_embeddings": native}
    config.rope_parameters = config.rope_parameters | long
    config.max_position_embeddings = int(native * factor)
    model.rotary_emb = type(rotary)(config).to(rotary.inv_freq.device)
    try:
        yield
    finally:
        model.rotary_emb = rotary


def reads(method: str, cfg: HarnessConfig, length: int) -> tuple[int, float]:
    """Returns the tokens that a method reads for an input, and its YaRN factor."""
    if method == "full":
        factor = cfg.factor_of(length)
        return min(length, cfg.yarn_limit(factor) - DECODE), factor
    if method == "nodoc":
        return SINKS, 1.0
    if method in ("window", "rag", "fwem"):
        return min(length, cfg.window), 1.0
    if method == "notes":
        notes = cfg.notes if length > cfg.window else 0
        return min(length, cfg.window) + notes, 1.0
    if method == "stream":
        return length, 1.0
    raise ValueError(f"No cost for the method {method}.")


def setup(method: str, backbone: Backbone, cfg: HarnessConfig, length: int) -> Cache:
    """Returns the empty cache of a baseline method for an input of `length` tokens (`reads`)."""
    if method == "fwem":
        raise ValueError("Use measure_fwem for method 'fwem'.")
    if method == "stream":
        return sink_cache(backbone, SINKS, cfg.window)
    read, _ = reads(method, cfg, length)
    return buffer_cache(backbone, read + DECODE)


def note(
    method: str,
    cfg: HarnessConfig,
    length: int,
    attention: str,
    writes: int | None = None,
    mem_reads: int = 0,
) -> str:
    """Returns what a method reads of an input and the attention kernel, for the notes column."""
    read, factor = reads(method, cfg, length)
    if method == "full":
        text = f"cut to the last {read} tokens; " if read < length else ""
        text += f"yarn x{factor:g}; " if factor > 1 else ""
    elif method == "nodoc":
        text = f"reads a prompt of {read} tokens and no input; "
    elif method == "window":
        text = f"reads the last {read} tokens; "
    elif method == "rag":
        text = f"reads {read} tokens of retrieved and recent text; the BM25 rank is not timed; "
    elif method == "notes":
        recent = min(length, cfg.window)
        text = f"reads {read - recent} tokens of notes and the last {recent} tokens; "
        text += "the cost of writing the notes is the seconds of the rows of the run; "
    elif method == "fwem":
        evicted = max(length - cfg.window, 0)
        passes = -(-evicted // cfg.write) if writes is None else writes
        text = (
            f"writes {evicted} evicted tokens in {passes} writes, "
            f"reads the last {read} recent tokens, "
            f"{mem_reads} memory reads; "
        )
    else:
        text = f"{SINKS} sinks and {cfg.window} recent tokens in the attention layers; "
    return f"{text}attention: {attention}"


def clock(device: torch.device) -> float:
    """Returns the time in seconds after the work on the device is done."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


@torch.no_grad()
def measure(
    backbone: Backbone, method: str, length: int, cfg: HarnessConfig, attention: str
) -> dict:
    """Measures one method on random token ids of one length."""
    device = backbone.lm.device
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    read, factor = reads(method, cfg, length)
    cache = setup(method, backbone, cfg, length)
    ids = torch.randint(backbone.lm.config.vocab_size, (read,), device=device)
    with yarn(backbone, factor, cfg.native) if factor > 1 else contextlib.nullcontext():
        start = clock(device)
        state = prefill(backbone, ids, cache)
        middle = clock(device)
        generate(backbone, state, cache, (), DECODE)
        end = clock(device)
    row = {"method": method, "context_len": length, "peak_gb": ""}
    if device.type == "cuda":
        row["peak_gb"] = round(torch.cuda.max_memory_allocated(device) / 1e9, 2)
    row["prefill_s_per_1k"] = round((middle - start) * 1024 / length, 4)
    row["decode_ms_per_token"] = round((end - middle) * 1000 / DECODE, 2)
    return row | {"notes": note(method, cfg, length, attention)}


@torch.no_grad()
def measure_fwem(
    fwem_runner: fwem.FWEMRunner, length: int, cfg: HarnessConfig, attention: str
) -> dict:
    """Measures FWEM on random token ids of one length."""
    model = fwem_runner.model
    device = model.backbone.lm.device
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    vocab = model.backbone.lm.config.vocab_size
    evicted = max(length - cfg.window, 0)
    recent = min(length, cfg.window)
    evicted_ids = torch.randint(vocab, (evicted,)).tolist() if evicted else []
    recent_ids = torch.randint(vocab, (recent,)).tolist()
    cache = model.backbone.cache(size=recent + DECODE + model.cfg.answer_reads)
    start = clock(device)
    store, writes = fwem_runner.write(evicted_ids, cfg.write)
    state = fwem_runner.prefill(recent_ids, cache)
    middle = clock(device)
    _, mem_reads, _, _, _ = fwem_runner.decode(
        state, cache, (), DECODE, store, fwem.Policy("window", "gate", 0.0)
    )
    end = clock(device)
    row = {"method": "fwem", "context_len": length, "peak_gb": ""}
    if device.type == "cuda":
        row["peak_gb"] = round(torch.cuda.max_memory_allocated(device) / 1e9, 2)
    row["prefill_s_per_1k"] = round((middle - start) * 1024 / length, 4)
    row["decode_ms_per_token"] = round((end - middle) * 1000 / DECODE, 2)
    return row | {"notes": note("fwem", cfg, length, attention, writes=writes, mem_reads=mem_reads)}


def write(path: Path, rows: list[dict]) -> None:
    """Writes the rows to a CSV file with the columns `COLUMNS`, in place of the old file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, COLUMNS, restval="")
    writer.writeheader()
    writer.writerows(rows)
    new = path.with_name(path.name + ".tmp")
    new.write_text(text.getvalue())
    os.replace(new, path)


def done_rows(path: Path) -> list[dict]:
    """Returns the rows of a cost file of an earlier job. No file: no rows."""
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def active_methods() -> tuple[str, ...]:
    """Returns cost methods to measure, skipping FWEM when `FWEM_EVAL_SKIP=1`."""
    if os.environ.get("FWEM_EVAL_SKIP") == "1":
        return tuple(m for m in METHODS if m != "fwem")
    return METHODS


def todo(cfg: HarnessConfig) -> list[tuple[str, int]]:
    """Returns the rows (method, length) of `active_methods()` and `COST_LENGTHS` left."""
    rows = done_rows(cfg.out / "cost.csv")
    seen = {(row["method"], int(row["context_len"])) for row in rows}
    return [(m, n) for m in active_methods() for n in COST_LENGTHS if (m, n) not in seen]


def main(cfg: HarnessConfig | None = None) -> None:
    """Measures each row of `todo` and writes it to <out>/cost.csv."""
    cfg = cfg or HarnessConfig()
    path = cfg.out / "cost.csv"
    rows = done_rows(path)
    left = todo(cfg)
    if not left:
        return
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    base_left = [(m, n) for m, n in left if m != "fwem"]
    fwem_left = [n for m, n in left if m == "fwem"]
    if base_left:
        model = ModelConfig(lm=cfg.model, revision=cfg.revision)
        backbone = Backbone.from_pretrained(model.lm, device, model.revision, model)
        serve(backbone)
        attention = kernel(backbone)
        print({"attention": attention}, flush=True)
        measure(backbone, "full", COST_LENGTHS[0], cfg, attention)
        for method, length in base_left:
            try:
                row = measure(backbone, method, length, cfg, attention)
            except torch.OutOfMemoryError:
                row = {"method": method, "context_len": length, "notes": "out of memory"}
            rows.append(row)
            write(path, rows)
            print(row, flush=True)
        if fwem_left:
            torch._dynamo.reset()
            del backbone
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if fwem_left:
        _, runner = fwem.load(cfg, cfg.model, cfg.revision)
        attention = kernel(runner.model.backbone)
        print({"attention": attention, "method": "fwem"}, flush=True)
        warm = next((n for n in COST_LENGTHS if n > cfg.window), COST_LENGTHS[0])
        measure_fwem(runner, warm, cfg, attention)
        for length in fwem_left:
            try:
                row = measure_fwem(runner, length, cfg, attention)
            except torch.OutOfMemoryError:
                row = {"method": "fwem", "context_len": length, "notes": "out of memory"}
            rows.append(row)
            write(path, rows)
            print(row, flush=True)


if __name__ == "__main__":
    main()
