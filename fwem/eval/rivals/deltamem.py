"""δ-mem (Lei et al., arXiv 2605.12357) in the harness, with its own code and weights."""

import functools
import importlib
import json
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from typing import Protocol

import torch
from einops import rearrange
from huggingface_hub import snapshot_download
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DynamicCache,
    PreTrainedTokenizerBase,
)

from fwem.eval import benchmarks
from fwem.eval.baselines import THINK, ask, encode, mine, opened, repair, result_file, shard_of
from fwem.eval.config import Bench, HarnessConfig
from fwem.eval.sample import Sample, append_rows, done_in_dir, row_fields
from fwem.format import ENDS

METHOD = "deltamem"
REPO = "delta-Mem"
COMMIT = "bb6e99bb6b3a94ddae7f9b4743bfd8ae37e98675"
ADAPTER = "declare-lab/delta-mem_qwen3_4b-instruct"
ADAPTER_REVISION = "6a1a990e770974811b8fb27dab73430807f76cb5"
FILES = ("config.json", "delta_mem_config.json", "delta_mem_adapter.pt")
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
WRITE = 8192
DOCUMENT = ("quality", "qasper", "longhealth", "narrativeqa")
ATTENTION = "sdpa"


class Memory(Protocol):
    """The memory of one input: what `run` needs of δ-mem. A test gives a stand-in."""

    def reset(self) -> None:
        """Empties the state."""

    def write(self, ids: list[int]) -> int:
        """Writes tokens to the state."""

    def answer(self, ids: list[int], ends: tuple[int, ...], limit: int) -> list[int]:
        """Generates the answer to a prompt greedy. The state does not change."""


class DeltaMem:
    """The adapter on its LM, driven by the functions of their code."""

    def __init__(self, lm: torch.nn.Module, code: ModuleType):
        """Wraps an LM."""
        self.lm, self.code = lm, code

    def tensor(self, ids: list[int]) -> torch.Tensor:
        """Returns token ids as a batch of one: [1, T]."""
        return rearrange(torch.tensor(ids, device=self.lm.device), "t -> 1 t")

    @torch.inference_mode()
    def reset(self) -> None:
        """Empties the state of every layer."""
        self.code.reset_delta_mem_states(self.lm)

    @torch.inference_mode()
    def write(self, ids: list[int]) -> int:
        """Writes tokens to the state in passes of `WRITE` tokens, each with no cache."""
        self.code.set_delta_mem_write_enabled(self.lm, True)
        parts = [ids[first : first + WRITE] for first in range(0, len(ids), WRITE)]
        for part in parts:
            self.lm(input_ids=self.tensor(part), use_cache=False, logits_to_keep=1)
        if parts and not self.filled():
            raise RuntimeError("The write left every state of δ-mem at zero: a mask hid the text.")
        return len(parts)

    def filled(self) -> bool:
        """True if the state of a layer is not zero."""
        states = [module.delta_state for _, module in self.code.iter_delta_mem_modules(self.lm)]
        return any(state is not None and bool(state.any()) for state in states)

    def step(self, ids: list[int], cache: DynamicCache) -> torch.Tensor:
        """Runs the LM on new tokens after a cache. Returns the [vocab] logits of the last one."""
        ids = self.tensor(ids)
        out = self.lm(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        return out.logits[0, -1]

    @torch.inference_mode()
    def answer(self, ids: list[int], ends: tuple[int, ...], limit: int) -> list[int]:
        """Generates the answer to a prompt greedy, with the writes off."""
        self.code.set_delta_mem_write_enabled(self.lm, False)
        try:
            cache = DynamicCache(config=self.lm.config)
            logits = self.step(ids, cache)
            out = []
            while len(out) < limit:
                token = int(logits.argmax())
                if token in ends:
                    break
                out.append(token)
                logits = self.step([token], cache)
        finally:
            self.code.set_delta_mem_write_enabled(self.lm, True)
        return out


def import_code(cfg: HarnessConfig) -> ModuleType:
    """Imports their module `deltamem.core.delta` from the clone of their repo."""
    root = cfg.repos / REPO
    if not (root / "deltamem" / "core" / "delta.py").is_file():
        raise FileNotFoundError(
            f"No clone of declare-lab/delta-Mem in {root}. Clone it into `HarnessConfig.repos`."
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return importlib.import_module("deltamem.core.delta")


def commit_of(root: Path) -> str:
    """Returns the commit of a clone, or "unknown"."""
    found = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return found.stdout.strip() or "unknown"


def load(
    cfg: HarnessConfig, model: str, revision: str | None
) -> tuple[PreTrainedTokenizerBase, DeltaMem]:
    """Loads the LM in bf16, adds the modules of the adapter, and loads the adapter weights."""
    code = import_code(cfg)
    line = {"method": METHOD, "code": commit_of(cfg.repos / REPO), "checked": COMMIT}
    print(json.dumps(line | {"model": model, "adapter": ADAPTER_REVISION}), flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    lm = AutoModelForCausalLM.from_pretrained(
        model, revision=revision, dtype=torch.bfloat16, attn_implementation=ATTENTION
    )
    lm = lm.to(device).eval()
    adapter = snapshot_download(ADAPTER, revision=ADAPTER_REVISION, allow_patterns=list(FILES))
    code.attach_delta_mem(lm, code.HFDeltaMemConfig.from_pretrained(adapter))
    code.load_delta_mem_adapter(lm, adapter)
    return tokenizer, DeltaMem(lm, code)


def setting_of(bench: Bench) -> str:
    """Returns the setting of a benchmark: "document" (`DOCUMENT`) or "window"."""
    return "document" if bench.name in DOCUMENT else "window"


def turns(tokenizer: PreTrainedTokenizerBase, system: str, text: str) -> list[int]:
    """Returns the token ids of a write: a system turn and one user turn with the text."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": text}]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return encode(tokenizer, rendered)


def inputs(
    cfg: HarnessConfig, tokenizer: PreTrainedTokenizerBase, bench: Bench, sample: Sample
) -> tuple[list[int], str]:
    """Returns the tokens that go to the state, and the context of the prompt of a sample."""
    system = benchmarks.prompt(sample, "", thinking=bench.thinking)[0]
    if system["role"] != "system":
        raise ValueError(f"{sample.bench}: the prompt has no system turn first.")
    if setting_of(bench) == "document":
        return turns(tokenizer, system["content"], sample.context.strip()), ""
    ids = encode(tokenizer, sample.context)
    start = max(len(ids) - cfg.window, 0)
    recent = tokenizer.decode(ids[start:])
    if start == 0:
        return [], recent
    return turns(tokenizer, system["content"], tokenizer.decode(ids[:start])), recent


def answers(
    memory: Memory,
    tokenizer: PreTrainedTokenizerBase,
    bench: Bench,
    cfg: HarnessConfig,
    samples: list[Sample],
    ends: tuple[int, ...],
) -> Iterator[dict]:
    """Writes one input to an empty state, then answers each of its samples."""
    begin = time.perf_counter()
    ids, context = inputs(cfg, tokenizer, bench, samples[0])
    memory.reset()
    writes = memory.write(ids)
    share = (time.perf_counter() - begin) / len(samples)
    limit = cfg.answer_of(bench)
    for sample in samples:
        start = time.perf_counter()
        prompt = ask(tokenizer, bench, sample, context)
        out = memory.answer(prompt, ends, limit)
        text = tokenizer.decode(out, skip_special_tokens=True)
        if opened(tokenizer, prompt):
            text = THINK + text
        row = row_fields(sample) | {"method": METHOD, "setting": setting_of(bench)}
        row |= {"answer": text, "answer_tokens": len(out), "capped": len(out) == limit}
        row |= {"prompt_tokens": len(prompt), "written": len(ids), "writes": writes}
        row["seconds"] = share + time.perf_counter() - start
        yield row | benchmarks.score(sample, text)


def run(
    bench: Bench,
    cfg: HarnessConfig,
    loaded: Callable[[], tuple[PreTrainedTokenizerBase, Memory]],
    shard: int = 0,
    shards: int = 1,
) -> int:
    """Answers the samples of one benchmark that the shard of this process has not done."""
    path = result_file(cfg, bench, METHOD, shard, shards)
    repair(path)
    finished = done_in_dir(path.parent, METHOD)
    docs = {}
    for sample in mine(benchmarks.load(bench, cfg), shard, shards):
        if sample.id not in finished:
            docs.setdefault(sample.doc, []).append(sample)
    if not docs:
        return 0
    tokenizer, memory = loaded()
    ends = tuple(encode(tokenizer, end)[0] for end in ENDS)
    new = 0
    for samples in docs.values():
        for row in answers(memory, tokenizer, bench, cfg, samples, ends):
            append_rows(path, [row])
            new += 1
    return new


def benches_of(cfg: HarnessConfig) -> list[Bench]:
    """Returns the benchmarks of the plan that δ-mem runs on."""
    found = []
    for bench in cfg.benches:
        if METHOD not in cfg.methods_of(bench):
            continue
        model = cfg.model_of(bench)[0]
        if model != MODEL or bench.temperature > 0:
            skipped = {"bench": bench.name, "method": METHOD, "skipped": model}
            print(json.dumps(skipped | {"temperature": bench.temperature}), flush=True)
            continue
        found.append(bench)
    return found


def main(cfg: HarnessConfig | None = None) -> None:
    """Runs δ-mem on each benchmark of the plan that has it."""
    cfg = cfg or HarnessConfig()
    benches = benches_of(cfg)
    if not benches:
        print(json.dumps({"plan": cfg.plan, "method": METHOD, "benches": 0}), flush=True)
        return
    shard, shards = shard_of()
    loaders = {}
    for bench in benches:
        key = cfg.model_of(bench)
        if key not in loaders:
            loaders[key] = functools.cache(functools.partial(load, cfg, *key))
        new = run(bench, cfg, loaders[key], shard, shards)
        print(json.dumps({"bench": bench.name, "method": METHOD, "new_rows": new}), flush=True)


if __name__ == "__main__":
    main()
