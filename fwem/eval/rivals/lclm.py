"""LCLM 16x (Li et al., arXiv 2606.09659) in the harness."""

import contextlib
import importlib
import io
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from einops import rearrange
from huggingface_hub import snapshot_download
from transformers import PreTrainedTokenizerBase

from fwem.eval import benchmarks
from fwem.eval.baselines import THINK, encode, mine, opened, repair, result_file, shard_of
from fwem.eval.config import Bench, HarnessConfig
from fwem.eval.sample import Sample, append_rows, done_in_dir, row_fields
from fwem.format import ENDS

METHOD = "lclm"
REPO = "LCLM"
COMMIT = "45de65087d910c7d6e5e478e0930a716c34d4d10"
WEIGHTS = "latent-context/0.6b-4b-LCLM-16x"
WEIGHTS_REVISION = "a239dbb8ee5160f62f0d97bd572e979aaf4fc7c1"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
ENCODE_BATCH = 64
MAX_MEMORY = 2_000_000


def commit_of(root: Path) -> str:
    """Returns the HEAD commit of a clone, or 'unknown'."""
    found = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return found.stdout.strip() or "unknown"


def code(repo: Path) -> SimpleNamespace:
    """Imports LCLM's HuggingFace inference loader from the clone."""
    if not (repo / "inference" / "hf.py").is_file():
        raise FileNotFoundError(
            f"No clone of LeonLixyz/LCLM at {repo}. Clone it into `HarnessConfig.repos` first."
        )
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    hf = importlib.import_module("inference.hf")
    return SimpleNamespace(load_model=hf.load_model)


def fetch() -> str:
    """Returns the local cache directory of `WEIGHTS` at `WEIGHTS_REVISION`."""
    return snapshot_download(WEIGHTS, revision=WEIGHTS_REVISION)


def load(
    their: SimpleNamespace, repo: Path
) -> tuple[torch.nn.Module, PreTrainedTokenizerBase, object]:
    """Loads the self-contained LCLM 16x checkpoint in bf16."""
    line = {"method": METHOD, "code": commit_of(repo), "checked": COMMIT}
    print(json.dumps(line | {"weights": WEIGHTS, "revision": WEIGHTS_REVISION}), flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
    path = fetch()
    with contextlib.redirect_stdout(io.StringIO()):
        model, tok, processor = their.load_model(
            path, device=device, max_memory_length=MAX_MEMORY, dtype="bf16"
        )
    model.encoder.max_encode_batch_size = ENCODE_BATCH
    model.eval()
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    return model, tok, processor


@torch.inference_mode()
def encode_doc(model: torch.nn.Module, context: str) -> tuple[torch.Tensor | None, int]:
    """Compresses one document into projected latent embeddings once."""
    text = context.strip()
    if not text:
        return None, 0
    embed_tok = model.encoder.embed_tokenizer
    mem_ids = embed_tok.encode(text, add_special_tokens=False)
    if not mem_ids:
        return None, 0
    latents = model._process_latent_embeddings([mem_ids])[0]
    return latents, len(mem_ids)


def placeholder_of(processor: object, count: int) -> str:
    """Returns `<|memory_start|>` + `count` `<|memory|>` tokens + `<|memory_end|>`."""
    return f"{processor.memory_start}{processor.memory_placeholder * count}{processor.memory_end}"


@torch.inference_mode()
def answer(
    model: torch.nn.Module,
    tok: PreTrainedTokenizerBase,
    processor: object,
    bench: Bench,
    sample: Sample,
    cfg: HarnessConfig,
    ends: tuple[int, ...],
    latents: torch.Tensor | None,
) -> dict:
    """Splices precomputed document latents into one prompt and decodes greedily."""
    start = time.perf_counter()
    device = next(model.decoder.parameters()).device
    dtype = next(model.decoder.parameters()).dtype
    n_latents = 0 if latents is None else int(latents.shape[0])
    slot = placeholder_of(processor, n_latents) if n_latents else ""

    messages = benchmarks.prompt(sample, slot, thinking=bench.thinking)
    rendered = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=bench.thinking
    )
    ids = encode(tok, rendered)
    input_ids = rearrange(torch.tensor(ids, dtype=torch.long, device=device), "t -> 1 t")
    embeds = model.decoder.get_input_embeddings()(input_ids).to(dtype).clone()

    if latents is not None:
        spans = processor._find_all_memory_token_positions(input_ids[0], [n_latents])
        if len(spans) != 1 or spans[0][1] - spans[0][0] != n_latents:
            raise ValueError(f"{sample.id}: expected one span of {n_latents} latents, got {spans}")
        begin, finish = spans[0]
        embeds[0, begin:finish] = latents.to(device=device, dtype=dtype)

    limit = cfg.answer_of(bench)
    mask = torch.ones_like(input_ids)
    out = model.decoder.generate(
        inputs_embeds=embeds,
        attention_mask=mask,
        do_sample=False,
        max_new_tokens=limit,
        eos_token_id=list(ends),
        pad_token_id=tok.pad_token_id,
    )
    made = out[0].tolist()
    stop = next((n for n, token in enumerate(made) if token in ends), len(made))
    made = made[:stop]
    text = tok.decode(made, skip_special_tokens=True)
    if opened(tok, ids):
        text = THINK + text
    row = row_fields(sample) | {"method": METHOD, "answer": text}
    row |= {"answer_tokens": len(made), "capped": len(made) == limit, "prompt_tokens": len(ids)}
    row["seconds"] = time.perf_counter() - start
    return row | benchmarks.score(sample, text)


def run(
    bench: Bench,
    cfg: HarnessConfig,
    model: torch.nn.Module,
    tok: PreTrainedTokenizerBase,
    processor: object,
) -> int:
    """Runs LCLM 16x on the unfinished shard samples of one benchmark."""
    shard, shards = shard_of()
    path = result_file(cfg, bench, METHOD, shard, shards)
    repair(path)
    finished = done_in_dir(path.parent, METHOD)
    ends = tuple(encode(tok, end)[0] for end in ENDS)
    docs: dict[str, list[Sample]] = {}
    for sample in mine(benchmarks.load(bench, cfg), shard, shards):
        if sample.id not in finished:
            docs.setdefault(sample.doc, []).append(sample)
    new = 0
    for samples in docs.values():
        start = time.perf_counter()
        latents, embed_tokens = encode_doc(model, samples[0].context)
        spent = time.perf_counter() - start
        n_latents = 0 if latents is None else int(latents.shape[0])
        for sample in samples:
            row = answer(model, tok, processor, bench, sample, cfg, ends, latents)
            row |= {"embed_tokens": embed_tokens, "latents": n_latents, "write_seconds": spent}
            row["seconds"] += spent / len(samples)
            append_rows(path, [row])
            new += 1
    return new


def benches_of(cfg: HarnessConfig) -> list[Bench]:
    """Returns greedy benchmarks of `MODEL` that request `METHOD`."""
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
    """Runs LCLM 16x on every eligible benchmark of the plan."""
    cfg = cfg or HarnessConfig()
    benches = benches_of(cfg)
    if not benches:
        print(json.dumps({"plan": cfg.plan, "method": METHOD, "benches": 0}), flush=True)
        return
    repo = cfg.repos / REPO
    their = code(repo)
    model, tok, processor = load(their, repo)
    for bench in benches:
        new = run(bench, cfg, model, tok, processor)
        print(json.dumps({"bench": bench.name, "method": METHOD, "new_rows": new}), flush=True)


if __name__ == "__main__":
    main()
