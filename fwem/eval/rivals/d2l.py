"""Doc-to-LoRA in the harness, with its own code and its released weights."""

import contextlib
import functools
import io
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from huggingface_hub import hf_hub_download
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from fwem.eval import benchmarks
from fwem.eval.baselines import THINK, ask, encode, mine, opened, repair, result_file, shard_of
from fwem.eval.config import Bench, HarnessConfig
from fwem.eval.sample import Sample, append_rows, done_in_dir, row_fields
from fwem.format import ENDS

METHOD = "d2l"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
WEIGHTS = "SakanaAI/doc-to-lora"
WEIGHTS_REVISION = "7514da3cf18439265aef805f2a00170199e44456"
CHECKPOINT = "qwen_4b_d2l/checkpoint-20000/pytorch_model.bin"
CHUNK = 8192
GROUP = 8


def code(repo: Path) -> SimpleNamespace:
    """Imports the parts of their code that this script calls, from the clone."""
    src = repo / "src"
    if not (src / "ctx_to_lora").is_dir():
        raise FileNotFoundError(
            f"No clone of Doc-to-LoRA at {repo}. Clone it into `HarnessConfig.repos` first."
        )
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from ctx_to_lora.data import processing
    from ctx_to_lora.modeling import hypernet

    return SimpleNamespace(
        tokenize=processing.tokenize_ctx_text,
        split=processing.split_too_long_ctx,
        hypernet=hypernet,
    )


def fetch() -> str:
    """Returns the path of the checkpoint in the HF cache. Gets it first if it is not there."""
    return hf_hub_download(WEIGHTS, CHECKPOINT, revision=WEIGHTS_REVISION)


def load(their: SimpleNamespace, revision: str | None) -> torch.nn.Module:
    """Loads their model: the LM, its 4-bit copy, and the hypernetwork of the checkpoint."""
    hypernet = their.hypernet
    state = torch.load(fetch(), map_location="cuda", weights_only=False)
    pinned = {"revision": revision}
    loader = functools.partial(hypernet.get_model, model_kwargs=pinned)
    with mock.patch.object(hypernet, "get_model", loader):
        model = hypernet.ModulatedPretrainedModel.from_state_dict(
            state,
            train=False,
            base_model_kwargs=pinned,
            use_flash_attn=True,
            use_sequence_packing=False,
        )
    model.enable_iterative_mode(True)
    return model.eval()


def split(their: SimpleNamespace, tok: PreTrainedTokenizerBase, context: str) -> list[list[int]]:
    """Returns the chunks of a document as their evaluation makes them."""
    ids = their.tokenize({"context": [context]}, tok)["ctx_ids"][0]
    made = their.split(
        {"ctx_ids": ids},
        model_name_or_path=MODEL,
        num_chunk_probs=None,
        max_chunk_len=CHUNK,
        min_chunk_len=-1,
        max_num_split=None,
        is_train=False,
    )
    return made["ctx_ids"]


@torch.inference_mode()
def write(lm: torch.nn.Module, chunks: list[list[int]]) -> dict:
    """Returns the LoRA of each chunk of a document. Each call reads `GROUP` chunks."""
    parts = []
    for first in range(0, len(chunks), GROUP):
        group = [torch.tensor(ids) for ids in chunks[first : first + GROUP]]
        ids = pad_sequence(group, batch_first=True, padding_value=0)
        mask = pad_sequence([torch.ones_like(x) for x in group], batch_first=True)
        parts.append(lm.generate_weights(ids.to(lm.device), mask.to(lm.device))[0])
    loras = {}
    for name in parts[0]:
        loras[name] = {key: torch.cat([part[name][key] for part in parts]) for key in ("A", "B")}
    return loras


@torch.inference_mode()
def answer(
    lm: torch.nn.Module,
    tok: PreTrainedTokenizerBase,
    bench: Bench,
    sample: Sample,
    cfg: HarnessConfig,
    ends: tuple[int, ...],
    loras: dict,
) -> dict:
    """Answers one sample with the LoRA of its document, and scores the answer."""
    start = time.perf_counter()
    ids = ask(tok, bench, sample, "")
    limit = cfg.answer_of(bench)
    prompt = torch.tensor([ids], device=lm.device)
    chunks = next(iter(loras.values()))["A"].shape[0]
    lm.generated_loras = loras
    with contextlib.redirect_stdout(io.StringIO()):
        out = lm.generate(
            n_ctx_chunks=torch.tensor([chunks], device=lm.device),
            input_ids=prompt,
            attention_mask=torch.ones_like(prompt),
            do_sample=False,
            max_new_tokens=limit,
            eos_token_id=list(ends),
            pad_token_id=tok.pad_token_id,
        )
    made = out[0, len(ids) :].tolist()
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
    their: SimpleNamespace,
    lm: torch.nn.Module,
    tok: PreTrainedTokenizerBase,
) -> int:
    """Answers the samples of one benchmark that the shard of this process has not done."""
    shard, shards = shard_of()
    path = result_file(cfg, bench, METHOD, shard, shards)
    repair(path)
    finished = done_in_dir(path.parent, METHOD)
    ends = tuple(encode(tok, end)[0] for end in ENDS)
    docs = {}
    for sample in mine(benchmarks.load(bench, cfg), shard, shards):
        if sample.id not in finished:
            docs.setdefault(sample.doc, []).append(sample)
    new = 0
    for samples in docs.values():
        start = time.perf_counter()
        chunks = split(their, tok, samples[0].context)
        loras = write(lm, chunks)
        spent = time.perf_counter() - start
        for sample in samples:
            row = answer(lm, tok, bench, sample, cfg, ends, loras)
            row |= {"chunks": len(chunks), "write_seconds": spent}
            row["seconds"] += spent / len(samples)
            append_rows(path, [row])
            new += 1
    return new


def main(cfg: HarnessConfig | None = None) -> None:
    """Runs Doc-to-LoRA on each benchmark of the plan that has it."""
    cfg = cfg or HarnessConfig()
    benches = []
    for bench in cfg.benches:
        if METHOD not in cfg.methods_of(bench):
            continue
        model = cfg.model_of(bench)[0]
        if model != MODEL or bench.temperature > 0:
            skipped = {"bench": bench.name, "method": METHOD, "skipped": model}
            print(json.dumps(skipped | {"temperature": bench.temperature}), flush=True)
            continue
        benches.append(bench)
    if not benches:
        print(json.dumps({"plan": cfg.plan, "method": METHOD, "benches": 0}), flush=True)
        return
    revisions = {cfg.model_of(bench)[1] for bench in benches}
    if len(revisions) > 1:
        found = sorted(revisions, key=str)
        raise ValueError(f"{MODEL}: the benches of plan {cfg.plan} ask for revisions {found}.")
    revision = revisions.pop()
    their = code(cfg.repos / "doc-to-lora")
    tok = AutoTokenizer.from_pretrained(MODEL, revision=revision)
    lm = load(their, revision)
    for bench in benches:
        new = run(bench, cfg, their, lm, tok)
        print(json.dumps({"bench": bench.name, "method": METHOD, "new_rows": new}), flush=True)


if __name__ == "__main__":
    main()
