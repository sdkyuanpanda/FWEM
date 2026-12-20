"""Attention Matching (Zweiger et al., arXiv 2602.16284) in the harness."""

import contextlib
import hashlib
import importlib
import io
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import torch
from einops import rearrange
from transformers import AutoTokenizer, DynamicCache, PreTrainedTokenizerBase

from fwem.eval import benchmarks
from fwem.eval.baselines import THINK, encode, mine, opened, repair, result_file, shard_of
from fwem.eval.config import Bench, HarnessConfig
from fwem.eval.sample import Sample, append_rows, done_in_dir, row_fields
from fwem.format import ENDS

METHOD = "am"
REPO = "compaction"
COMMIT = "2020f6d37940fe013e7e7f1ebf409e5d107c5670"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
BUDGET = "head_budget_optimization/head_budgets/Qwen3-4B-Instruct-2507/optimized_agnostic.json"
RATIO = 0.02
CHUNK = 8192
PREFILL_CHUNK = 4096
MAX_TOKENS = 262144
ALGORITHM = {
    "algorithm": "highest_attention_keys",
    "score_method": "rms",
    "nnls_iters": 2,
    "nnls_lower_bound": math.exp(-3),
    "nnls_upper_bound": math.exp(3),
    "c2_method": "lsq",
    "max_ratio_per_head": 0.75,
}
MAX_QUERIES = 50000


def commit_of(root: Path) -> str:
    """Returns the HEAD commit of a clone, or 'unknown'."""
    found = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return found.stdout.strip() or "unknown"


def patch_compaction(alg_mod: object) -> None:
    """Guards `HighestAttentionKeysCompaction` when a tiny tail chunk gets `t > K.shape[0]`."""
    cls = alg_mod.HighestAttentionKeysCompaction
    orig = cls.compute_compacted_cache
    if getattr(orig, "_fwem_clamped", False):
        return

    def safe_compute_compacted_cache(
        self: object,
        K: torch.Tensor,  # noqa: N803
        V: torch.Tensor,  # noqa: N803
        queries: torch.Tensor,
        t: int,
        attention_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
        seq = int(K.shape[0])
        if seq == 0 or t <= 0:
            return (
                K.new_zeros((0, K.shape[1])),
                K.new_zeros((0,)),
                V.new_zeros((0, V.shape[1])),
                [],
            )
        if t <= seq:
            return orig(self, K, V, queries, t, attention_bias=attention_bias)
        if attention_bias is not None:
            return orig(self, K, V, queries, seq, attention_bias=attention_bias)
        return K.clone(), K.new_zeros((seq,)), V.clone(), list(range(seq))

    safe_compute_compacted_cache._fwem_clamped = True  # type: ignore[attr-defined]
    cls.compute_compacted_cache = safe_compute_compacted_cache


def code(repo: Path) -> SimpleNamespace:
    """Imports the Attention Matching modules from the clone."""
    if not (repo / "models" / "qwen3" / "modeling_qwen3.py").is_file():
        raise FileNotFoundError(
            f"No clone of adamzweiger/compaction at {repo}. "
            "Clone it into `HarnessConfig.repos` first."
        )
    if not (repo / BUDGET).is_file():
        raise FileNotFoundError(f"Missing per-head budget file {repo / BUDGET}.")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    alg_mod = importlib.import_module("compaction.algorithms.highest_attention_keys")
    patch_compaction(alg_mod)
    return SimpleNamespace(
        qwen3=importlib.import_module("models.qwen3"),
        cache=importlib.import_module("models.cache"),
        generate=importlib.import_module("models.generate"),
        utils=importlib.import_module("evaluation.utils"),
        registry=importlib.import_module("compaction.compaction_methods.registry"),
        query_config=importlib.import_module("compaction.query_generation.config"),
        specs=importlib.import_module("compaction.query_generation.conversation_specs"),
    )


def load(
    their: SimpleNamespace, repo: Path, revision: str | None
) -> tuple[PreTrainedTokenizerBase, torch.nn.Module]:
    """Loads `MODEL` with their custom Qwen3 cache support in bf16 with SDPA."""
    line = {"method": METHOD, "code": commit_of(repo), "checked": COMMIT}
    print(json.dumps(line | {"model": MODEL, "revision": revision, "ratio": RATIO}), flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    tok = AutoTokenizer.from_pretrained(MODEL, revision=revision)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    lm = their.qwen3.Qwen3ForCausalLM.from_pretrained(
        MODEL, revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    return tok, lm.to(device).eval()


def _split_prompt(bench: Bench, sample: Sample) -> tuple[dict, str, str, str]:
    """Splits a prompt into system turn, prefix user content, article, and question turn."""
    marker = "__FWEM_AM_CTX__"
    while marker in sample.context or marker in sample.question:
        marker += "_"
    msgs = benchmarks.prompt(sample, marker, thinking=bench.thinking)
    system = msgs[0]
    if system["role"] != "system":
        raise ValueError(f"{sample.bench}: the prompt has no system turn first.")
    article = sample.context.strip()
    if len(msgs) >= 3:
        return system, article, article, msgs[-1]["content"]
    user_text = msgs[-1]["content"]
    if marker not in user_text:
        raise ValueError(f"{sample.bench}: prompt omitted context marker.")
    before, after = user_text.split(marker, 1)
    if before.endswith(" "):
        before = before[:-1] + "\n"
    tail = ""
    if after.startswith("\n</context>"):
        tail = "\n</context>"
        after = after[len(tail) :]
    return system, f"{before}{article}{tail}", article, after.lstrip("\n")


def format_context(tok: PreTrainedTokenizerBase, bench: Bench, sample: Sample) -> tuple[str, str]:
    """Builds the chat-formatted prefix holding the system prompt and the document."""
    system, prefix, article, _ = _split_prompt(bench, sample)
    messages = [
        {"role": "system", "content": system["content"]},
        {"role": "user", "content": prefix},
    ]
    formatted = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
    )
    return formatted, article


def format_question(tok: PreTrainedTokenizerBase, bench: Bench, sample: Sample) -> str:
    """Builds the chat-formatted question suffix appended after the compacted prefix."""
    _, _, _, question = _split_prompt(bench, sample)
    return tok.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=bench.thinking,
    )


def repeat_query_config(their: SimpleNamespace) -> object:
    """Builds their `repeat` self-study query config (prefill only, no vLLM)."""
    cfg = their.query_config
    spec = their.specs.repeat_specs([("repeat", 1)])
    method = cfg.QueryMethodConfig(
        method="self_study", fraction=1.0, config=cfg.SelfStudyConfig(conversation_specs=spec)
    )
    return cfg.QueryConfig(
        method_configs=[method], max_query_vectors_per_kv_head=MAX_QUERIES, verbose=False
    )


@torch.inference_mode()
def compact(
    their: SimpleNamespace,
    lm: torch.nn.Module,
    tok: PreTrainedTokenizerBase,
    repo: Path,
    formatted: str,
    article: str,
) -> tuple[tuple, int, int, int]:
    """Prefills a document prefix and compacts its KV cache at `RATIO`."""
    device = next(lm.parameters()).device
    ids = encode(tok, formatted)
    seq_len = len(ids)
    input_ids = rearrange(torch.tensor(ids, dtype=torch.long, device=device), "t -> 1 t")
    indices = their.utils.compute_article_indices(tok, formatted, article)
    article_tokens = len(indices)

    cache = DynamicCache()
    out = their.generate.chunked_prefill(
        lm, input_ids=input_ids, past_key_values=cache, chunk_size=PREFILL_CHUNK
    )
    past = out.past_key_values
    del out, input_ids

    kwargs = dict(ALGORITHM) | {"precomputed_budget_path": str(repo / BUDGET)}
    if article_tokens > CHUNK:
        kwargs |= {"chunking": "fixed", "chunk_size": CHUNK, "use_kv_based": True}
    method = their.registry.get_compaction_method("AM-HighestAttnKeys", method_kwargs=kwargs)
    query_cfg = repeat_query_config(their)

    target_article = max(1, int(round(article_tokens * RATIO)))
    target_total = target_article + (seq_len - article_tokens)
    with contextlib.redirect_stdout(io.StringIO()):
        compacted, stats = method.compact_kv_cache(
            past_key_values=past,
            target_size=target_total,
            indices=indices,
            query_config=query_cfg,
            model=lm,
            tokenizer=tok,
            formatted_context=formatted,
            compute_stats=False,
        )
    compacted_tokens = round(sum(layer[0].shape[-2] for layer in compacted) / len(compacted))
    del stats, method, past, cache
    return compacted, seq_len, article_tokens, compacted_tokens


@torch.inference_mode()
def answer(
    their: SimpleNamespace,
    lm: torch.nn.Module,
    tok: PreTrainedTokenizerBase,
    bench: Bench,
    sample: Sample,
    cfg: HarnessConfig,
    ends: tuple[int, ...],
    compacted: tuple,
    seq_len: int,
) -> dict:
    """Answers one sample greedily from a compacted KV prefix and scores it."""
    start = time.perf_counter()
    device = next(lm.parameters()).device
    dtype = next(lm.parameters()).dtype
    prompt_str = format_question(tok, bench, sample)
    ids = encode(tok, prompt_str)
    limit = cfg.answer_of(bench)

    moved = tuple(
        (
            c1.to(device=device, dtype=dtype),
            beta.to(device=device, dtype=dtype),
            c2.to(device=device, dtype=dtype),
        )
        for c1, beta, c2 in compacted
    )
    cache = their.cache.CompactedPrefixCache(moved, original_seq_len=seq_len, clone=True)
    past_len = cache.get_seq_length()
    input_ids = rearrange(torch.tensor(ids, dtype=torch.long, device=device), "t -> 1 t")
    mask = torch.ones((1, past_len + len(ids)), dtype=torch.long, device=device)
    cache_pos = torch.arange(past_len, past_len + len(ids), dtype=torch.long, device=device)

    out = lm.generate(
        input_ids=input_ids,
        attention_mask=mask,
        past_key_values=cache,
        cache_position=cache_pos,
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


def fits(
    tok: PreTrainedTokenizerBase,
    bench: Bench,
    samples: list[Sample],
    cfg: HarnessConfig,
    formatted: str,
) -> bool:
    """Returns True if the prefix, every question, and the answer budget fit in `MAX_TOKENS`."""
    if any(sample.meta.get("bin", 0) > MAX_TOKENS for sample in samples):
        return False
    prefix_len = len(encode(tok, formatted))
    limit = cfg.answer_of(bench)
    max_q = max(len(encode(tok, format_question(tok, bench, sample))) for sample in samples)
    return prefix_len + max_q + limit <= MAX_TOKENS


def _claim_order(
    items: list[tuple[str, list[Sample]]], shard: int, shards: int
) -> list[tuple[str, list[Sample]]]:
    """Orders docs so `shard` tries its strided slice first, then steals around the ring."""
    ordered: list[tuple[str, list[Sample]]] = []
    for offset in range(shards):
        ordered.extend(items[(shard + offset) % shards :: shards])
    return ordered


def _claim_doc(claim_dir: Path, doc: str, shard: int) -> bool:
    """Atomically claims `doc` for `shard` inside `claim_dir`. Returns False if already taken."""
    digest = hashlib.sha256(doc.encode("utf-8")).hexdigest()[:32]
    claim = claim_dir / f"{digest}.claim"
    try:
        fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    try:
        os.write(fd, f"{shard}:{os.getpid()}\n".encode("ascii"))
    finally:
        os.close(fd)
    return True


def run(
    bench: Bench,
    cfg: HarnessConfig,
    their: SimpleNamespace,
    lm: torch.nn.Module,
    tok: PreTrainedTokenizerBase,
    repo: Path,
    should_stop: Callable[[], bool] | None = None,
) -> int:
    """Runs Attention Matching on the unfinished shard samples of one benchmark."""
    shard, shards = shard_of()
    path = result_file(cfg, bench, METHOD, shard, shards)
    repair(path)
    finished = done_in_dir(path.parent, METHOD)
    ends = tuple(encode(tok, end)[0] for end in ENDS)
    run_id = os.environ.get("FWEM_RUN_ID", "").strip()
    steal = shards > 1 and bool(run_id)
    loaded = benchmarks.load(bench, cfg)
    selected = loaded if steal else mine(loaded, shard, shards)
    docs: dict[str, list[Sample]] = {}
    for sample in selected:
        if str(sample.id) not in finished and sample.meta.get("bin", 0) <= MAX_TOKENS:
            docs.setdefault(sample.doc, []).append(sample)
    items = list(docs.items())
    claim_dir: Path | None = None
    if steal and items:
        safe_id = "".join(c if c.isalnum() or c in "._-" else "_" for c in run_id)
        claim_dir = cfg.out / cfg.plan / ".claims" / f"{METHOD}-{safe_id}" / bench.name
        claim_dir.mkdir(parents=True, exist_ok=True)
        items = _claim_order(items, shard, shards)
    new = 0
    for doc, samples in items:
        if should_stop is not None and should_stop():
            break
        if claim_dir is not None and not _claim_doc(claim_dir, doc, shard):
            continue
        formatted, article = format_context(tok, bench, samples[0])
        if not fits(tok, bench, samples, cfg, formatted):
            continue
        compacted = None
        try:
            start = time.perf_counter()
            compacted, seq_len, article_tokens, compacted_tokens = compact(
                their, lm, tok, repo, formatted, article
            )
            spent = time.perf_counter() - start
            for idx, sample in enumerate(samples):
                if idx > 0 and should_stop is not None and should_stop():
                    break
                row = answer(their, lm, tok, bench, sample, cfg, ends, compacted, seq_len)
                row |= {
                    "article_tokens": article_tokens,
                    "compacted_tokens": compacted_tokens,
                    "write_seconds": spent,
                }
                row["seconds"] += spent / len(samples)
                append_rows(path, [row])
                new += 1
            if spent >= 30.0 or (new > 0 and new % 25 == 0):
                progress = {
                    "bench": bench.name,
                    "method": METHOD,
                    "shard": shard,
                    "new_rows": new,
                    "write_seconds": round(spent, 1),
                }
                print(json.dumps(progress), flush=True)
        finally:
            del compacted
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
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
    """Runs Attention Matching on every eligible benchmark of the plan."""
    cfg = cfg or HarnessConfig()
    benches = benches_of(cfg)
    if not benches:
        print(json.dumps({"plan": cfg.plan, "method": METHOD, "benches": 0}), flush=True)
        return
    revisions = {cfg.model_of(bench)[1] for bench in benches}
    if len(revisions) > 1:
        found = sorted(revisions, key=str)
        raise ValueError(f"{MODEL}: the benches of plan {cfg.plan} ask for revisions {found}.")
    revision = revisions.pop()
    repo = cfg.repos / REPO
    their = code(repo)
    tok, lm = load(their, repo, revision)

    stop = False

    def _on_term(_signum: int, _frame: object) -> None:
        nonlocal stop
        stop = True

    installed_term = False
    prev_term = None
    if threading.current_thread() is threading.main_thread():
        prev_term = signal.signal(signal.SIGTERM, _on_term)
        installed_term = True
    try:
        for bench in benches:
            if stop:
                break
            new = run(bench, cfg, their, lm, tok, repo, should_stop=lambda: stop)
            print(json.dumps({"bench": bench.name, "method": METHOD, "new_rows": new}), flush=True)
            if stop:
                shard, _ = shard_of()
                print(
                    json.dumps({"bench": bench.name, "shard": shard, "stopped": "SIGTERM"}),
                    flush=True,
                )
                break
    finally:
        if installed_term:
            signal.signal(signal.SIGTERM, prev_term)


if __name__ == "__main__":
    main()
