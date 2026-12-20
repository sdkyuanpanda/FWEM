"""Peak memory, prefill/write time, and decode latency of the 4B external baselines."""

from __future__ import annotations

import contextlib
import csv
import gc
import io
import json
import os
import statistics
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

from fwem.eval.config import RIVAL_LM, RIVAL_REVISION, HarnessConfig

COLUMNS = (
    "method",
    "context_len",
    "regime",
    "peak_gb",
    "write_s",
    "prompt_prefill_s",
    "total_prefill_s",
    "prefill_s_per_1k",
    "decode_ms_per_token",
    "notes",
)
WRITE_COLUMNS = (
    "method",
    "bench",
    "docs",
    "mean_write_s",
    "median_write_s",
    "mean_tokens",
)

K = 1024
DECODE = 64
WARMUP = 2 * K
PREFILL_CHUNK = 4 * K
NATIVE = 256 * K
LENGTHS: dict[str, tuple[int, ...]] = {
    "full": (6 * K, 64 * K, NATIVE, 512 * K),
    "deltamem": (6 * K, 64 * K, 512 * K, 1024 * K),
    "d2l": (6 * K, 64 * K, 512 * K, 1024 * K),
    "lclm": (6 * K, 64 * K, 512 * K, 1024 * K),
    "am": (6 * K, 64 * K, 128 * K, 250 * K),
}
SENTENCE = (
    "The researcher reviewed the archival report and noted the key findings from each section. "
)
SYSTEM = "You are a helpful assistant."
QUESTION = (
    "Summarize the main factual conclusion from the archival report in a concise paragraph "
    "without omitting key details."
)


def clock(device: object) -> float:
    """Synchronizes CUDA if active and returns monotonic wall-clock seconds."""
    import torch

    if getattr(device, "type", str(device)) == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def reset_gpu(device: object) -> None:
    """Frees cached GPU memory and resets peak allocation counters."""
    import torch

    gc.collect()
    if getattr(device, "type", str(device)) == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def peak_gb(device: object) -> float | str:
    """Returns peak GPU allocated memory in decimal GB (1e9 bytes), matching fwem/eval/cost.py."""
    import torch

    if getattr(device, "type", str(device)) != "cuda":
        return ""
    return round(torch.cuda.max_memory_allocated(device) / 1e9, 2)


def make_text(tok: object, target_tokens: int) -> str:
    """Builds natural English text of approximately `target_tokens` tokens."""
    unit = tok.encode(SENTENCE, add_special_tokens=False)
    repeats = max(1, (target_tokens // max(len(unit), 1)) + 2)
    ids = (unit * repeats)[:target_tokens]
    return tok.decode(ids, skip_special_tokens=True).strip()


def load_rows(path: Path) -> list[dict]:
    """Loads existing CSV rows from `path`, or returns an empty list if absent."""
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save_rows(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    """Atomically writes `rows` to `path` with header `columns`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, columns, restval="")
    writer.writeheader()
    writer.writerows(rows)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(buf.getvalue())
    os.replace(tmp, path)


def done_keys(rows: list[dict]) -> set[tuple[str, int]]:
    """Returns `(method, context_len)` keys already recorded in `rows`."""
    return {(str(r["method"]), int(r["context_len"])) for r in rows}


def make_row(
    method: str,
    length: int,
    regime: str,
    gb: float | str,
    write_s: float,
    prompt_prefill_s: float,
    decode_ms: float,
    notes: str,
) -> dict:
    """Formats one standardized cost row matching `COLUMNS`."""
    total_prefill = write_s + prompt_prefill_s
    return {
        "method": method,
        "context_len": length,
        "regime": regime,
        "peak_gb": gb,
        "write_s": round(write_s, 4),
        "prompt_prefill_s": round(prompt_prefill_s, 4),
        "total_prefill_s": round(total_prefill, 4),
        "prefill_s_per_1k": round(total_prefill * K / length, 4),
        "decode_ms_per_token": round(decode_ms, 2),
        "notes": notes,
    }


def oom_row(method: str, length: int, regime: str, err: Exception) -> dict:
    """Returns an out-of-memory placeholder row."""
    return {
        "method": method,
        "context_len": length,
        "regime": regime,
        "peak_gb": "",
        "write_s": "",
        "prompt_prefill_s": "",
        "total_prefill_s": "",
        "prefill_s_per_1k": "",
        "decode_ms_per_token": "",
        "notes": f"out of memory: {type(err).__name__}",
    }


def _decode_split(
    run_generate: Callable[[int], int], device: object, steps: int = DECODE
) -> tuple[float, float, int]:
    """Separates prompt prefill from autoregressive decode via 1-step vs (steps+1)-step calls."""
    t0 = clock(device)
    n1 = int(run_generate(1))
    t1 = clock(device)
    dur_1 = t1 - t0

    t2 = clock(device)
    n_long = int(run_generate(steps + 1))
    t3 = clock(device)
    dur_long = t3 - t2

    measured = max(n_long - n1, 1)
    decode_s_tok = max(dur_long - dur_1, 0.0) / measured
    prompt_prefill_s = max(dur_1 - decode_s_tok, 0.0)
    return prompt_prefill_s, decode_s_tok * 1000.0, measured


def _measure_full(cfg: HarnessConfig, rows: list[dict], path: Path) -> None:
    """Profiles full-context Qwen3-4B-Instruct-2507 (native 262K cap, SDPA, bf16)."""
    del cfg
    import torch
    from einops import rearrange
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    done = done_keys(rows)
    todo = [n for n in LENGTHS["full"] if ("full", n) not in done]
    if not todo:
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    tok = AutoTokenizer.from_pretrained(RIVAL_LM, revision=RIVAL_REVISION)
    lm = AutoModelForCausalLM.from_pretrained(
        RIVAL_LM, revision=RIVAL_REVISION, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    lm = lm.to(device).eval()

    @torch.inference_mode()
    def run_one(length: int) -> dict:
        capped = min(length, NATIVE - DECODE)
        ids = tok.encode(make_text(tok, capped), add_special_tokens=False)[:capped]
        reset_gpu(device)
        cache = DynamicCache(config=lm.config)
        t0 = clock(device)
        logits = None
        for i in range(0, len(ids), PREFILL_CHUNK):
            chunk = rearrange(
                torch.tensor(ids[i : i + PREFILL_CHUNK], dtype=torch.long, device=device),
                "t -> 1 t",
            )
            out = lm(input_ids=chunk, past_key_values=cache, use_cache=True, logits_to_keep=1)
            logits = out.logits[0, -1]
        t_mid = clock(device)
        for _ in range(DECODE):
            nxt = rearrange(torch.tensor([int(logits.argmax())], device=device), "t -> 1 t")
            out = lm(input_ids=nxt, past_key_values=cache, use_cache=True, logits_to_keep=1)
            logits = out.logits[0, -1]
        t_end = clock(device)
        gb = peak_gb(device)
        note = f"Qwen3-4B-2507 sdpa; read {len(ids)} tokens (native cap {NATIVE})"
        return make_row(
            "full", length, "full", gb, 0.0, t_mid - t0, (t_end - t_mid) * 1000 / DECODE, note
        )

    run_one(WARMUP)
    for length in todo:
        try:
            row = run_one(length)
        except torch.cuda.OutOfMemoryError as err:
            row = oom_row("full", length, "full", err)
            reset_gpu(device)
        rows.append(row)
        save_rows(path, COLUMNS, rows)
        print(json.dumps(row), flush=True)


def _measure_deltamem(cfg: HarnessConfig, rows: list[dict], path: Path) -> None:
    """Profiles δ-mem (doc-only at 6K/64K, 8K sliding window at 512K/1M)."""
    import torch
    from transformers import DynamicCache

    from fwem.eval.rivals import deltamem

    done = done_keys(rows)
    todo = [n for n in LENGTHS["deltamem"] if ("deltamem", n) not in done]
    if not todo:
        return
    tok, dm = deltamem.load(cfg, RIVAL_LM, RIVAL_REVISION)
    device = dm.lm.device
    query_str = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": QUESTION}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    query_ids = tok.encode(query_str, add_special_tokens=False)

    @torch.inference_mode()
    def run_one(length: int) -> dict:
        sliding = length > 64 * K
        regime = "window" if sliding else "doc"
        doc_ids = tok.encode(make_text(tok, length), add_special_tokens=False)[:length]
        if sliding:
            evicted = doc_ids[: max(len(doc_ids) - cfg.window, 0)]
            prompt_ids = doc_ids[len(evicted) :] + query_ids
        else:
            evicted = doc_ids
            prompt_ids = query_ids
        reset_gpu(device)
        dm.reset()
        t0 = clock(device)
        writes = dm.write(evicted)
        t_write = clock(device)
        dm.code.set_delta_mem_write_enabled(dm.lm, False)
        try:
            cache = DynamicCache(config=dm.lm.config)
            logits = dm.step(prompt_ids, cache)
            t_mid = clock(device)
            for _ in range(DECODE):
                logits = dm.step([int(logits.argmax())], cache)
            t_end = clock(device)
        finally:
            dm.code.set_delta_mem_write_enabled(dm.lm, True)
        gb = peak_gb(device)
        note = f"writes={writes}, written={len(evicted)}, prompt={len(prompt_ids)}"
        return make_row(
            "deltamem",
            length,
            regime,
            gb,
            t_write - t0,
            t_mid - t_write,
            (t_end - t_mid) * 1000 / DECODE,
            note,
        )

    run_one(WARMUP)
    for length in todo:
        try:
            row = run_one(length)
        except torch.cuda.OutOfMemoryError as err:
            regime = "window" if length > 64 * K else "doc"
            row = oom_row("deltamem", length, regime, err)
            reset_gpu(device)
        rows.append(row)
        save_rows(path, COLUMNS, rows)
        print(json.dumps(row), flush=True)


def _measure_d2l(cfg: HarnessConfig, rows: list[dict], path: Path) -> None:
    """Profiles Doc-to-LoRA in document-only iterative mode."""
    import torch
    from transformers import AutoTokenizer

    from fwem.eval.rivals import d2l

    done = done_keys(rows)
    todo = [n for n in LENGTHS["d2l"] if ("d2l", n) not in done]
    if not todo:
        return
    their = d2l.code(cfg.repos / "doc-to-lora")
    tok = AutoTokenizer.from_pretrained(d2l.MODEL, revision=RIVAL_REVISION)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    lm = d2l.load(their, RIVAL_REVISION)
    device = lm.device
    query_str = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": QUESTION}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt_ids = tok.encode(query_str, add_special_tokens=False)
    prompt = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    attn_mask = torch.ones_like(prompt)

    @torch.inference_mode()
    def run_one(length: int) -> dict:
        text = make_text(tok, length)
        chunks = d2l.split(their, tok, text)
        n_chunks = torch.tensor([len(chunks)], device=device)
        reset_gpu(device)
        t0 = clock(device)
        loras = d2l.write(lm, chunks)
        t_write = clock(device)

        def gen(n_new: int) -> int:
            lm.generated_loras = loras
            with contextlib.redirect_stdout(io.StringIO()):
                out = lm.generate(
                    n_ctx_chunks=n_chunks,
                    input_ids=prompt,
                    attention_mask=attn_mask,
                    do_sample=False,
                    min_new_tokens=n_new,
                    max_new_tokens=n_new,
                    eos_token_id=tok.eos_token_id,
                    pad_token_id=tok.pad_token_id,
                )
            return int(out.shape[1] - prompt.shape[1])

        try:
            prompt_s, decode_ms, measured = _decode_split(gen, device)
            gb = peak_gb(device)
        finally:
            lm.generated_loras = None
        note = f"chunks={len(chunks)}, rank={8 * (len(chunks) + 1)}, decode_steps={measured}"
        return make_row("d2l", length, "doc", gb, t_write - t0, prompt_s, decode_ms, note)

    run_one(WARMUP)
    for length in todo:
        try:
            row = run_one(length)
        except torch.cuda.OutOfMemoryError as err:
            row = oom_row("d2l", length, "doc", err)
            lm.generated_loras = None
            reset_gpu(device)
        rows.append(row)
        save_rows(path, COLUMNS, rows)
        print(json.dumps(row), flush=True)


def _measure_lclm(cfg: HarnessConfig, rows: list[dict], path: Path) -> None:
    """Profiles LCLM 16x (0.6B encoder + N/16 latent splice + 4B decoder)."""
    import torch
    from einops import rearrange

    from fwem.eval.rivals import lclm

    done = done_keys(rows)
    todo = [n for n in LENGTHS["lclm"] if ("lclm", n) not in done]
    if not todo:
        return
    repo = cfg.repos / lclm.REPO
    their = lclm.code(repo)
    model, tok, processor = lclm.load(their, repo)
    device = next(model.decoder.parameters()).device
    dtype = next(model.decoder.parameters()).dtype

    @torch.inference_mode()
    def run_one(length: int) -> dict:
        text = make_text(tok, length)
        reset_gpu(device)
        t0 = clock(device)
        latents, embed_tokens = lclm.encode_doc(model, text)
        t_write = clock(device)
        if latents is None:
            raise RuntimeError(f"LCLM returned empty latents for length={length}")
        n_latents = int(latents.shape[0])
        slot = lclm.placeholder_of(processor, n_latents)
        rendered = tok.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"{slot}\n\n{QUESTION}"},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = tok.encode(rendered, add_special_tokens=False)
        input_ids = rearrange(torch.tensor(ids, dtype=torch.long, device=device), "t -> 1 t")
        embeds = model.decoder.get_input_embeddings()(input_ids).to(dtype).clone()
        spans = processor._find_all_memory_token_positions(input_ids[0], [n_latents])
        begin, finish = spans[0]
        embeds[0, begin:finish] = latents.to(device=device, dtype=dtype)
        mask = torch.ones_like(input_ids)

        def gen(n_new: int) -> int:
            out = model.decoder.generate(
                inputs_embeds=embeds,
                attention_mask=mask,
                do_sample=False,
                min_new_tokens=n_new,
                max_new_tokens=n_new,
                eos_token_id=tok.eos_token_id,
                pad_token_id=tok.pad_token_id,
            )
            return int(out.shape[1])

        prompt_s, decode_ms, measured = _decode_split(gen, device)
        gb = peak_gb(device)
        note = f"embed_tokens={embed_tokens}, latents={n_latents}, decode_steps={measured}"
        return make_row("lclm", length, "latent16x", gb, t_write - t0, prompt_s, decode_ms, note)

    run_one(WARMUP)
    for length in todo:
        try:
            row = run_one(length)
        except torch.cuda.OutOfMemoryError as err:
            row = oom_row("lclm", length, "latent16x", err)
            reset_gpu(device)
        rows.append(row)
        save_rows(path, COLUMNS, rows)
        print(json.dumps(row), flush=True)


def _measure_am(cfg: HarnessConfig, rows: list[dict], path: Path) -> None:
    """Profiles Attention Matching 50x (`AM-fast` repeat-prefill, up to 250K)."""
    import torch
    from einops import rearrange

    from fwem.eval.rivals import am

    done = done_keys(rows)
    todo = [n for n in LENGTHS["am"] if ("am", n) not in done]
    if not todo:
        return
    repo = cfg.repos / am.REPO
    their = am.code(repo)
    tok, lm = am.load(their, repo, RIVAL_REVISION)
    device = next(lm.parameters()).device
    dtype = next(lm.parameters()).dtype
    q_rendered = tok.apply_chat_template(
        [{"role": "user", "content": QUESTION}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    q_ids = tok.encode(q_rendered, add_special_tokens=False)
    q_tensor = rearrange(torch.tensor(q_ids, dtype=torch.long, device=device), "t -> 1 t")

    @torch.inference_mode()
    def run_one(length: int) -> dict:
        article = make_text(tok, length)
        formatted = tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": article}],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        reset_gpu(device)
        t0 = clock(device)
        compacted, seq_len, art_tok, comp_tok = am.compact(their, lm, tok, repo, formatted, article)
        t_write = clock(device)
        moved = tuple(
            (
                c1.to(device=device, dtype=dtype),
                beta.to(device=device, dtype=dtype),
                c2.to(device=device, dtype=dtype),
            )
            for c1, beta, c2 in compacted
        )

        def gen(n_new: int) -> int:
            cache = their.cache.CompactedPrefixCache(moved, original_seq_len=seq_len, clone=True)
            past_len = cache.get_seq_length()
            mask = torch.ones((1, past_len + len(q_ids)), dtype=torch.long, device=device)
            pos = torch.arange(past_len, past_len + len(q_ids), dtype=torch.long, device=device)
            out = lm.generate(
                input_ids=q_tensor,
                attention_mask=mask,
                past_key_values=cache,
                cache_position=pos,
                do_sample=False,
                min_new_tokens=n_new,
                max_new_tokens=n_new,
                eos_token_id=tok.eos_token_id,
                pad_token_id=tok.pad_token_id,
            )
            return int(out.shape[1] - q_tensor.shape[1])

        prompt_s, decode_ms, measured = _decode_split(gen, device)
        gb = peak_gb(device)
        note = f"article_tokens={art_tok}, compacted_tokens={comp_tok}, decode_steps={measured}"
        return make_row("am", length, "kv50x", gb, t_write - t0, prompt_s, decode_ms, note)

    run_one(WARMUP)
    for length in todo:
        try:
            row = run_one(length)
        except torch.cuda.OutOfMemoryError as err:
            row = oom_row("am", length, "kv50x", err)
            reset_gpu(device)
        rows.append(row)
        save_rows(path, COLUMNS, rows)
        print(json.dumps(row), flush=True)


def summarize_observed_writes(rivals_dir: Path) -> list[dict]:
    """Aggregates observed per-document `write_seconds` from completed rival JSONL files."""
    per_doc: dict[tuple[str, str], dict[str, tuple[float, int]]] = defaultdict(dict)
    for path in sorted(rivals_dir.glob("*/*.jsonl")):
        bench = path.parent.name
        method = path.name.split(".")[0]
        if method not in ("d2l", "lclm", "am", "deltamem"):
            continue
        with path.open() as f:
            for raw in f:
                text = raw.strip()
                if not text:
                    continue
                try:
                    rec = json.loads(text)
                except json.JSONDecodeError:
                    continue
                ws = rec.get("write_seconds")
                if ws is None:
                    continue
                doc_key = str(rec.get("doc") or rec.get("id") or "")
                if not doc_key or doc_key in per_doc[(method, bench)]:
                    continue
                toks = int(
                    rec.get("article_tokens")
                    or rec.get("embed_tokens")
                    or rec.get("written")
                    or (int(rec["chunks"]) * 8 * K if "chunks" in rec else 0)
                )
                per_doc[(method, bench)][doc_key] = (float(ws), toks)

    out: list[dict] = []
    for (method, bench), docs in sorted(per_doc.items()):
        times = [v[0] for v in docs.values()]
        toks = [v[1] for v in docs.values() if v[1] > 0]
        out.append(
            {
                "method": method,
                "bench": bench,
                "docs": len(times),
                "mean_write_s": round(statistics.mean(times), 4),
                "median_write_s": round(statistics.median(times), 4),
                "mean_tokens": round(statistics.mean(toks)) if toks else "",
            }
        )
    return out


def upload_report(cfg: HarnessConfig, cost_path: Path, writes_path: Path) -> None:
    """Prints summary tables for `rivals_cost.csv` and `rivals_writes.csv`."""
    cost_rows = load_rows(cost_path)
    write_rows = summarize_observed_writes(cfg.out / "rivals")
    save_rows(writes_path, WRITE_COLUMNS, write_rows)

    print("=== rivals_cost.csv ===", flush=True)
    for r in cost_rows:
        print(
            f"{r['method']:9s} L={int(r['context_len']):>7d} {r['regime']:9s} "
            f"gb={str(r['peak_gb']):>6s} write={str(r['write_s']):>7s}s "
            f"pref={str(r['total_prefill_s']):>7s}s dec={str(r['decode_ms_per_token']):>6s}ms "
            f"| {r['notes']}",
            flush=True,
        )
    print("=== rivals_writes.csv ===", flush=True)
    for r in write_rows:
        print(
            f"{r['method']:9s} {r['bench']:14s} docs={r['docs']:4d} "
            f"mean={r['mean_write_s']:7.3f}s median={r['median_write_s']:7.3f}s "
            f"toks={r['mean_tokens']}",
            flush=True,
        )


def main(cfg: HarnessConfig | None = None) -> None:
    """Runs the selected rival cost profiler step (`FWEM_RIVAL_COST_METHOD`)."""
    cfg = cfg or HarnessConfig()
    method = os.environ.get("FWEM_RIVAL_COST_METHOD", "report").strip().lower()
    cost_path = cfg.out / "rivals_cost.csv"
    writes_path = cfg.out / "rivals_writes.csv"

    if method == "report":
        upload_report(cfg, cost_path, writes_path)
        return

    runners = {
        "full": _measure_full,
        "deltamem": _measure_deltamem,
        "d2l": _measure_d2l,
        "lclm": _measure_lclm,
        "am": _measure_am,
    }
    if method not in runners:
        raise ValueError(f"Unknown FWEM_RIVAL_COST_METHOD={method!r}; expected {sorted(runners)}.")
    rows = load_rows(cost_path)
    runners[method](cfg, rows, cost_path)


if __name__ == "__main__":
    main()
