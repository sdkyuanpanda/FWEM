"""Attention Matching in the harness (fwem/eval/rivals/am.py).

CPU, no network, no weights. Stand-ins: their modules (a linear prefill cache, an attention
matching stub that compacts article slices and records chunking kwargs, and a tiny model that
echoes the compacted prefix length as digits), plus a one-character-per-token tokenizer.
"""

import os
import re
import signal
import sys
import threading
import types

import pytest
import torch

from fwem.eval import benchmarks, judge, report
from fwem.eval import config as harness
from fwem.eval.config import Bench, HarnessConfig
from fwem.eval.rivals import am
from fwem.eval.sample import Sample, append_rows, done_in_dir, read_rows

REVISION = "abc123"
LONG = "abcdefghijklmnopqrstuvwxy"


class Tok:
    """Stand-in tokenizer: one token per character and special end/chat markers."""

    SPECIAL = ("<|im_end|>", "<|endoftext|>", "<|im_start|>")
    PARTS = re.compile("|".join(map(re.escape, SPECIAL)) + "|.", re.S)
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [
            self.SPECIAL.index(p) + 1 if p in self.SPECIAL else ord(p) + 10
            for p in self.PARTS.findall(text)
        ]

    def decode(self, ids, skip_special_tokens=False):
        out = []
        for i in ids:
            if i <= len(self.SPECIAL):
                out.append("" if skip_special_tokens else self.SPECIAL[i - 1])
            else:
                out.append(chr(i - 10))
        return "".join(out)

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking=False):
        assert not tokenize
        turns = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        if not add_generation_prompt:
            return turns
        return turns + "<|im_start|>assistant\n" + (am.THINK if enable_thinking else "")


TOK = Tok()
ENDS = [1, 2]


class FakePrefixCache:
    """Stand-in for CompactedPrefixCache recording clone flag and sequence length."""

    def __init__(self, compacted, original_seq_len=None, clone=False):
        self.compacted = compacted
        self.original_seq_len = original_seq_len
        self.clone = clone

    def get_seq_length(self):
        return int(self.compacted[0][0].shape[-2])


class FakeCompactor:
    """Stand-in for PerLayerHeadCompaction / ChunkedCompaction."""

    def __init__(self, method_name, method_kwargs, log):
        self.method_name = method_name
        self.method_kwargs = method_kwargs
        self.log = log

    def compact_kv_cache(self, past_key_values, target_size, indices, **kwargs):
        self.log.append(
            {
                "name": self.method_name,
                "kwargs": dict(self.method_kwargs),
                "target_size": target_size,
                "article_len": len(indices),
                "compute_stats": kwargs["compute_stats"],
            }
        )
        # Produce two layers whose compacted length equals target_size and whose sum encodes it.
        c1 = torch.full((1, 2, target_size, 4), float(len(indices)))
        beta = torch.zeros((1, 2, target_size))
        c2 = torch.zeros((1, 2, target_size, 4))
        return ((c1, beta, c2), (c1.clone(), beta.clone(), c2.clone())), {}


class FakeModel(torch.nn.Module):
    """Stand-in for Qwen3ForCausalLM."""

    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))
        self.prefills = []
        self.calls = []

    def generate(
        self,
        *,
        input_ids,
        attention_mask,
        past_key_values,
        cache_position,
        max_new_tokens,
        eos_token_id,
        **more,
    ):
        self.calls.append(
            {
                "prompt": input_ids[0].tolist(),
                "mask_len": int(attention_mask.shape[1]),
                "cache_start": int(cache_position[0]),
                "original_seq_len": past_key_values.original_seq_len,
                "clone": past_key_values.clone,
                "limit": max_new_tokens,
                "ends": eos_token_id,
                **more,
            }
        )
        article_len = int(past_key_values.compacted[0][0][0, 0, 0, 0].item())
        reply = TOK.encode(str(article_len)) + [eos_token_id[0]]
        return torch.tensor([input_ids[0].tolist() + reply[:max_new_tokens]])


def make_their(log):
    """Constructs a stand-in `their` namespace mirroring `am.code`."""

    def compute_article_indices(tok, formatted, article):
        start = formatted.index(article)
        prefix_len = len(tok.encode(formatted[:start], add_special_tokens=False))
        end_len = len(tok.encode(formatted[: start + len(article)], add_special_tokens=False))
        return range(prefix_len, end_len)

    def chunked_prefill(lm, input_ids, past_key_values, chunk_size):
        lm.prefills.append((int(input_ids.shape[1]), chunk_size))
        return types.SimpleNamespace(past_key_values=past_key_values)

    query_config = types.SimpleNamespace(
        QueryConfig=types.SimpleNamespace,
        QueryMethodConfig=types.SimpleNamespace,
        SelfStudyConfig=types.SimpleNamespace,
    )
    specs = types.SimpleNamespace(repeat_specs=list)
    return types.SimpleNamespace(
        cache=types.SimpleNamespace(CompactedPrefixCache=FakePrefixCache),
        generate=types.SimpleNamespace(chunked_prefill=chunked_prefill),
        utils=types.SimpleNamespace(compute_article_indices=compute_article_indices),
        registry=types.SimpleNamespace(
            get_compaction_method=lambda name, method_kwargs: FakeCompactor(
                name, method_kwargs, log
            )
        ),
        query_config=query_config,
        specs=specs,
    )


def samples():
    # d0 has two samples (article length 25 -> triggers chunking when CHUNK=10),
    # d1 has one short sample (article length 3), d2 has bin > MAX_TOKENS (skipped).
    out = [
        Sample("toy", "s0", "d0", LONG, "qs0", [str(len(LONG))], task="t"),
        Sample("toy", "s1", "d0", LONG, "qs1", [str(len(LONG))], task="t"),
        Sample("toy", "s2", "d1", "xyz", "qs2", ["3"], task="t"),
        Sample("toy", "s3", "d2", "toolong", "qs3", ["7"], task="t"),
    ]
    out[0].meta = {"bin": 131072}
    out[1].meta = {"bin": 131072}
    out[2].meta = {"bin": 131072}
    out[3].meta = {"bin": 524288}
    return out


def prompt(sample, context, *, thinking=False):
    del thinking
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": f"{context}|{sample.question}"},
    ]


@pytest.fixture
def job(monkeypatch, tmp_path):
    log = []
    their = make_their(log)
    model = FakeModel()
    loads = []

    def fake_load(code, repo, revision):
        loads.append((code, repo, revision))
        return TOK, model

    def plan(*benches):
        monkeypatch.setitem(harness.PLANS, "test", lambda: benches)

    monkeypatch.setattr(am, "code", lambda repo: their)
    monkeypatch.setattr(am, "load", fake_load)
    monkeypatch.setattr(benchmarks, "load", lambda bench, cfg: samples())
    monkeypatch.setattr(benchmarks, "prompt", prompt)
    monkeypatch.setattr(benchmarks, "score", lambda s, answer: {"score": float(answer in s.golds)})
    monkeypatch.setattr(am, "CHUNK", 10)
    monkeypatch.setattr(am, "RATIO", 0.2)
    monkeypatch.delenv("FWEM_SHARD", raising=False)
    monkeypatch.delenv("FWEM_SHARDS", raising=False)
    monkeypatch.delenv("FWEM_RUN_ID", raising=False)
    plan(Bench("toy", methods=("am",), model=am.MODEL, revision=REVISION))
    cfg = HarnessConfig(plan="test", out=tmp_path, repos=tmp_path / "repos", max_answer=8)
    return types.SimpleNamespace(cfg=cfg, their=their, model=model, log=log, loads=loads, plan=plan)


def rows_of(job, name="am.jsonl"):
    return read_rows(job.cfg.out / "test" / "toy" / name)


def test_document_compacts_once_chunks_long_docs_and_skips_over_262k(job):
    am.main(job.cfg)
    rows = rows_of(job)
    # s3 has bin 524288 > MAX_TOKENS and is skipped cleanly.
    assert [row["id"] for row in rows] == ["s0", "s1", "s2"]
    assert [row["score"] for row in rows] == [1.0, 1.0, 1.0]
    # d0 compacted once for both s0 and s1, with fixed KV-based chunking; d1 compacted unchunked.
    assert len(job.log) == 2 and len(job.model.prefills) == 2
    assert job.log[0]["kwargs"]["chunking"] == "fixed"
    assert job.log[0]["kwargs"]["chunk_size"] == 10
    assert job.log[0]["kwargs"]["use_kv_based"] is True
    assert "chunking" not in job.log[1]["kwargs"]
    # Budget JSON path points inside cfg.repos / compaction.
    assert job.log[0]["kwargs"]["precomputed_budget_path"].endswith(am.BUDGET)
    assert all(call["do_sample"] is False and call["clone"] is True for call in job.model.calls)
    assert rows[0]["write_seconds"] == rows[1]["write_seconds"]
    assert rows[0]["seconds"] >= rows[0]["write_seconds"] / 2


def test_rows_have_harness_fields_and_respect_budget_and_thinking(job):
    job.plan(
        Bench(
            "toy", methods=("am",), model=am.MODEL, revision=REVISION, max_answer=1, thinking=True
        )
    )
    am.main(job.cfg)
    rows = rows_of(job)
    wanted = {"id", "doc", "task", "length", "bin", "question", "golds", "method", "answer"}
    wanted |= {"answer_tokens", "capped", "prompt_tokens", "seconds", "score"}
    wanted |= {"article_tokens", "compacted_tokens", "write_seconds"}
    assert set(rows[0]) == wanted
    assert rows[0]["answer"] == am.THINK + "2"
    assert rows[0]["capped"] is True and rows[0]["answer_tokens"] == 1


def test_skips_when_token_length_exceeds_max_tokens(job, monkeypatch):
    no_bin = [
        Sample("toy", "s0", "d0", LONG, "qs0", [str(len(LONG))], task="t"),
        Sample("toy", "s2", "d1", "xyz", "qs2", ["3"], task="t"),
    ]
    monkeypatch.setattr(benchmarks, "load", lambda bench, cfg: no_bin)
    # d1 total (~47 chars + 8 limit) fits under 60; d0 (+22 chars longer) exceeds 60.
    monkeypatch.setattr(am, "MAX_TOKENS", 60)
    am.main(job.cfg)
    rows = rows_of(job)
    assert [row["id"] for row in rows] == ["s2"]


def test_resume_skips_done_and_repairs_truncated_line(job):
    path = job.cfg.out / "test" / "toy" / "am.jsonl"
    append_rows(path, [{"id": "s0", "score": 0.5}])
    path.write_text(path.read_text() + '{"id": "s1", "broken')
    am.main(job.cfg)
    rows = read_rows(path)
    assert [row["id"] for row in rows] == ["s0", "s1", "s2"]
    assert len(job.log) == 2
    am.main(job.cfg)
    assert len(read_rows(path)) == 3 and len(job.log) == 2


def test_shards_split_documents_and_ineligible_benches_do_not_load(job, monkeypatch):
    monkeypatch.setenv("FWEM_SHARDS", "2")
    for shard in (0, 1):
        monkeypatch.setenv("FWEM_SHARD", str(shard))
        am.main(job.cfg)
    assert [row["id"] for row in rows_of(job, "am.0.jsonl")] == ["s0", "s1"]
    assert [row["id"] for row in rows_of(job, "am.1.jsonl")] == ["s2"]

    job.loads.clear()
    job.plan(
        Bench("toy", methods=("full",)),
        Bench("backbone", methods=("am",)),
        Bench("sampled", methods=("am",), model=am.MODEL, temperature=0.7),
    )
    am.main(job.cfg)
    assert job.loads == []


def test_code_validates_clone_and_budget_and_rivals_plan_includes_am(tmp_path):
    with pytest.raises(FileNotFoundError, match="adamzweiger/compaction"):
        am.code(tmp_path / "missing")
    repo = tmp_path / "compaction"
    (repo / "models" / "qwen3").mkdir(parents=True)
    (repo / "models" / "qwen3" / "modeling_qwen3.py").write_text("")
    with pytest.raises(FileNotFoundError, match="budget"):
        am.code(repo)
    rivals = {b.name: b.methods for b in harness.rivals()}
    for name in ("longhealth", "narrativeqa", "quality", "qasper", "longmemeval_s", "babilong"):
        assert "am" in rivals[name]
    for name in ("ruler", "longmemeval_m"):
        assert "am" not in rivals[name]
    assert sys.path  # keeps sys imported for lint parity


def test_real_templates_avoid_empty_context_placeholders():
    babi = Sample(
        "babilong",
        "b0",
        "d0",
        "Mary went to the kitchen.",
        "Where is Mary?",
        ["kitchen"],
        task="qa1",
    )
    nqa = Sample("narrativeqa", "n0", "d1", "Once upon a time.", "Who won?", ["Alice"])
    lme = Sample("longmemeval_s", "l0", "d2", "Session 1 chat.", "What pet?", ["dog"])
    lme.meta = {"date": "2025-01-01"}
    lh = Sample(
        "longhealth", "h0", "d3", "Patient has fever.", "What symptom?", ["A"], ["Fever", "Cough"]
    )

    for bench_name, sample, forbidden in (
        ("babilong", babi, "<context>"),
        ("narrativeqa", nqa, "Story:"),
        ("longmemeval_s", lme, "History Chats:"),
    ):
        bench = Bench(bench_name, methods=("am",), model=am.MODEL)
        ctx, article = am.format_context(TOK, bench, sample)
        q = am.format_question(TOK, bench, sample)
        assert article == sample.context.strip() and article in ctx
        assert forbidden in ctx and forbidden not in q
        assert sample.question in q

    lh_bench = Bench("longhealth", methods=("am",), model=am.MODEL)
    ctx, article = am.format_context(TOK, lh_bench, lh)
    q = am.format_question(TOK, lh_bench, lh)
    assert article == "Patient has fever." and article in ctx
    assert "What symptom?" in q


def test_cross_shard_resume_skips_sibling_shards(job, monkeypatch):
    append_rows(job.cfg.out / "test" / "toy" / "am.0.jsonl", [{"id": "s0", "score": 1.0}])
    append_rows(job.cfg.out / "test" / "toy" / "am.1.jsonl", [{"id": "s2", "score": 1.0}])
    monkeypatch.delenv("FWEM_SHARD", raising=False)
    monkeypatch.delenv("FWEM_SHARDS", raising=False)
    am.main(job.cfg)
    assert [row["id"] for row in rows_of(job, "am.jsonl")] == ["s1"]


def test_patch_compaction_guards_tiny_tail_chunk_and_preserves_normal():
    calls = []

    class FakeHighestAttentionKeys:
        def compute_compacted_cache(
            self,
            K,  # noqa: N803
            V,  # noqa: N803
            queries,
            t,
            attention_bias=None,
        ):
            calls.append((int(K.shape[0]), t, attention_bias is not None))
            scores = (queries @ K.T).mean(dim=0)
            _, idx = torch.topk(scores, t, largest=True)
            return K[idx], K.new_zeros((t,)), V[idx], idx.tolist()

    mod = types.SimpleNamespace(HighestAttentionKeysCompaction=FakeHighestAttentionKeys)
    inst = FakeHighestAttentionKeys()
    k1 = torch.randn(1, 4, dtype=torch.bfloat16)
    v1 = torch.randn(1, 4, dtype=torch.bfloat16)
    q = torch.randn(3, 4, dtype=torch.bfloat16)

    # Reproduces the exact upstream crash on a 1-token tail chunk with head_target_size=2.
    with pytest.raises(RuntimeError, match="selected index k out of range"):
        inst.compute_compacted_cache(k1, v1, q, 2)
    calls.clear()

    # Patch is idempotent.
    am.patch_compaction(mod)
    am.patch_compaction(mod)

    # Normal calls (t <= K.shape[0]) execute upstream verbatim.
    k5 = torch.randn(5, 4, dtype=torch.bfloat16)
    v5 = torch.randn(5, 4, dtype=torch.bfloat16)
    c1, beta, c2, idx = inst.compute_compacted_cache(k5, v5, q, 2)
    assert calls == [(5, 2, False)]
    assert c1.shape == (2, 4) and beta.shape == (2,) and c2.shape == (2, 4) and len(idx) == 2

    # Tiny tail chunk (t > K.shape[0], no bias) returns exact lossless identity without crashing.
    calls.clear()
    c1, beta, c2, idx = inst.compute_compacted_cache(k1, v1, q, 2)
    assert calls == []
    assert c1 is not k1 and c2 is not v1
    assert torch.equal(c1, k1) and torch.equal(c2, v1)
    assert beta.dtype == k1.dtype and torch.equal(beta, torch.zeros(1, dtype=k1.dtype))
    assert idx == [0]

    # Multi-token tail (seq > 1, t > seq) stays lossless and matches exact softmax after -inf pad.
    k2 = torch.randn(2, 4, dtype=torch.bfloat16)
    v2 = torch.randn(2, 4, dtype=torch.bfloat16)
    c1, beta, c2, idx = inst.compute_compacted_cache(k2, v2, q, 5)
    assert calls == [] and idx == [0, 1] and c1 is not k2 and c2 is not v2
    pad = 5 - c1.shape[0]
    k_pad = torch.cat([c1, k2.new_zeros((pad, 4))], dim=0)
    v_pad = torch.cat([c2, v2.new_zeros((pad, 4))], dim=0)
    b_pad = torch.cat([beta, k2.new_full((pad,), float("-inf"))], dim=0)
    prefix_k = torch.randn(2, 4, dtype=torch.bfloat16)
    prefix_v = torch.randn(2, 4, dtype=torch.bfloat16)
    exact_scores = (q @ torch.cat([prefix_k, k2], dim=0).T).float() / 2.0
    exact_out = torch.softmax(exact_scores, dim=-1) @ torch.cat([prefix_v, v2], dim=0).float()
    padded_scores = (q @ torch.cat([prefix_k, k_pad], dim=0).T).float() / 2.0
    padded_scores = padded_scores + torch.cat([torch.zeros(2), b_pad.float()])
    padded_out = torch.softmax(padded_scores, dim=-1) @ torch.cat([prefix_v, v_pad], dim=0).float()
    assert not torch.isnan(padded_out).any()
    assert torch.allclose(padded_out, exact_out, atol=1e-6)

    # With attention_bias present, t is clamped to K.shape[0] and delegated to upstream.
    bias = torch.zeros(1, dtype=torch.bfloat16)
    c1, beta, c2, idx = inst.compute_compacted_cache(k1, v1, q, 3, attention_bias=bias)
    assert calls == [(1, 1, True)]
    assert c1.shape == (1, 4) and idx == [0]

    # Empty cache or non-positive target returns empty tensors cleanly.
    k0 = torch.empty((0, 4), dtype=torch.bfloat16)
    v0 = torch.empty((0, 4), dtype=torch.bfloat16)
    c1, beta, c2, idx = inst.compute_compacted_cache(k0, v0, q, 2)
    assert c1.shape == (0, 4) and beta.shape == (0,) and c2.shape == (0, 4) and idx == []
    c1, beta, c2, idx = inst.compute_compacted_cache(k5, v5, q, 0)
    assert c1.shape == (0, 4) and beta.shape == (0,) and c2.shape == (0, 4) and idx == []


def test_work_stealing_steals_odd_docs_and_avoids_duplicates(job, monkeypatch):
    # Six single-sample docs; even docs already completed by shard 0 in an earlier slice.
    six = [Sample("toy", f"s{i}", f"d{i}", "xyz", f"q{i}", ["3"], task="t") for i in range(6)]
    monkeypatch.setattr(benchmarks, "load", lambda bench, cfg: six)
    append_rows(
        job.cfg.out / "test" / "toy" / "am.0.jsonl",
        [{"id": f"s{i}", "score": 1.0} for i in (0, 2, 4)],
    )
    monkeypatch.setenv("FWEM_SHARDS", "2")
    monkeypatch.setenv("FWEM_RUN_ID", "run-skew")

    # Shard 0 stops after claiming 1 unfinished odd doc; shard 1 finishes the remaining 2.
    bench = job.cfg.benches[0]
    tok, lm = TOK, job.model
    repo = job.cfg.repos / am.REPO

    monkeypatch.setenv("FWEM_SHARD", "0")
    done_count = 0

    def stop_after_one():
        return done_count >= 1

    orig_answer = am.answer

    def counting_answer(*args, **kwargs):
        nonlocal done_count
        done_count += 1
        return orig_answer(*args, **kwargs)

    monkeypatch.setattr(am, "answer", counting_answer)
    n0 = am.run(bench, job.cfg, job.their, lm, tok, repo, should_stop=stop_after_one)
    assert n0 == 1

    monkeypatch.setattr(am, "answer", orig_answer)
    monkeypatch.setenv("FWEM_SHARD", "1")
    n1 = am.run(bench, job.cfg, job.their, lm, tok, repo)
    assert n1 == 2

    all_ids = [r["id"] for r in rows_of(job, "am.0.jsonl")] + [
        r["id"] for r in rows_of(job, "am.1.jsonl")
    ]
    assert sorted(all_ids) == [f"s{i}" for i in range(6)]
    assert len(all_ids) == 6


def test_claim_doc_is_atomic_under_concurrent_threads(tmp_path):
    claim_dir = tmp_path / "claims"
    claim_dir.mkdir()
    docs = [f"doc-{i}" for i in range(60)]
    claimed: list[list[str]] = [[] for _ in range(4)]
    barrier = threading.Barrier(4)

    def worker(shard: int) -> None:
        barrier.wait()
        order = am._claim_order([(d, []) for d in docs], shard, 4)
        for doc, _ in order:
            if am._claim_doc(claim_dir, doc, shard):
                claimed[shard].append(doc)

    threads = [threading.Thread(target=worker, args=(s,)) for s in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    flat = [d for group in claimed for d in group]
    assert len(flat) == len(docs)
    assert set(flat) == set(docs)


def test_fresh_run_id_resumes_after_preemption_with_stale_claim(job, monkeypatch):
    # Pre-create a stale claim under an older FWEM_RUN_ID whose doc never finished.
    stale_dir = job.cfg.out / "test" / ".claims" / "am-old-run" / "toy"
    stale_dir.mkdir(parents=True)
    assert am._claim_doc(stale_dir, "d0", 0) is True

    monkeypatch.setenv("FWEM_SHARDS", "2")
    monkeypatch.setenv("FWEM_SHARD", "0")
    monkeypatch.setenv("FWEM_RUN_ID", "new-run")
    am.main(job.cfg)
    assert [row["id"] for row in rows_of(job, "am.0.jsonl")] == ["s0", "s1", "s2"]


def test_two_to_four_shard_resume_and_downstream_ignore_claims(job, monkeypatch):
    # Six single-sample docs; prior 2-shard run finished even docs in am.0 and 1 odd + torn line
    # in am.1. New 4-shard run with FWEM_RUN_ID repairs am.1, skips done, and leaves .claims/.
    six = [Sample("toy", f"s{i}", f"d{i}", "xyz", f"q{i}", ["3"], task="t") for i in range(6)]
    monkeypatch.setattr(benchmarks, "load", lambda bench, cfg: six)
    monkeypatch.setattr(benchmarks, "score", lambda s, answer: {})
    monkeypatch.setattr(benchmarks, "judged", lambda s: True)
    monkeypatch.setattr(
        benchmarks, "judge_prompt", lambda s, ans: [{"role": "user", "content": ans}]
    )
    monkeypatch.setattr(benchmarks, "judge_score", lambda text: 1.0 if text == "yes" else 0.0)

    bench_dir = job.cfg.out / "test" / "toy"
    for i in (0, 2, 4):
        append_rows(
            bench_dir / "am.0.jsonl",
            [{"id": f"s{i}", "doc": f"d{i}", "task": "t", "bin": 0, "answer": "3", "score": 1.0}],
        )
    p1 = bench_dir / "am.1.jsonl"
    append_rows(p1, [{"id": "s1", "doc": "d1", "task": "t", "bin": 0, "answer": "3"}])
    p1.write_text(p1.read_text() + '{"id": "s3", "broken')

    monkeypatch.setenv("FWEM_SHARDS", "4")
    monkeypatch.setenv("FWEM_RUN_ID", "run/with spaces")
    for shard in range(4):
        monkeypatch.setenv("FWEM_SHARD", str(shard))
        am.main(job.cfg)

    claims_root = job.cfg.out / "test" / ".claims"
    assert (claims_root / "am-run_with_spaces" / "toy").is_dir()
    assert done_in_dir(bench_dir, "am") == {f"s{i}" for i in range(6)}

    # Collect all rows across am.0..3.jsonl: exact 6 unique IDs, no duplicates.
    written = []
    for shard in range(4):
        written.extend(rows_of(job, f"am.{shard}.jsonl"))
    assert len(written) == 6 and {r["id"] for r in written} == {f"s{i}" for i in range(6)}

    # Judge scores only the 3 unscored rows (s1, s3, s5) and ignores .claims/.
    judged = judge.judge(job.cfg, lambda chats: ["yes"] * len(chats))
    assert judged == 3

    # Report summarize and examples ignore .claims/ and see all 6 scored rows.
    summary = report.summarize(job.cfg.out / "test", seed=0)
    assert len(summary) == 1 and summary[0]["n"] == 6 and summary[0]["waiting"] == 0
    assert summary[0]["score"] == 1.0
    assert len(report.examples(job.cfg.out / "test")) == report.EXAMPLES


def test_sigterm_keeps_first_sample_after_compact_and_resumes_rest(job, monkeypatch):
    # On multi-sample doc d0=[s0, s1], SIGTERM arriving during compact() still saves s0 and
    # stops cleanly before s1; a fresh FWEM_RUN_ID finishes s1 and d1 without duplicating s0.
    monkeypatch.setenv("FWEM_SHARDS", "2")
    monkeypatch.setenv("FWEM_SHARD", "0")
    monkeypatch.setenv("FWEM_RUN_ID", "run-term-1")

    orig_compact = am.compact
    fired = False

    def compact_then_sigterm(*args, **kwargs):
        nonlocal fired
        result = orig_compact(*args, **kwargs)
        if not fired:
            fired = True
            os.kill(os.getpid(), signal.SIGTERM)
        return result

    prev_handler = signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(am, "compact", compact_then_sigterm)
    am.main(job.cfg)
    assert signal.getsignal(signal.SIGTERM) is prev_handler
    assert [row["id"] for row in rows_of(job, "am.0.jsonl")] == ["s0"]

    # Fresh run resumes from done_in_dir: shard 1 runs its odd slice (s2) first, then steals s1.
    monkeypatch.setattr(am, "compact", orig_compact)
    monkeypatch.setenv("FWEM_RUN_ID", "run-term-2")
    monkeypatch.setenv("FWEM_SHARD", "1")
    am.main(job.cfg)
    assert [row["id"] for row in rows_of(job, "am.1.jsonl")] == ["s2", "s1"]


def test_claim_order_edge_cases():
    assert am._claim_order([], 0, 4) == []
    two = [("d0", []), ("d1", [])]
    for shard in range(4):
        ordered = am._claim_order(two, shard, 4)
        assert len(ordered) == 2 and {d for d, _ in ordered} == {"d0", "d1"}
