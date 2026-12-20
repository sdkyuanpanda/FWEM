"""LCLM 16x in the harness (fwem/eval/rivals/lclm.py).

CPU, no network, no weights. Stand-ins: a tiny LCLM whose encoder maps every 4 tokens to one
latent vector storing their token-id sum, and whose decoder reads the spliced embeddings at the
placeholder span and emits that sum as digits, plus a one-character-per-token tokenizer.
"""

import math
import re
import sys
import types

import pytest
import torch

from fwem.eval import benchmarks
from fwem.eval import config as harness
from fwem.eval.config import Bench, HarnessConfig
from fwem.eval.rivals import lclm
from fwem.eval.sample import Sample, append_rows, read_rows

RATIO = 4
DIM = 4
LONG = "abcdefghijklmnop"


class Tok:
    """Stand-in tokenizer with Qwen3 chat markers and LCLM memory special tokens."""

    SPECIAL = (
        "<|im_end|>",
        "<|endoftext|>",
        "<|im_start|>",
        "<|memory_start|>",
        "<|memory_end|>",
        "<|memory|>",
    )
    PARTS = re.compile("|".join(map(re.escape, SPECIAL)) + "|.", re.S)
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [
            self.SPECIAL.index(p) + 1 if p in self.SPECIAL else ord(p) + 20
            for p in self.PARTS.findall(text)
        ]

    def decode(self, ids, skip_special_tokens=False):
        out = []
        for i in ids:
            if i <= len(self.SPECIAL):
                out.append("" if skip_special_tokens else self.SPECIAL[i - 1])
            else:
                out.append(chr(i - 20))
        return "".join(out)

    def convert_tokens_to_ids(self, token):
        return self.SPECIAL.index(token) + 1

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking=False):
        assert not tokenize and add_generation_prompt
        turns = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return turns + "<|im_start|>assistant\n" + (lclm.THINK if enable_thinking else "")


TOK = Tok()
ENDS = [1, 2]


class FakeProcessor:
    """Stand-in for LCLMProcessor locating wrapped `<|memory|>` spans."""

    memory_start = "<|memory_start|>"
    memory_end = "<|memory_end|>"
    memory_placeholder = "<|memory|>"

    def __init__(self, tok):
        self.start_id = tok.convert_tokens_to_ids(self.memory_start)
        self.end_id = tok.convert_tokens_to_ids(self.memory_end)
        self.mem_id = tok.convert_tokens_to_ids(self.memory_placeholder)

    def _find_all_memory_token_positions(self, input_ids, expected_chunks):
        ids = input_ids.tolist()
        spans = []
        for idx, token in enumerate(ids):
            if token == self.start_id:
                n = expected_chunks[len(spans)]
                assert ids[idx + 1 : idx + 1 + n] == [self.mem_id] * n
                assert ids[idx + 1 + n] == self.end_id
                spans.append((idx + 1, idx + 1 + n))
        return spans


class FakeDecoder(torch.nn.Module):
    """Stand-in decoder returning only newly generated tokens when given `inputs_embeds`."""

    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(256, DIM)
        torch.nn.init.zeros_(self.embed.weight)
        self.calls = []

    def get_input_embeddings(self):
        return self.embed

    def generate(self, *, inputs_embeds, attention_mask, max_new_tokens, eos_token_id, **more):
        self.calls.append(
            {
                "shape": tuple(inputs_embeds.shape),
                "mask_sum": int(attention_mask.sum().item()),
                "limit": max_new_tokens,
                "ends": eos_token_id,
                **more,
            }
        )
        # Sum channel 0 across sequence: only spliced latent slots are non-zero.
        total = int(round(float(inputs_embeds[0, :, 0].sum().item())))
        reply = TOK.encode(str(total)) + [eos_token_id[0]]
        return torch.tensor([reply[:max_new_tokens]])


class FakeLCLM(torch.nn.Module):
    """Stand-in LCLM model recording encode calls and decoder generate calls."""

    def __init__(self):
        super().__init__()
        self.decoder = FakeDecoder()
        self.encoder = types.SimpleNamespace(
            embed_tokenizer=TOK, compression_ratio=RATIO, max_encode_batch_size=0
        )
        self.encodes = []

    def _process_latent_embeddings(self, batch_ids):
        self.encodes.append(batch_ids)
        out = []
        for ids in batch_ids:
            n = max(1, math.ceil(len(ids) / RATIO))
            vecs = torch.zeros(n, DIM)
            for idx in range(n):
                chunk = ids[idx * RATIO : (idx + 1) * RATIO]
                vecs[idx, 0] = float(sum(chunk))
            out.append(vecs)
        return out


def expected_sum(context):
    return str(sum(TOK.encode(context.strip()))) if context.strip() else "0"


def samples():
    # d0 has 2 samples (16 chars -> 4 latents), d1 has 1 sample (3 chars -> 1 latent),
    # d2 has blank context (0 latents).
    out = [
        Sample("toy", "s0", "d0", LONG, "qs0", [expected_sum(LONG)], task="t"),
        Sample("toy", "s1", "d0", LONG, "qs1", [expected_sum(LONG)], task="t"),
        Sample("toy", "s2", "d1", "xyz", "qs2", [expected_sum("xyz")], task="t"),
        Sample("toy", "s3", "d2", "   ", "qs3", ["0"], task="t"),
    ]
    out[0].meta = {"bin": 524288}
    return out


def prompt(sample, context, *, thinking=False):
    del thinking
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": f"Context: {context}\nQ: {sample.question}"},
    ]


@pytest.fixture
def job(monkeypatch, tmp_path):
    model = FakeLCLM()
    processor = FakeProcessor(TOK)
    loads = []

    def fake_load(their, repo):
        loads.append((their, repo))
        return model, TOK, processor

    def plan(*benches):
        monkeypatch.setitem(harness.PLANS, "test", lambda: benches)

    monkeypatch.setattr(lclm, "code", lambda repo: types.SimpleNamespace(load_model=None))
    monkeypatch.setattr(lclm, "load", fake_load)
    monkeypatch.setattr(benchmarks, "load", lambda bench, cfg: samples())
    monkeypatch.setattr(benchmarks, "prompt", prompt)
    monkeypatch.setattr(benchmarks, "score", lambda s, answer: {"score": float(answer in s.golds)})
    monkeypatch.delenv("FWEM_SHARD", raising=False)
    monkeypatch.delenv("FWEM_SHARDS", raising=False)
    plan(Bench("toy", methods=("lclm",), model=lclm.MODEL))
    cfg = HarnessConfig(plan="test", out=tmp_path, repos=tmp_path / "repos", max_answer=8)
    return types.SimpleNamespace(cfg=cfg, model=model, loads=loads, plan=plan)


def rows_of(job, name="lclm.jsonl"):
    return read_rows(job.cfg.out / "test" / "toy" / name)


def test_document_encodes_once_and_splices_latents_for_each_sample(job):
    lclm.main(job.cfg)
    rows = rows_of(job)
    assert [row["id"] for row in rows] == ["s0", "s1", "s2", "s3"]
    assert [row["score"] for row in rows] == [1.0, 1.0, 1.0, 1.0]
    # d0 encoded once (16 tokens -> 4 latents), d1 encoded once (3 -> 1), d2 blank (not encoded).
    assert len(job.model.encodes) == 2
    assert [row["latents"] for row in rows] == [4, 4, 1, 0]
    assert [row["embed_tokens"] for row in rows] == [16, 16, 3, 0]
    assert all(
        call["do_sample"] is False and call["ends"] == ENDS for call in job.model.decoder.calls
    )
    assert rows[0]["write_seconds"] == rows[1]["write_seconds"]
    assert rows[0]["seconds"] >= rows[0]["write_seconds"] / 2


def test_rows_have_harness_fields_and_respect_budget_and_thinking(job):
    job.plan(Bench("toy", methods=("lclm",), model=lclm.MODEL, max_answer=2, thinking=True))
    lclm.main(job.cfg)
    rows = rows_of(job)
    wanted = {"id", "doc", "task", "length", "bin", "question", "golds", "method", "answer"}
    wanted |= {"answer_tokens", "capped", "prompt_tokens", "seconds", "score"}
    wanted |= {"embed_tokens", "latents", "write_seconds"}
    assert set(rows[0]) == wanted
    assert rows[0]["answer"] == lclm.THINK + expected_sum(LONG)[:2]
    assert rows[0]["capped"] is True and rows[0]["answer_tokens"] == 2


def test_resume_and_sharding_and_ineligible_benches(job, monkeypatch):
    path = job.cfg.out / "test" / "toy" / "lclm.jsonl"
    append_rows(path, [{"id": "s0", "score": 0.5}, {"id": "s2", "score": 0.5}])
    path.write_text(path.read_text() + '{"id": "s3", "cut')
    lclm.main(job.cfg)
    assert [row["id"] for row in read_rows(path)] == ["s0", "s2", "s1", "s3"]
    # d1 had no remaining sample, d2 is blank, so only d0 encoded on resume.
    assert len(job.model.encodes) == 1

    # Cross-shard resume: sharded runs skip rows already finished in unsharded lclm.jsonl.
    monkeypatch.setenv("FWEM_SHARDS", "2")
    for shard in (0, 1):
        monkeypatch.setenv("FWEM_SHARD", str(shard))
        lclm.main(job.cfg)
    assert rows_of(job, "lclm.0.jsonl") == [] and rows_of(job, "lclm.1.jsonl") == []

    # Fresh sharded run splits documents across shards cleanly.
    path.unlink()
    for shard in (0, 1):
        monkeypatch.setenv("FWEM_SHARD", str(shard))
        lclm.main(job.cfg)
    assert [row["id"] for row in rows_of(job, "lclm.0.jsonl")] == ["s0", "s1", "s3"]
    assert [row["id"] for row in rows_of(job, "lclm.1.jsonl")] == ["s2"]

    job.loads.clear()
    job.plan(
        Bench("toy", methods=("full",)),
        Bench("backbone", methods=("lclm",)),
        Bench("sampled", methods=("lclm",), model=lclm.MODEL, temperature=0.7),
    )
    lclm.main(job.cfg)
    assert job.loads == []


def test_load_sets_encode_batch_and_max_memory(monkeypatch, tmp_path):
    model = FakeLCLM()
    seen = []

    def fake_load_model(path, **kwargs):
        seen.append((path, kwargs))
        return model, TOK, FakeProcessor(TOK)

    monkeypatch.setattr(lclm, "fetch", lambda: "/cache/lclm")
    loaded, tok, _ = lclm.load(types.SimpleNamespace(load_model=fake_load_model), tmp_path)
    assert loaded is model and tok is TOK
    assert model.encoder.max_encode_batch_size == lclm.ENCODE_BATCH
    assert seen == [
        ("/cache/lclm", {"device": "cpu", "max_memory_length": lclm.MAX_MEMORY, "dtype": "bf16"})
    ]


def test_code_imports_from_clone_and_rivals_plan_includes_lclm(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError, match="LeonLixyz/LCLM"):
        lclm.code(tmp_path / "none")
    repo = tmp_path / "LCLM"
    (repo / "inference").mkdir(parents=True)
    (repo / "inference" / "__init__.py").write_text("")
    (repo / "inference" / "hf.py").write_text("def load_model(*a, **k):\n    return 'ok'\n")
    monkeypatch.setattr(sys, "path", list(sys.path))
    try:
        their = lclm.code(repo)
        assert their.load_model() == "ok"
        assert sys.path[0] == str(repo)
    finally:
        for name in [
            name for name in sys.modules if name == "inference" or name.startswith("inference.")
        ]:
            del sys.modules[name]
    for bench in harness.rivals():
        assert "lclm" in bench.methods
