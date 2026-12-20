"""δ-mem in the harness (fwem/eval/rivals/deltamem.py).

CPU, no network, no weights, no clone of their repo: a tokenizer with one token per sign, a
stand-in of δ-mem for the job, and a tiny random Qwen3 with stand-ins of their functions for the
passes of the LM.
"""

import re
import string
import sys
import types

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from fwem.eval import benchmarks, config
from fwem.eval.config import Bench, HarnessConfig
from fwem.eval.rivals import deltamem
from fwem.eval.sample import Sample, append_rows, read_rows

SYSTEM = "Answer from the text."


class Tok:
    """Stand-in tokenizer with a chat template like that of Qwen3: one token per sign."""

    SPECIAL = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>")
    SIGNS = SPECIAL + tuple(string.ascii_letters + string.digits + " \n.,:?|")
    PARTS = re.compile("|".join(map(re.escape, SPECIAL)) + "|.", re.S)

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [self.SIGNS.index(part) for part in self.PARTS.findall(text)]

    def decode(self, ids, skip_special_tokens=False):
        start = len(self.SPECIAL) if skip_special_tokens else 0
        return "".join(self.SIGNS[i] for i in ids if i >= start)

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking=None):
        assert not tokenize
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        if not add_generation_prompt:
            assert enable_thinking is None
            return text
        return text + "<|im_start|>assistant\n" + ("<think>\n" if enable_thinking else "")


TOK = Tok()


class Fake:
    """Stand-in of δ-mem. It keeps its state as the tokens written since the last reset.

    Each answer is "ans", cut to the budget. The prompts go to `seen` with the state of their
    answer.
    """

    def __init__(self):
        self.state, self.writes, self.seen = [], [], []

    def reset(self):
        self.state = []

    def write(self, ids):
        self.state = self.state + ids
        self.writes.append(ids)
        return -(-len(ids) // deltamem.WRITE)

    def answer(self, ids, ends, limit):
        assert ends == (TOK.encode("<|im_end|>")[0], TOK.encode("<|endoftext|>")[0])
        self.seen.append((TOK.decode(self.state), TOK.decode(ids)))
        return TOK.encode("ans")[:limit]


def prompt(sample, context, *, thinking=False):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{context}|{sample.question}"},
    ]


def samples():
    # Inputs d0 (12 signs), d1 (30 signs, two samples), and d2 (40 signs).
    contexts = {"d0": "short text.", "d1": "abcdefghij" * 3, "d2": "0123456789" * 4}
    docs = ("d0", "d1", "d1", "d2")
    out = []
    for n, doc in enumerate(docs):
        sample = Sample("toy", f"s{n}", doc, contexts[doc], f"q{n}?", ["ans"], task="t")
        sample.length = len(sample.context)
        sample.meta = {"bin": 32, "distance": 4} if n == 0 else {}
        out.append(sample)
    return out


def write_of(context):
    return f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{context}<|im_end|>\n"


def asked(context, question):
    return f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{context}|{question}"


@pytest.fixture
def job(monkeypatch, tmp_path):
    """Returns a function that makes a plan of benchmarks, each with the samples of `samples`.

    The memory of the job is `job.fake`, and `job.loads` counts its loads.
    """
    monkeypatch.setattr(benchmarks, "prompt", prompt)
    monkeypatch.setattr(benchmarks, "load", lambda bench, cfg: samples())
    monkeypatch.setattr(benchmarks, "score", lambda s, answer: {"score": float(answer == "ans")})
    monkeypatch.delenv("FWEM_SHARD", raising=False)
    monkeypatch.delenv("FWEM_SHARDS", raising=False)
    fake, loads = Fake(), []

    def load(cfg, model, revision):
        loads.append((model, revision))
        return TOK, fake

    monkeypatch.setattr(deltamem, "load", load)

    def make(*benches, **fields):
        monkeypatch.setitem(config.PLANS, "toy", lambda: benches)
        return HarnessConfig(plan="toy", out=tmp_path, window=16, max_answer=8, **fields)

    make.fake, make.loads = fake, loads
    return make


def bench(name, **fields):
    return Bench(name, methods=("deltamem",), model=deltamem.MODEL, **fields)


def rows(cfg, name, file="deltamem.jsonl"):
    return read_rows(cfg.out / "toy" / name / file)


def test_settings_cover_the_benchmarks():
    assert set(deltamem.DOCUMENT) <= set(benchmarks.BENCHMARKS)
    document = {"quality", "qasper", "longhealth", "narrativeqa"}
    for name in benchmarks.BENCHMARKS:
        wanted = "document" if name in document else "window"
        assert deltamem.setting_of(Bench(name)) == wanted


def test_document_goes_to_the_state_and_not_to_the_prompt(job):
    cfg = job(bench("quality"))
    deltamem.main(cfg)
    found = rows(cfg, "quality")
    assert [row["id"] for row in found] == ["s0", "s1", "s2", "s3"]
    by_doc = {sample.id: sample for sample in samples()}
    for (state, text), row in zip(job.fake.seen, found, strict=True):
        sample = by_doc[row["id"]]
        assert state == write_of(sample.context)
        # The prompt of no document: an empty context.
        assert text == asked("", sample.question) + "<|im_end|>\n<|im_start|>assistant\n"
        assert row["setting"] == "document" and row["written"] == len(TOK.encode(state))
        assert row["prompt_tokens"] == len(TOK.encode(text))


def test_window_keeps_the_last_tokens_and_writes_the_text_before_them(job):
    cfg = job(bench("ruler"))
    deltamem.main(cfg)
    found = {row["id"]: row for row in rows(cfg, "ruler")}
    by_id = {sample.id: sample for sample in samples()}
    for state, text in job.fake.seen:
        sample = next(s for s in by_id.values() if f"|{s.question}" in text)
        assert text.startswith(asked(sample.context[-16:], sample.question))
        row = found[sample.id]
        assert row["setting"] == "window"
        if len(sample.context) <= 16:
            # The input fits in the window: no write, and the state is empty.
            assert state == "" and row["written"] == row["writes"] == 0
        else:
            assert state == write_of(sample.context[:-16])
            assert row["written"] == len(TOK.encode(state)) and row["writes"] == 1


def test_samples_of_one_input_share_one_write(job):
    cfg = job(bench("ruler"))
    deltamem.main(cfg)
    # d0 fits in the window: an empty write. d1 is written once for its two samples.
    old = [("abcdefghij" * 3)[:-16], ("0123456789" * 4)[:-16]]
    assert [TOK.decode(ids) for ids in job.fake.writes] == ["", *map(write_of, old)]
    first, second = job.fake.seen[1:3]
    assert first[0] == second[0] and first[1] != second[1]


def test_writes_are_cut_in_passes_of_the_write_length(job, monkeypatch):
    monkeypatch.setattr(deltamem, "WRITE", 10)
    cfg = job(bench("quality"))
    deltamem.main(cfg)
    for row in rows(cfg, "quality"):
        assert row["writes"] == -(-row["written"] // 10)


def test_rows_have_the_fields_of_the_harness(job):
    cfg = job(bench("ruler", max_answer=2))
    deltamem.main(cfg)
    first, *rest = rows(cfg, "ruler")
    wanted = {"id", "doc", "task", "length", "bin", "distance", "question", "golds", "method"}
    wanted |= {"answer", "answer_tokens", "capped", "prompt_tokens", "seconds", "score"}
    wanted |= {"setting", "written", "writes"}
    assert set(first) == wanted
    assert (first["method"], first["doc"], first["length"]) == ("deltamem", "d0", 11)
    assert (first["bin"], first["distance"], first["question"]) == (32, 4, "q0?")
    assert first["golds"] == ["ans"]
    # A budget of 2 tokens cuts "ans": the answer is capped, and its score is 0.
    for row in (first, *rest):
        assert (row["answer"], row["answer_tokens"], row["capped"]) == ("an", 2, True)
        assert row["score"] == 0.0 and row["seconds"] >= 0
    assert "bin" not in rest[0] and "distance" not in rest[0]


def test_a_thinking_prompt_gets_the_start_of_the_thought(job):
    cfg = job(bench("ruler", thinking=True))
    deltamem.main(cfg)
    for row in rows(cfg, "ruler"):
        assert row["answer"] == deltamem.THINK + "ans" and not row["capped"]


def test_job_skips_done_samples_and_a_line_that_a_stop_cut_off(job):
    cfg = job(bench("ruler"))
    path = cfg.out / "toy" / "ruler" / "deltamem.jsonl"
    append_rows(path, [{"id": "s1", "score": 0.5}])
    path.write_text(path.read_text() + '{"id": "s2", "sco')
    deltamem.main(cfg)
    found = rows(cfg, "ruler")
    assert [row["id"] for row in found] == ["s1", "s0", "s2", "s3"]
    assert found[0] == {"id": "s1", "score": 0.5}
    # s2 still gets the write of its input d1.
    assert job.fake.seen[1][0] == write_of(("abcdefghij" * 3)[:-16])
    # All done: no more rows, and no load.
    deltamem.main(cfg)
    assert len(rows(cfg, "ruler")) == 4 and len(job.loads) == 1


def test_shards_split_the_inputs(job, monkeypatch):
    cfg = job(bench("quality"))
    monkeypatch.setenv("FWEM_SHARDS", "2")
    for index in (0, 1):
        monkeypatch.setenv("FWEM_SHARD", str(index))
        deltamem.main(cfg)
    assert [row["id"] for row in rows(cfg, "quality", "deltamem.0.jsonl")] == ["s0", "s3"]
    assert [row["id"] for row in rows(cfg, "quality", "deltamem.1.jsonl")] == ["s1", "s2"]
    assert not (cfg.out / "toy" / "quality" / "deltamem.jsonl").exists()
    monkeypatch.setenv("FWEM_SHARD", "2")
    with pytest.raises(ValueError, match="FWEM_SHARD"):
        deltamem.main(cfg)


def test_job_runs_only_greedy_benches_of_the_lm_of_the_adapter(job, capsys):
    cfg = job(
        Bench("quality", methods=("full", "nodoc")),
        Bench("ruler", methods=("deltamem",)),
        bench("babilong", temperature=0.7),
    )
    deltamem.main(cfg)
    assert not (cfg.out / "toy").exists() and job.loads == []
    lines = capsys.readouterr().out
    assert '"skipped": "Qwen/Qwen3.5-4B"' in lines and '"temperature": 0.7' in lines
    assert '"benches": 0' in lines


def test_one_load_for_each_revision_of_the_lm(job):
    cfg = job(bench("ruler", revision="abc"), bench("quality", revision="abc"))
    deltamem.main(cfg)
    assert job.loads == [(deltamem.MODEL, "abc")]
    assert len(rows(cfg, "ruler")) == len(rows(cfg, "quality")) == 4


class Code:
    """Stand-in of `deltamem.core.delta`: the switch of the writes and one state."""

    def __init__(self, state):
        self.enabled, self.resets, self.state = True, 0, state

    def reset_delta_mem_states(self, lm):
        self.resets += 1

    def set_delta_mem_write_enabled(self, lm, enabled):
        self.enabled = enabled

    def iter_delta_mem_modules(self, lm):
        yield "model.layers.0.self_attn", types.SimpleNamespace(delta_state=self.state)


def tiny_qwen3():
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
    )
    torch.manual_seed(0)
    return Qwen3ForCausalLM(config).eval()


def passes(lm, code):
    # The length of each LM pass, whether it had a cache, and whether the writes were on.
    found = []

    def hook(module, args, kwargs):
        cached = kwargs.get("past_key_values") is not None
        found.append((kwargs["input_ids"].shape[1], cached, kwargs.get("use_cache"), code.enabled))

    lm.register_forward_pre_hook(hook, with_kwargs=True)
    return found


def test_a_write_is_passes_of_the_write_length_with_no_cache(monkeypatch):
    monkeypatch.setattr(deltamem, "WRITE", 8)
    lm = tiny_qwen3()
    code = Code(torch.ones(1, 8, 8))
    found = passes(lm, code)
    memory = deltamem.DeltaMem(lm, code)
    memory.reset()
    assert memory.write(list(range(20))) == 3 and code.resets == 1
    assert found == [(8, False, False, True), (8, False, False, True), (4, False, False, True)]
    assert memory.write([]) == 0 and len(found) == 3
    code.state = torch.zeros(1, 8, 8)
    with pytest.raises(RuntimeError, match="at zero"):
        memory.write([1, 2, 3])


@torch.no_grad()
def test_answer_is_greedy_with_the_writes_off():
    lm = tiny_qwen3()
    code = Code(torch.ones(1, 8, 8))
    memory = deltamem.DeltaMem(lm, code)
    prompt = [5, 9, 2, 33, 7]
    found = passes(lm, code)
    out = memory.answer(prompt, (), 6)
    # The prompt in one pass with a new cache, then one token per pass, all with the writes off.
    assert found == [(5, True, True, False)] + [(1, True, True, False)] * 6
    assert code.enabled
    # The greedy answer of passes over the whole sequence with no cache.
    seq, greedy = list(prompt), []
    for _ in range(6):
        token = int(lm(input_ids=torch.tensor([seq])).logits[0, -1].argmax())
        greedy.append(token)
        seq.append(token)
    assert out == greedy
    # An end token stops the answer before it.
    stop = greedy.index(greedy[2])
    assert memory.answer(prompt, (greedy[2],), 6) == greedy[:stop]


def test_their_code_comes_from_the_clone(monkeypatch, tmp_path):
    cfg = HarnessConfig(repos=tmp_path)
    with pytest.raises(FileNotFoundError, match="declare-lab/delta-Mem"):
        deltamem.import_code(cfg)
    core = tmp_path / deltamem.REPO / "deltamem" / "core"
    core.mkdir(parents=True)
    (core.parent / "__init__.py").write_text("")
    (core / "__init__.py").write_text("")
    (core / "delta.py").write_text("FROM = 'clone'\n")
    monkeypatch.setattr(sys, "path", list(sys.path))
    for name in ("deltamem", "deltamem.core", "deltamem.core.delta"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    assert deltamem.import_code(cfg).FROM == "clone"
    assert sys.path[0] == str(tmp_path / deltamem.REPO)
    for name in ("deltamem", "deltamem.core", "deltamem.core.delta"):
        sys.modules.pop(name, None)
