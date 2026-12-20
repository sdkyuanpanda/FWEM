"""Doc-to-LoRA in the harness (fwem/eval/rivals/d2l.py).

CPU, no network, no weights. Stand-ins: their code (a document in their template is
`[document]`, cut into chunks of at most `max_chunk_len` tokens), their model (the LoRA of a
chunk is the sum of its ids, and the answer is the sum of the LoRAs that it reads, in digits),
and a tokenizer with one token per character.
"""

import re
import sys
import types

import pytest
import torch
from einops import rearrange

from fwem.eval import baselines, benchmarks
from fwem.eval import config as harness
from fwem.eval.config import Bench, HarnessConfig
from fwem.eval.rivals import d2l
from fwem.eval.sample import Sample, append_rows, read_rows

REVISION = "abc123"
# 27 tokens in the template: chunks of 8, 8, 8, and 3 tokens.
LONG = "abcdefghijklmnopqrstuvwxy"


class Tok:
    """Stand-in tokenizer: one token per character, and one for each end of `d2l.ENDS`."""

    SPECIAL = ("<|im_end|>", "<|endoftext|>")
    PARTS = re.compile("|".join(map(re.escape, SPECIAL)) + "|.", re.S)
    pad_token_id = 0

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

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt
        turns = "".join(f"<{m['role']}>{m['content']}<|im_end|>" for m in messages)
        return turns + "<a>" + (d2l.THINK if enable_thinking else "")


TOK = Tok()
ENDS = [1, 2]


class Their:
    """Stand-in for their code: the template of a document and its chunks."""

    def __init__(self):
        self.splits = []

    def tokenize(self, samples, tokenizer):
        return {"ctx_ids": [tokenizer.encode(f"[{c.strip()}]") for c in samples["context"]]}

    def split(self, sample, **kwargs):
        self.splits.append(kwargs)
        ids, size = sample["ctx_ids"], kwargs["max_chunk_len"]
        chunks = [ids[first : first + size] for first in range(0, len(ids), size)]
        return {"ctx_ids": chunks, "n_ctx_chunks": len(chunks)}


class Model:
    """Stand-in for their model. It keeps each call of the hypernetwork and of generate."""

    device = torch.device("cpu")

    def __init__(self):
        self.writes = []
        self.calls = []
        self.generated_loras = None

    def generate_weights(self, ctx_ids, ctx_attn_mask):
        self.writes.append((ctx_ids, ctx_attn_mask))
        sums = rearrange((ctx_ids * ctx_attn_mask).sum(-1).float(), "n -> n 1 1 1")
        return {"down_proj": {"A": sums, "B": -sums}}, None

    def generate(self, *, n_ctx_chunks, input_ids, max_new_tokens, eos_token_id, **more):
        call = {"chunks": n_ctx_chunks.tolist(), "prompt": input_ids[0].tolist()}
        call |= {"limit": max_new_tokens, "ends": eos_token_id, **more}
        self.calls.append(call)
        lora = self.generated_loras["down_proj"]["A"]
        assert lora.shape[0] == n_ctx_chunks.sum()
        reply = TOK.encode(str(int(lora.sum()))) + [eos_token_id[0]]
        return torch.tensor([input_ids[0].tolist() + reply[:max_new_tokens]])


def total(context):
    return str(sum(TOK.encode(f"[{context}]")))


def samples():
    # d0 has two samples and 4 chunks; d1 and d2 have one chunk each.
    out = []
    for name, doc, context in (("s0", "d0", LONG), ("s1", "d0", LONG), ("s2", "d1", "xyz")):
        out.append(Sample("toy", name, doc, context, f"q{name}", [total(context)], task="t"))
    out.append(Sample("toy", "s3", "d2", "xyzq", "qs3", [total("xyzq")], length=6))
    out[0].meta = {"bin": 1024, "distance": 7}
    return out


def prompt(sample, context, *, thinking=False):
    del thinking
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": f"{context}|{sample.question}"},
    ]


@pytest.fixture
def job(monkeypatch, tmp_path):
    their, model, loads, toks = Their(), Model(), [], []

    def load(code, revision):
        loads.append((code, revision))
        return model

    def plan(*benches):
        monkeypatch.setitem(harness.PLANS, "test", lambda: benches)

    monkeypatch.setattr(d2l, "code", lambda repo: their)
    monkeypatch.setattr(d2l, "load", load)
    monkeypatch.setattr(d2l.AutoTokenizer, "from_pretrained", lambda *a, **k: toks.append(k) or TOK)
    monkeypatch.setattr(benchmarks, "load", lambda bench, cfg: samples())
    monkeypatch.setattr(benchmarks, "prompt", prompt)
    monkeypatch.setattr(benchmarks, "score", lambda s, answer: {"score": float(answer in s.golds)})
    monkeypatch.setattr(d2l, "CHUNK", 8)
    monkeypatch.setattr(d2l, "GROUP", 2)
    monkeypatch.delenv("FWEM_SHARD", raising=False)
    monkeypatch.delenv("FWEM_SHARDS", raising=False)
    plan(Bench("toy", methods=("d2l",), model=d2l.MODEL, revision=REVISION))
    cfg = HarnessConfig(plan="test", out=tmp_path, max_answer=8)
    return types.SimpleNamespace(
        cfg=cfg, their=their, model=model, loads=loads, toks=toks, plan=plan
    )


def rows_of(job, name="d2l.jsonl"):
    return read_rows(job.cfg.out / "test" / "toy" / name)


def test_a_document_is_written_once_in_groups_and_its_samples_share_its_lora(job):
    d2l.main(job.cfg)
    rows = rows_of(job)
    assert [row["id"] for row in rows] == ["s0", "s1", "s2", "s3"]
    # d0 in calls of 2 chunks, then d1 and d2. The chunk of 3 tokens has pads and a mask.
    assert [tuple(ids.shape) for ids, _ in job.model.writes] == [(2, 8), (2, 8), (1, 5), (1, 6)]
    template = TOK.encode(f"[{LONG}]")
    ids, mask = job.model.writes[1]
    assert ids.tolist() == [template[16:24], template[24:] + [0] * 5]
    assert mask.tolist() == [[1] * 8, [1] * 3 + [0] * 5]
    # The answer is the sum of the LoRAs that generate reads: all chunks of its own document.
    for row, sample in zip(rows, samples(), strict=True):
        assert row["answer"] == sample.golds[0] and row["score"] == 1.0
    assert [call["chunks"] for call in job.model.calls] == [[4], [4], [1], [1]]
    assert [row["chunks"] for row in rows] == [4, 4, 1, 1]
    assert job.loads == [(job.their, REVISION)] and job.toks == [{"revision": REVISION}]


def test_chunks_are_those_of_their_evaluation(job):
    d2l.main(job.cfg)
    wanted = {"model_name_or_path": d2l.MODEL, "num_chunk_probs": None, "max_chunk_len": 8}
    wanted |= {"min_chunk_len": -1, "max_num_split": None, "is_train": False}
    assert job.their.splits == [wanted] * 3


def test_write_keeps_the_order_of_the_chunks(monkeypatch):
    monkeypatch.setattr(d2l, "GROUP", 3)
    model = Model()
    loras = d2l.write(model, [[1, 2, 3], [4], [5, 6], [7, 8, 9]])
    assert loras["down_proj"]["A"].flatten().tolist() == [6, 4, 11, 24]
    assert loras["down_proj"]["B"].flatten().tolist() == [-6, -4, -11, -24]
    assert [tuple(ids.shape) for ids, _ in model.writes] == [(3, 3), (1, 3)]


def test_rows_have_the_fields_of_the_harness_and_the_prompt_of_no_document(job):
    d2l.main(job.cfg)
    rows = rows_of(job)
    wanted = {"id", "doc", "task", "length", "bin", "distance", "question", "golds", "method"}
    wanted |= {"answer", "answer_tokens", "capped", "prompt_tokens", "seconds", "score"}
    assert set(rows[0]) == wanted | {"chunks", "write_seconds"}
    assert "bin" not in rows[1] and rows[3]["length"] == 6
    for row, sample, call in zip(rows, samples(), job.model.calls, strict=True):
        nodoc = baselines.ask(TOK, Bench("toy"), sample, "")
        assert call["prompt"] == nodoc and row["prompt_tokens"] == len(nodoc)
        assert sample.context not in TOK.decode(call["prompt"])
        assert call["do_sample"] is False and call["limit"] == 8 and call["ends"] == ENDS
        assert call["pad_token_id"] == 0 and call["attention_mask"].tolist() == [[1] * len(nodoc)]
        assert row["method"] == "d2l" and row["answer_tokens"] == len(sample.golds[0])
        assert not row["capped"] and (row["question"], row["golds"]) == (
            sample.question,
            sample.golds,
        )
    # The two samples of d0 share its write, and each row has half of its seconds.
    assert rows[0]["write_seconds"] == rows[1]["write_seconds"]
    assert rows[0]["seconds"] >= rows[0]["write_seconds"] / 2


def test_an_answer_has_the_budget_and_the_mode_of_its_bench(job):
    job.plan(
        Bench(
            "toy", methods=("d2l",), model=d2l.MODEL, revision=REVISION, max_answer=2, thinking=True
        )
    )
    d2l.main(job.cfg)
    for row, sample in zip(rows_of(job), samples(), strict=True):
        assert row["answer"] == d2l.THINK + sample.golds[0][:2]
        assert row["answer_tokens"] == 2 and row["capped"] and row["score"] == 0.0
    assert all(call["limit"] == 2 for call in job.model.calls)


def test_a_job_skips_done_samples_and_their_documents(job):
    path = job.cfg.out / "test" / "toy" / "d2l.jsonl"
    append_rows(path, [{"id": "s0", "score": 0.5}, {"id": "s2", "score": 0.5}])
    # A last line that a stop cut off.
    path.write_text(path.read_text() + '{"id": "s3", "sco')
    d2l.main(job.cfg)
    rows = read_rows(path)
    assert [row["id"] for row in rows] == ["s0", "s2", "s1", "s3"]
    # d1 has no sample left: no write. s1 alone has the write of d0.
    assert [tuple(ids.shape) for ids, _ in job.model.writes] == [(2, 8), (2, 8), (1, 6)]
    assert rows[2]["seconds"] >= rows[2]["write_seconds"]
    d2l.main(job.cfg)
    assert len(read_rows(path)) == 4 and len(job.model.writes) == 3


def test_shards_take_every_other_document(job, monkeypatch):
    monkeypatch.setenv("FWEM_SHARDS", "2")
    for shard in (0, 1):
        monkeypatch.setenv("FWEM_SHARD", str(shard))
        d2l.main(job.cfg)
    assert [row["id"] for row in rows_of(job, "d2l.0.jsonl")] == ["s0", "s1", "s3"]
    assert [row["id"] for row in rows_of(job, "d2l.1.jsonl")] == ["s2"]
    assert not (job.cfg.out / "test" / "toy" / "d2l.jsonl").exists()
    monkeypatch.setenv("FWEM_SHARD", "2")
    with pytest.raises(ValueError, match="FWEM_SHARD"):
        d2l.main(job.cfg)


def test_no_model_loads_without_a_bench_of_its_lm(job):
    # No method d2l, the backbone (no weights of D2L for it), and sampling.
    job.plan(
        Bench("toy", methods=("full", "nodoc")),
        Bench("backbone", methods=("d2l",)),
        Bench("sampled", methods=("d2l",), model=d2l.MODEL, temperature=0.7),
    )
    d2l.main(job.cfg)
    assert job.loads == [] and job.toks == [] and not (job.cfg.out / "test").exists()


def test_benches_of_two_revisions_stop_the_job(job):
    job.plan(
        Bench("toy", methods=("d2l",), model=d2l.MODEL, revision="a"),
        Bench("two", methods=("d2l",), model=d2l.MODEL),
    )
    with pytest.raises(ValueError, match="revisions"):
        d2l.main(job.cfg)
    assert job.loads == []


def test_load_gives_the_revision_to_both_copies_of_the_lm(monkeypatch):
    calls = []

    def get_model(name, train, requires_grad, use_flash_attn=True, model_kwargs=None, **more):
        calls.append((name, train, model_kwargs, more.get("use_q_lora", False)))
        return name

    class Modulated:
        @classmethod
        def from_state_dict(cls, state, **kwargs):
            # As their code: the LM with `base_model_kwargs`, then the 4-bit copy with no kwargs.
            name = state["base_model_name_or_path"]
            more = kwargs["base_model_kwargs"]
            hypernet.get_model(name, train=False, requires_grad=False, model_kwargs=more)
            hypernet.get_model(name, train=False, requires_grad=False, use_q_lora=True)
            made = cls()
            made.kwargs, made.modes = kwargs, []
            return made

        def enable_iterative_mode(self, on):
            self.modes.append(on)

        def eval(self):
            self.evaluated = True
            return self

    hypernet = types.ModuleType("hypernet")
    hypernet.get_model, hypernet.ModulatedPretrainedModel = get_model, Modulated
    loaded = []

    def fake_load(path, **kwargs):
        loaded.append((path, kwargs))
        return {"base_model_name_or_path": d2l.MODEL}

    monkeypatch.setattr(d2l, "fetch", lambda: "ckpt.bin")
    monkeypatch.setattr(torch, "load", fake_load)
    model = d2l.load(types.SimpleNamespace(hypernet=hypernet), REVISION)
    pinned = {"revision": REVISION}
    assert calls == [(d2l.MODEL, False, pinned, False), (d2l.MODEL, False, pinned, True)]
    assert hypernet.get_model is get_model
    assert loaded == [("ckpt.bin", {"map_location": "cuda", "weights_only": False})]
    wanted = {"train": False, "base_model_kwargs": pinned, "use_flash_attn": True}
    assert model.kwargs == wanted | {"use_sequence_packing": False}
    assert model.modes == [True] and model.evaluated


def test_code_imports_their_modules_from_the_clone(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError, match="Doc-to-LoRA"):
        d2l.code(tmp_path / "none")
    root = tmp_path / "doc-to-lora" / "src" / "ctx_to_lora"
    for part in ("", "data", "modeling"):
        (root / part).mkdir(parents=True, exist_ok=True)
        (root / part / "__init__.py").write_text("")
    funcs = "def tokenize_ctx_text(samples, tokenizer):\n    return 't'\n\n\n"
    funcs += "def split_too_long_ctx(sample, **kwargs):\n    return 's'\n"
    (root / "data" / "processing.py").write_text(funcs)
    (root / "modeling" / "hypernet.py").write_text("NAME = 'hypernet'\n")
    monkeypatch.setattr(sys, "path", list(sys.path))
    try:
        their = d2l.code(tmp_path / "doc-to-lora")
        assert their.tokenize(None, None) == "t" and their.split(None) == "s"
        assert their.hypernet.NAME == "hypernet"
        assert sys.path[0] == str(tmp_path / "doc-to-lora" / "src")
    finally:
        for name in [name for name in sys.modules if name.startswith("ctx_to_lora")]:
            del sys.modules[name]
