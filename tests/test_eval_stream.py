import copy
import csv
import math
import re
import string

import pytest
import torch

from fwem.config import ModelConfig
from fwem.eval import benchmarks, cost, fwem, stream
from fwem.eval import config as harness
from fwem.eval.config import Bench, HarnessConfig
from fwem.eval.sample import Sample, append_rows, read_rows
from fwem.models import FWEM, Backbone
from fwem.models.cache import new_cache
from tests.conftest import tiny_lm

# The rotary layout of Qwen3.5-4B (config.json of the checkpoint).
REAL_ROPE = {
    "mrope_interleaved": True,
    "mrope_section": [11, 11, 10],
    "rope_type": "default",
    "rope_theta": 10000000,
    "partial_rotary_factor": 0.25,
}
YARN = {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 64}


def ids(n, seed=0):
    return torch.randint(0, 128, (n,), generator=torch.Generator().manual_seed(seed))


def close(a, b):
    torch.testing.assert_close(a.float(), b.float(), atol=1e-4, rtol=1e-3)


def deep_backbone():
    # Two attention layers (3 and 7), so Gated DeltaNet layers 4 to 6 read evicted attention.
    from transformers import Qwen3_5ForCausalLM

    config = copy.deepcopy(tiny_lm().config)
    config.num_hidden_layers = 8
    config.layer_types = config.layer_types * 2
    torch.manual_seed(0)
    return Backbone(Qwen3_5ForCausalLM(config))


def layers_of(backbone, kind):
    return [i for i, k in enumerate(backbone.lm.config.layer_types) if k == kind]


@torch.no_grad()
def streamed(backbone, sinks, window):
    # Streams 70 tokens in chunks of 16 and generates 6 tokens. Returns the cache, the last
    # hidden state of the prompt, and the input and output of each attention and Gated
    # DeltaNet module, call by call.
    calls, hooks = {}, []
    for i, layer in enumerate(backbone.lm.model.layers):
        module = layer.self_attn if hasattr(layer, "self_attn") else layer.linear_attn
        calls[i] = []

        def hook(module, args, kwargs, output, i=i):
            out = output[0] if isinstance(output, tuple) else output
            calls[i].append((kwargs["hidden_states"], out))

        hooks.append(module.register_forward_hook(hook, with_kwargs=True))
    cache = stream.sink_cache(backbone, sinks, window)
    state = stream.prefill(backbone, ids(70), cache)
    stream.generate(backbone, state, cache, (), 6)
    for handle in hooks:
        handle.remove()
    return cache, state, calls


def seen(before, sinks, window):
    # The tokens in the cache before a call: the sinks and the last `window` tokens.
    if before <= sinks + window:
        return list(range(before))
    return list(range(sinks)) + list(range(before - window, before))


@torch.no_grad()
def test_without_eviction_stream_is_the_plain_cache(backbone, monkeypatch):
    monkeypatch.setattr(stream, "CHUNK", 16)
    x = ids(50)
    sink, plain = stream.sink_cache(backbone, 5, 60), backbone.cache()
    for part in x.split(16):
        assert torch.equal(backbone(part, sink), backbone(part, plain))
    state = stream.prefill(backbone, ids(4, seed=1), sink)
    assert torch.equal(state, stream.prefill(backbone, ids(4, seed=1), plain))
    out = stream.generate(backbone, state, sink, (), 6)
    assert out == stream.generate(backbone, state, plain, (), 6)
    assert sink.get_seq_length() == plain.get_seq_length() == 60


@torch.no_grad()
def test_attention_reads_sinks_and_window_at_cache_positions(monkeypatch):
    backbone = deep_backbone()
    monkeypatch.setattr(stream, "CHUNK", 16)
    sinks, window = 5, 20
    cache, state, calls = streamed(backbone, sinks, window)
    rotary = backbone.lm.model.rotary_emb
    for i in layers_of(backbone, "full_attention"):
        attention = backbone.lm.model.layers[i].self_attn
        inputs = torch.cat([h for h, _ in calls[i]], 1)
        before = 0
        for h, out in calls[i]:
            # The kept tokens and the new ones as one causal sequence at the places of the
            # cache, with no cache.
            seq = torch.cat([inputs[:, seen(before, sinks, window)], h], 1)
            places = torch.arange(seq.shape[1])[None]
            ref = attention(seq, rotary(seq, places), None)[0]
            close(out, ref[:, -h.shape[1] :])
            before += h.shape[1]
        assert before == 76 and cache.layers[i].get_seq_length() == sinks + window
    # The window changes what the LM computes: the test sees an eviction.
    plain = backbone.cache()
    assert not torch.allclose(stream.prefill(backbone, ids(70), plain), state, atol=1e-3)


@torch.no_grad()
def test_delta_states_carry_over_the_whole_input(monkeypatch):
    backbone = deep_backbone()
    monkeypatch.setattr(stream, "CHUNK", 16)
    cache, _, calls = streamed(backbone, 5, 20)
    for i in layers_of(backbone, "linear_attention"):
        # One pass of the layer over all its inputs, with a new cache.
        inputs = torch.cat([h for h, _ in calls[i]], 1)
        plain = new_cache(backbone.lm.config)
        backbone.lm.model.layers[i].linear_attn(hidden_states=inputs, cache_params=plain)
        ours, theirs = cache.layers[i], plain.layers[i]
        close(ours.recurrent_states[0], theirs.recurrent_states[0])
        close(ours.conv_states[0], theirs.conv_states[0])


def test_rotating_back_gives_the_keys_of_the_new_positions(backbone):
    from transformers import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding as Rotary
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    real = Qwen3_5TextConfig(head_dim=256, rope_parameters=REAL_ROPE)
    long = Qwen3_5TextConfig(head_dim=256, rope_parameters=REAL_ROPE | YARN)
    cases = [(backbone.lm.model.rotary_emb, 16), (Rotary(real), 256), (Rotary(long), 256)]
    assert cases[2][0].attention_scaling == pytest.approx(1 + 0.1 * math.log(4))
    # The LM computes p * theta in fp32: at p near 100 an angle is 1e-5 off.
    exact = {"atol": 1e-4, "rtol": 0}
    places = torch.arange(100, 130)
    for rotary, dim in cases:
        keys = torch.randn(1, 2, 30, dim, generator=torch.Generator().manual_seed(3))

        def at(places, rotary=rotary, keys=keys):
            cos, sin = rotary(keys, places[None])
            return apply_rotary_pos_emb(keys, keys, cos, sin)[1]

        back = stream.rotate(at(places), -90, rotary)
        torch.testing.assert_close(back, at(places - 90), **exact)
        torch.testing.assert_close(stream.rotate(at(places), 7, rotary), at(places + 7), **exact)
        # Only the first quarter of a head turns.
        assert torch.equal(back[..., dim // 4 :], keys[..., dim // 4 :])


class Tok:
    """Stand-in tokenizer with the chat template of Qwen3.5: one token per sign."""

    SPECIAL = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>")
    SIGNS = SPECIAL + tuple(string.ascii_letters + string.digits + " \n.,:?")
    PARTS = re.compile("|".join(map(re.escape, SPECIAL)) + "|.", re.S)

    def encode(self, text, add_special_tokens=False):
        return [self.SIGNS.index(part) for part in self.PARTS.findall(text)]

    def decode(self, ids, skip_special_tokens=False):
        start = len(self.SPECIAL) if skip_special_tokens else 0
        return "".join(self.SIGNS[i] if i < len(self.SIGNS) else "#" for i in ids if i >= start)

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and enable_thinking in (False, True)
        turns = [f"<|im_start|>{m['role']}\n{m['content'].strip()}<|im_end|>\n" for m in messages]
        start = "<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"
        return "".join(turns) + "<|im_start|>assistant\n" + start


def samples():
    letters = string.ascii_lowercase
    out = []
    for n in range(4):
        context = " ".join(letters[(n + k) % 26] * 3 for k in range(20 + 3 * n))
        question = f"Where is {n}?"
        sample = Sample("fake", f"s{n}", f"d{n // 2}", context, question, ["aaa"], task="t1")
        sample.length = len(context)
        sample.meta = {"bin": "short", "distance": 7} if n % 2 == 0 else {}
        out.append(sample)
    return out


def prompt(sample, context, *, thinking=False):
    return [
        {"role": "system", "content": "Answer from the text."},
        {"role": "user", "content": f"{context}\n\nQuestion: {sample.question}"},
    ]


def two_turns(sample, context, *, thinking=False):
    # The prompts of compaction: the document, then the question, as two user turns.
    return [
        {"role": "system", "content": "Answer from the text."},
        {"role": "user", "content": context.strip()},
        {"role": "user", "content": f"Question: {sample.question}"},
    ]


def score(sample, answer):
    return {"score": float(sample.golds[0] in answer)}


@pytest.fixture
def job(backbone, monkeypatch, tmp_path):
    # The harness on the tiny LM, with stand-ins for the benchmark interface. Only "fake"
    # has streaming rows: "other" has no such method, "lm" another LM, "sampled" sampling.
    plan = (
        Bench("fake", methods=("stream",)),
        Bench("other", methods=("full",)),
        Bench("lm", methods=("stream",), model="org/other-lm"),
        Bench("sampled", methods=("stream",), temperature=0.7),
    )
    monkeypatch.setitem(harness.PLANS, "test", lambda: plan)
    monkeypatch.setattr(benchmarks, "load", lambda bench, cfg: samples())
    monkeypatch.setattr(benchmarks, "prompt", prompt)
    monkeypatch.setattr(benchmarks, "score", score)
    monkeypatch.setattr(stream.AutoTokenizer, "from_pretrained", lambda *a, **k: Tok())
    monkeypatch.setattr(stream.Backbone, "from_pretrained", lambda *a, **k: backbone)
    monkeypatch.setattr(stream, "CHUNK", 16)
    monkeypatch.delenv("FWEM_SHARD", raising=False)
    monkeypatch.delenv("FWEM_SHARDS", raising=False)
    return HarnessConfig(plan="test", out=tmp_path, window=24, max_answer=4)


def test_render_finds_the_prompt_before_and_after_the_context(monkeypatch):
    monkeypatch.setattr(benchmarks, "prompt", prompt)
    tok, sample = Tok(), samples()[1]
    out, sinks, after = stream.render(tok, sample)
    system = "<|im_start|>system\nAnswer from the text.<|im_end|>\n"
    assert tok.decode(out[:sinks]) == system + "<|im_start|>user\n"
    assert tok.decode(out[-after:]).startswith(f"\n\nQuestion: {sample.question}<|im_end|>")
    assert tok.decode(out[-after - 24 : -after]) == sample.context[-24:]


def test_render_of_two_user_turns_keeps_the_prompt_before_the_document(monkeypatch):
    monkeypatch.setattr(benchmarks, "prompt", two_turns)
    tok, sample = Tok(), samples()[1]
    out, sinks, after = stream.render(tok, sample, thinking=True)
    system = "<|im_start|>system\nAnswer from the text.<|im_end|>\n"
    assert tok.decode(out[:sinks]) == system + "<|im_start|>user\n"
    question = f"<|im_end|>\n<|im_start|>user\nQuestion: {sample.question}<|im_end|>\n"
    assert tok.decode(out[-after:]) == question + "<|im_start|>assistant\n<think>\n"
    assert tok.decode(out[sinks:-after]) == sample.context


def test_job_writes_rows_and_skips_done_samples(job, tmp_path):
    path = tmp_path / "test" / "fake" / "stream.jsonl"
    append_rows(path, [{"id": "s1", "score": 0.5}])
    stream.main(job)
    rows = read_rows(path)
    assert [row["id"] for row in rows] == ["s1", "s0", "s2", "s3"]
    assert rows[0] == {"id": "s1", "score": 0.5}
    first = rows[1]
    wanted = {"id", "doc", "task", "length", "bin", "distance", "question", "golds", "method"}
    wanted |= {"answer", "answer_tokens", "capped", "prompt_tokens", "seconds", "score"}
    assert set(first) == wanted
    assert first["method"] == "stream" and first["doc"] == "d0" and first["bin"] == "short"
    assert first["distance"] == 7
    # An answer is capped if it has the 4 tokens of its budget: it has no end.
    for row in rows[1:]:
        assert 0 <= row["answer_tokens"] <= 4 and row["capped"] == (row["answer_tokens"] == 4)
    assert (first["question"], first["golds"]) == ("Where is 0?", ["aaa"])
    assert "bin" not in rows[3] and "distance" not in rows[3]
    assert rows[3]["length"] == len(samples()[3].context)
    tok = Tok()
    text = tok.apply_chat_template(prompt(samples()[0], samples()[0].context), False, True, False)
    assert first["prompt_tokens"] == len(tok.encode(text))
    stream.main(job)
    assert len(read_rows(path)) == 4
    # No rows of a bench without the method, of another LM, or with sampling.
    assert [path.name for path in (tmp_path / "test").iterdir()] == ["fake"]


def test_job_removes_a_line_that_a_stop_cut_off(job, tmp_path):
    path = tmp_path / "test" / "fake" / "stream.jsonl"
    stream.main(job)
    text = path.read_text()
    path.write_text(text[:-10])
    stream.main(job)
    rows = read_rows(path)
    assert sorted(row["id"] for row in rows) == ["s0", "s1", "s2", "s3"]


def test_answer_has_the_mode_and_budget_of_its_bench(job, tmp_path, monkeypatch):
    plan = (Bench("fake", methods=("stream",), thinking=True, max_answer=2),)
    monkeypatch.setitem(harness.PLANS, "test", lambda: plan)
    stream.main(job)
    tok = Tok()
    rows = read_rows(tmp_path / "test" / "fake" / "stream.jsonl")
    for sample, row in zip(samples(), rows, strict=True):
        # The template opened the thought: the answer is the whole turn.
        assert row["answer"].startswith("<think>\n")
        # At most one sign per generated token.
        assert len(row["answer"]) - len("<think>\n") <= 2
        text = tok.apply_chat_template(prompt(sample, sample.context), False, True, True)
        assert row["prompt_tokens"] == len(tok.encode(text))


@torch.no_grad()
def test_job_with_a_long_window_gives_the_greedy_answer_of_full_context(job, backbone, tmp_path):
    job.window = 1000
    stream.main(job)
    tok = Tok()
    ends = (tok.encode("<|im_end|>")[0], tok.encode("<|endoftext|>")[0])
    rows = read_rows(tmp_path / "test" / "fake" / "stream.jsonl")
    for sample, row in zip(samples(), rows, strict=True):
        text = tok.apply_chat_template(prompt(sample, sample.context), False, True, False)
        cache = backbone.cache()
        state = backbone(torch.tensor(tok.encode(text)), cache)[-1]
        out = stream.generate(backbone, state, cache, ends, 4)
        assert row["answer"] == tok.decode(out, skip_special_tokens=True)


def test_shards_split_the_samples(job, tmp_path, monkeypatch):
    monkeypatch.setenv("FWEM_SHARDS", "2")
    for index in (0, 1):
        monkeypatch.setenv("FWEM_SHARD", str(index))
        stream.main(job)
    folder = tmp_path / "test" / "fake"
    assert [row["id"] for row in read_rows(folder / "stream.0.jsonl")] == ["s0", "s2"]
    assert [row["id"] for row in read_rows(folder / "stream.1.jsonl")] == ["s1", "s3"]
    assert not (folder / "stream.jsonl").exists()
    monkeypatch.setenv("FWEM_SHARD", "2")
    with pytest.raises(ValueError, match="FWEM_SHARD"):
        stream.main(job)


def test_yarn_changes_the_rotary_embedding_in_its_block_only(backbone):
    rotary = backbone.lm.model.rotary_emb
    with cost.yarn(backbone, 4.0, 48):
        inside = backbone.lm.model.rotary_emb
        assert inside.rope_type == "yarn"
        assert inside.attention_scaling == pytest.approx(1 + 0.1 * math.log(4))
    assert backbone.lm.model.rotary_emb is rotary and rotary.rope_type == "default"


@torch.no_grad()
def test_served_attention_and_buffer_give_the_hidden_states_of_the_lm(monkeypatch):
    backbone = deep_backbone()
    x = ids(50)
    plain = backbone.cache()
    reference = [backbone(part, plain) for part in x.split(16)]
    reference.append(backbone(ids(1, seed=2), plain))
    cost.serve(backbone)
    assert backbone.lm.config._attn_implementation == cost.ATTENTION
    for cache in (backbone.cache(), cost.buffer_cache(backbone, 51)):
        found = [backbone(part, cache) for part in x.split(16)]
        found.append(backbone(ids(1, seed=2), cache))
        for ours, theirs in zip(found, reference, strict=True):
            close(ours, theirs)
        assert cache.get_seq_length() == 51
    # Streaming with the served attention: the eviction of the attention layers is the same.
    monkeypatch.setattr(stream, "CHUNK", 16)
    served = streamed(backbone, 5, 20)[1]
    backbone.lm.set_attn_implementation("sdpa")
    close(served, streamed(backbone, 5, 20)[1])


def test_cost_reads_of_each_method_at_the_lengths_of_the_paper():
    cfg = HarnessConfig()
    assert harness.COST_LENGTHS[-1] == 1048576 and 512 * 1024 in harness.COST_LENGTHS
    # Full context: the engine of the nominal length, as in the runs; the input leaves room
    # for the decoded tokens.
    assert cost.reads("full", cfg, 200000) == (200000, 1.0)
    assert cost.reads("full", cfg, 262144) == (262144 - cost.DECODE, 1.0)
    assert cost.reads("full", cfg, 524288) == (524288 - cost.DECODE, 2.0)
    # 1M tokens do not fit: the last 1,010,000 tokens with the decoded ones.
    assert cost.reads("full", cfg, 1048576) == (1010000 - cost.DECODE, 4.0)
    assert cost.reads("nodoc", cfg, 524288) == (cost.SINKS, 1.0)
    assert cost.reads("window", cfg, 524288) == cost.reads("rag", cfg, 524288) == (8192, 1.0)
    assert cost.reads("notes", cfg, 524288) == (8192 + 1024, 1.0)
    # An input that fits in the window has no notes.
    assert cost.reads("notes", cfg, 8192) == (8192, 1.0)
    assert cost.reads("stream", cfg, 1048576) == (1048576, 1.0)
    assert cost.reads("fwem", cfg, 524288) == (8192, 1.0)
    assert cost.reads("fwem", cfg, 4096) == (4096, 1.0)
    with pytest.raises(ValueError, match="No cost"):
        cost.reads("unknown", cfg, 8192)


def test_cost_rows_on_cpu(backbone, monkeypatch, tmp_path):
    monkeypatch.setattr(stream, "CHUNK", 16)
    monkeypatch.setattr(fwem, "CHUNK", 16)
    monkeypatch.setattr(cost, "COST_LENGTHS", (32, 64, 128))
    monkeypatch.setattr(cost, "DECODE", 3)
    monkeypatch.setattr(cost, "SINKS", 4)
    monkeypatch.setattr(cost.Backbone, "from_pretrained", lambda *a, **k: backbone)
    mcfg = ModelConfig(emb_hidden=32, head_hidden=48, layer_heads=4, layer_hidden=96, max_reads=2)
    runner = fwem.FWEMRunner(FWEM(mcfg, Backbone(tiny_lm())), Tok())
    monkeypatch.setattr(fwem, "load", lambda *a, **k: (Tok(), runner))
    # Engines of 48 tokens, 96 with factor 2, and 100 (not 192) with factor 4.
    cfg = HarnessConfig(out=tmp_path, window=24, write=16, native=48, longest=100, notes=8)
    methods = ("full", "nodoc", "window", "rag", "notes", "stream", "fwem")
    assert cost.METHODS == methods
    assert cost.todo(cfg) == [(m, n) for m in methods for n in (32, 64, 128)]
    cost.main(cfg)
    with (tmp_path / "cost.csv").open() as f:
        header = f.readline().strip()
        rows = list(csv.DictReader(f, header.split(",")))
    assert header == ",".join(cost.COLUMNS)
    keys = [(row["method"], int(row["context_len"])) for row in rows]
    assert keys == [(m, n) for m in methods for n in (32, 64, 128)]
    assert cost.todo(cfg) == []
    for row in rows:
        assert row["peak_gb"] == ""
        assert float(row["prefill_s_per_1k"]) > 0 and float(row["decode_ms_per_token"]) > 0
    # No CUDA: the math kernel of SDPA.
    notes = {}
    for key, row in zip(keys, rows, strict=True):
        notes[key] = row["notes"].removesuffix("; attention: math")
    assert [notes["full", n] for n in (32, 64, 128)] == [
        "attention: math",
        "yarn x2",
        "cut to the last 97 tokens; yarn x4",
    ]
    assert notes["nodoc", 64] == "reads a prompt of 4 tokens and no input"
    assert notes["window", 64] == "reads the last 24 tokens"
    assert notes["rag", 64].startswith("reads 24 tokens of retrieved and recent text")
    assert notes["notes", 64].startswith("reads 8 tokens of notes and the last 24 tokens; ")
    assert "the cost of writing the notes is the seconds of the rows" in notes["notes", 64]
    assert notes["stream", 64] == "4 sinks and 24 recent tokens in the attention layers"
    assert notes["fwem", 64].startswith(
        "writes 40 evicted tokens in 3 writes, reads the last 24 recent tokens, "
    )
    assert "memory reads" in notes["fwem", 64]
    assert not (tmp_path / "cost.csv.tmp").exists()


def test_device_selection(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert stream._device() == torch.device("cuda")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert stream._device() == torch.device("mps")

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert stream._device() == torch.device("cpu")
