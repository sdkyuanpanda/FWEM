"""CPU unit tests for FWEM evaluation (fwem/eval/fwem.py), config plans, and cost profiling."""

import csv
import dataclasses
import importlib.util
import json
import re
import string
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from fwem.config import ATTN_LORA_TARGETS, ModelConfig
from fwem.eval import benchmarks, config, cost, fwem, report
from fwem.eval.config import FWEM_FILE, FWEM_REPO, Bench, HarnessConfig
from fwem.eval.sample import Sample, append_rows, read_rows
from fwem.format import write_start
from fwem.models import FWEM, Backbone
from tests.conftest import tiny_lm

SYSTEM = "Answer from the text."


class Tok:
    """Stand-in tokenizer with a Qwen3.5-like chat template: one token per sign."""

    SPECIAL = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>")
    SIGNS = SPECIAL + tuple(string.ascii_letters + string.digits + " \n.,:?|")
    PARTS = re.compile("|".join(map(re.escape, SPECIAL)) + "|.", re.S)

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [self.SIGNS.index(part) for part in self.PARTS.findall(text)]

    def decode(self, ids, skip_special_tokens=False):
        start = len(self.SPECIAL) if skip_special_tokens else 0
        return "".join(self.SIGNS[i] if i < len(self.SIGNS) else "#" for i in ids if i >= start)

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking=False):
        assert not tokenize and add_generation_prompt
        turns = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
        tail = "<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"
        return "".join(turns) + "<|im_start|>assistant\n" + tail


TOK = Tok()
ENDS = (TOK.encode("<|im_end|>")[0], TOK.encode("<|endoftext|>")[0])


def tiny_cfg(lora: int = 0, max_reads: int = 2, answer_reads: int = 4) -> ModelConfig:
    return ModelConfig(
        lm="tiny/qwen3.5",
        revision="rev0",
        emb_hidden=32,
        head_hidden=48,
        layer_heads=4,
        layer_hidden=96,
        max_reads=max_reads,
        answer_reads=answer_reads,
        lora=lora,
        lora_alpha=32,
        lora_targets=ATTN_LORA_TARGETS if lora else ModelConfig.lora_targets,
    )


def tiny_fwem(lora: int = 0, max_reads: int = 2, answer_reads: int = 4) -> FWEM:
    mcfg = tiny_cfg(lora=lora, max_reads=max_reads, answer_reads=answer_reads)
    torch.manual_seed(7)
    backbone = Backbone(tiny_lm(), cfg=mcfg)
    torch.manual_seed(11)
    model = FWEM(mcfg, backbone)
    if lora:
        with torch.no_grad():
            for param in backbone.adapter.values():
                param.normal_(0.0, 0.05)
    model.eval()
    return model


def save_ckpt(path: Path, model: FWEM, step: int = 42, *, targets_as_list: bool = False) -> Path:
    cfg_dict = {"model": asdict(model.cfg)}
    if targets_as_list:
        cfg_dict["model"]["lora_targets"] = list(cfg_dict["model"]["lora_targets"])
        cfg_dict["model"]["obsolete_field"] = 999
    state = {name: mod.state_dict() for name, mod in model.modules_to_save().items()}
    # Include legacy auxiliary heads to verify they are ignored on load.
    state["contrast"] = {"proj.weight": torch.zeros(2, 2)}
    state["parts"] = {"proj.weight": torch.zeros(2, 2)}
    torch.save({"step": step, "model": state, "opt": [], "cfg": cfg_dict}, path)
    return path


class FakeMemory:
    """Stand-in `Memory` tracking writes, prefix prefills, and answer calls."""

    def __init__(self, reply: str = "ans"):
        self.reply = reply
        self.writes: list[tuple[list[int], int]] = []
        self.prefixes: list[list[int]] = []
        self.calls: list[dict] = []

    def write(self, ids: list[int], chunk: int):
        self.writes.append((list(ids), chunk))
        if not ids:
            return None, 0
        return ("store", tuple(ids)), -(-len(ids) // chunk)

    def prefill_prefix(self, ids: list[int]):
        self.prefixes.append(list(ids))
        return ("prefix", tuple(ids))

    def answer(self, prompt, ends, limit, store, policy, base_cache=None):
        assert ends == ENDS
        self.calls.append(
            {
                "prompt": list(prompt),
                "store": store,
                "policy": policy,
                "base_cache": base_cache,
                "limit": limit,
            }
        )
        out = TOK.encode(self.reply)
        capped = len(out) > limit
        out = out[:limit]
        reads = 0 if store is None or policy.mode == "none" else 2
        reads_start = 0 if reads == 0 else 1
        return out, reads, reads_start, 0.65, not capped


def prompt_fn(sample, context, *, thinking=False):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{context}|{sample.question}"},
    ]


def score_fn(sample, answer):
    return {"score": float(sample.golds[0] in answer)}


def make_samples(long_prefix: bool = False) -> list[Sample]:
    pad = ("x" * 60 + " ") if long_prefix else ""
    contexts = {
        "d0": "short text.",
        "d1": pad + "abcdefghij" * 3,
        "d2": pad + "0123456789" * 4,
    }
    docs = ("d0", "d1", "d1", "d2")
    out = []
    for n, doc in enumerate(docs):
        sample = Sample("toy", f"s{n}", doc, contexts[doc], f"q{n}?", ["ans"], task="t1")
        sample.length = len(sample.context)
        sample.meta = {"bin": 32, "distance": 4} if n == 0 else {}
        out.append(sample)
    return out


# ---------------------------------------------------------------------------
# Config & policies
# ---------------------------------------------------------------------------


def test_policies_and_config_plans(monkeypatch):
    assert fwem.METHODS == tuple(fwem.POLICIES)
    assert all("." not in name for name in fwem.POLICIES)
    assert len(fwem.POLICIES) == 16
    assert fwem.POLICIES["fwem"] == fwem.Policy("window", "gate", 0.0)
    assert fwem.POLICIES["fwem_doc"] == fwem.Policy("document", "gate", 0.0)

    ablate = config.PLANS["fwem_ablate"]()
    assert [b.name for b in ablate] == [
        "quality",
        "longhealth",
        "qasper",
        "narrativeqa",
        "babilong",
    ]
    for bench in ablate:
        assert all(m in fwem.POLICIES for m in bench.methods)
    assert ablate[0].methods == (
        "fwem_doc_tau_m05",
        "fwem_doc_tau_m03",
        "fwem_doc_tau_p03",
        "fwem_doc_tau_p05",
        "fwem_doc_noread",
        "fwem_doc_fixed",
        "fwem_doc_always",
    )
    assert ablate[1].methods == (
        "fwem_tau_m05",
        "fwem_tau_m03",
        "fwem_tau_p03",
        "fwem_tau_p05",
        "fwem_noread",
        "fwem_fixed",
        "fwem_always",
        "fwem_doc_tau_m05",
        "fwem_doc_tau_m03",
        "fwem_doc_tau_p03",
        "fwem_doc_tau_p05",
        "fwem_doc_noread",
        "fwem_doc_fixed",
        "fwem_doc_always",
    )
    assert ablate[3].methods == (
        "fwem_tau_m05",
        "fwem_tau_m03",
        "fwem_tau_p03",
        "fwem_tau_p05",
        "fwem_noread",
        "fwem_fixed",
        "fwem_always",
    )
    assert ablate[4].tasks == ("qa1",) and ablate[4].lengths == (128 * config.K, 512 * config.K)
    assert ablate[4].limit == 100 and ablate[4].max_answer == 20

    # Environment variable overrides on HarnessConfig.
    monkeypatch.setenv("FWEM_REPO", "org/custom-repo")
    monkeypatch.setenv("FWEM_FILE", "run/last.pt")
    monkeypatch.setenv("FWEM_REVISION", "abc123")
    monkeypatch.setenv("FWEM_PATH", "/tmp/local.pt")
    cfg = HarnessConfig()
    assert (cfg.fwem_repo, cfg.fwem_file, cfg.fwem_revision, cfg.fwem_path) == (
        "org/custom-repo",
        "run/last.pt",
        "abc123",
        Path("/tmp/local.pt"),
    )
    for var in ("FWEM_REPO", "FWEM_FILE", "FWEM_REVISION", "FWEM_PATH"):
        monkeypatch.delenv(var)
    default = HarnessConfig()
    assert (default.fwem_repo, default.fwem_file, default.fwem_revision, default.fwem_path) == (
        FWEM_REPO,
        FWEM_FILE,
        None,
        None,
    )


def test_eval_config_imports_no_torch():
    code = "import sys, fwem.eval.config; print('torch' in sys.modules)"
    root = Path(__file__).parents[1]
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=root
    )
    assert out.stdout.strip() == "False"


# ---------------------------------------------------------------------------
# Checkpoint fetch, model_config, and load
# ---------------------------------------------------------------------------


def test_fetch_local_and_hub(tmp_path, monkeypatch):
    local = tmp_path / "best.pt"
    local.write_bytes(b"ok")
    hub_calls = []

    def fake_download(*, repo_id, filename, revision):
        hub_calls.append((repo_id, filename, revision))
        return str(local)

    import fwem.checkpoint as ckpt_mod

    monkeypatch.setattr(ckpt_mod, "hf_hub_download", fake_download)
    assert fwem.fetch(HarnessConfig(fwem_path=local)) == local
    assert hub_calls == []

    with pytest.raises(FileNotFoundError, match="not found"):
        fwem.fetch(HarnessConfig(fwem_path=tmp_path / "missing.pt"))

    cfg = HarnessConfig(fwem_repo="org/repo", fwem_file="p/best.pt", fwem_revision="rev1")
    assert fwem.fetch(cfg) == local
    assert hub_calls == [("org/repo", "p/best.pt", "rev1")]


@pytest.mark.parametrize("lora", [0, 16])
def test_load_roundtrips_lora_and_base_checkpoints(lora, tmp_path, monkeypatch, capsys):
    src = tiny_fwem(lora=lora, max_reads=3, answer_reads=12)
    path = save_ckpt(tmp_path / "best.pt", src, step=321, targets_as_list=True)

    def fake_from_pretrained(mcfg, device):
        assert isinstance(mcfg.lora_targets, tuple)
        return FWEM(mcfg, Backbone(tiny_lm(), cfg=mcfg)).to(device)

    monkeypatch.setattr(fwem.FWEM, "from_pretrained", staticmethod(fake_from_pretrained))
    monkeypatch.setattr(fwem.AutoTokenizer, "from_pretrained", lambda *a, **k: TOK)

    cfg = HarnessConfig(model=src.cfg.lm, revision=src.cfg.revision, fwem_path=path)
    tok, runner = fwem.load(cfg, src.cfg.lm, src.cfg.revision)
    assert tok is TOK
    assert runner.model.cfg == src.cfg
    assert not runner.model.writer.training and not runner.model.reader.training
    for name, src_mod in src.modules_to_save().items():
        dst_state = runner.model.modules_to_save()[name].state_dict()
        for key, tensor in src_mod.state_dict().items():
            assert torch.equal(dst_state[key].cpu(), tensor)

    line = json.loads(capsys.readouterr().out.strip())
    assert line == {
        "method": "fwem",
        "checkpoint": str(path),
        "repo": cfg.fwem_repo,
        "file": cfg.fwem_file,
        "step": 321,
        "lora": lora,
        "max_reads": 3,
        "answer_reads": 12,
    }


def test_load_rejects_lm_mismatch_and_lora_state_mismatch(tmp_path, monkeypatch):
    src = tiny_fwem(lora=16)
    path = save_ckpt(tmp_path / "lora.pt", src)
    monkeypatch.setattr(
        fwem.FWEM,
        "from_pretrained",
        staticmethod(lambda mcfg, device: FWEM(mcfg, Backbone(tiny_lm(), cfg=mcfg)).to(device)),
    )
    monkeypatch.setattr(fwem.AutoTokenizer, "from_pretrained", lambda *a, **k: TOK)

    cfg = HarnessConfig(model=src.cfg.lm, fwem_path=path)
    with pytest.raises(ValueError, match="does not match benchmark LM"):
        fwem.load(cfg, "Qwen/Qwen3-4B-Instruct-2507", None)

    # Drop "lora" from a lora=16 checkpoint: must raise rather than silently leaving B=0.
    bad = tmp_path / "missing_lora.pt"
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    del ckpt["model"]["lora"]
    torch.save(ckpt, bad)
    with pytest.raises(ValueError, match="model parts"):
        fwem.load(replace(cfg, fwem_path=bad), src.cfg.lm, None)

    # Extra "lora" in a lora=0 checkpoint: must also raise.
    base = tiny_fwem(lora=0)
    extra = save_ckpt(tmp_path / "extra_lora.pt", base)
    base_ckpt = torch.load(extra, map_location="cpu", weights_only=False)
    base_ckpt["model"]["lora"] = {}
    torch.save(base_ckpt, extra)
    with pytest.raises(ValueError, match="model parts"):
        fwem.load(replace(cfg, fwem_path=extra), base.cfg.lm, None)

    # Unknown extra non-training part must also raise.
    rogue = save_ckpt(tmp_path / "rogue.pt", base)
    rogue_ckpt = torch.load(rogue, map_location="cpu", weights_only=False)
    rogue_ckpt["model"]["rogue"] = {}
    torch.save(rogue_ckpt, rogue)
    with pytest.raises(ValueError, match="model parts"):
        fwem.load(replace(cfg, fwem_path=rogue), base.cfg.lm, None)

    # Mismatched revision must raise; None revision inherits benchmark revision.
    with pytest.raises(ValueError, match="does not match benchmark revision"):
        fwem.load(cfg, src.cfg.lm, "other_rev")
    no_rev = save_ckpt(tmp_path / "no_rev.pt", base)
    no_rev_ckpt = torch.load(no_rev, map_location="cpu", weights_only=False)
    no_rev_ckpt["cfg"]["model"]["revision"] = None
    torch.save(no_rev_ckpt, no_rev)
    _, inherited = fwem.load(replace(cfg, fwem_path=no_rev), base.cfg.lm, "bench_rev")
    assert inherited.model.cfg.revision == "bench_rev"


# ---------------------------------------------------------------------------
# inputs, write, common_prefix, decode / answer policies & prefix cache
# ---------------------------------------------------------------------------


def test_inputs_document_and_window_split():
    cfg = HarnessConfig(window=10)
    short = Sample("b", "s0", "d0", "  hello  ", "q?", ["a"])
    assert fwem.inputs(cfg, TOK, fwem.Policy("document"), short) == (TOK.encode("hello"), "")
    assert fwem.inputs(cfg, TOK, fwem.Policy("window"), short) == ([], "  hello  ")

    long = Sample("b", "s1", "d1", "0123456789abcdef", "q?", ["a"])
    evicted, recent = fwem.inputs(cfg, TOK, fwem.Policy("window"), long)
    assert evicted == TOK.encode("012345")
    assert recent == "6789abcdef"

    with pytest.raises(ValueError, match="Unknown FWEM setting"):
        fwem.inputs(cfg, TOK, fwem.Policy("other"), short)


@pytest.mark.parametrize("lora", [0, 16])
@torch.no_grad()
def test_write_matches_sequential_text_states(lora):
    model = tiny_fwem(lora=lora)
    runner = fwem.FWEMRunner(model, TOK)
    assert runner.write([], chunk=8) == (None, 0)
    with pytest.raises(ValueError, match="positive"):
        runner.write([1, 2], chunk=0)

    ids = TOK.encode("abcdefghij0123456789xyz")
    store, writes = runner.write(ids, chunk=10)
    assert store is not None and writes == 3

    given = torch.tensor(TOK.encode(write_start()), dtype=torch.long)
    ref = model.blank()
    for first in range(0, len(ids), 10):
        part = torch.tensor(ids[first : first + 10], dtype=torch.long)
        states = model.text_states(torch.cat([given, part]), ref)
        ref = ref.add(*model.writer(states))
    assert torch.equal(store.w1, ref.w1)
    assert torch.equal(store.w2, ref.w2)


@torch.no_grad()
def _ref_generate(model: FWEM, prompt: torch.Tensor, ends: tuple[int, ...], limit: int, store=None):
    cache = model.backbone.cache()
    state = model.backbone(prompt, cache)[-1]
    most, total = model.cfg.max_reads, model.cfg.answer_reads
    ids, reads, row = [], 0, 0
    while len(ids) < limit:
        opened = store is not None and row < most and reads < total
        if opened and model.reader.logit(state).item() >= 0:
            token = model.reader(state, store)
            state = model.backbone(token.unsqueeze(0), cache)[0]
            reads, row = reads + 1, row + 1
            continue
        token = model.backbone.logits(state).argmax(-1)
        if token.item() in ends:
            return ids, reads, True
        ids.append(token.item())
        state = model.backbone(token.unsqueeze(0), cache)[0]
        row = 0
    return ids, reads, False


@pytest.mark.parametrize("lora", [0, 16])
@torch.no_grad()
def test_answer_matches_reference_greedy_generate_exactly(lora):
    model = tiny_fwem(lora=lora, max_reads=2, answer_reads=5)
    # Give gate a non-trivial bias so reads actually fire during generation.
    model.reader.gate.bias.fill_(0.2)
    runner = fwem.FWEMRunner(model, TOK)
    store, _ = runner.write(TOK.encode("some evicted context text"), chunk=12)
    prompt = TOK.encode(write_start() + "Question: x?<|im_end|>\n<|im_start|>assistant\n")
    prompt_t = torch.tensor(prompt, dtype=torch.long)

    for st in (store, None):
        ref_ids, ref_reads, ref_ended = _ref_generate(model, prompt_t, ENDS, 6, store=st)
        out, reads, reads_start, gate_start, ended = runner.answer(
            prompt, ENDS, 6, st, fwem.Policy("window", "gate", 0.0)
        )
        assert (out, reads, ended) == (ref_ids, ref_reads, ref_ended)
        assert 0 <= reads_start <= reads
        assert 0.0 <= gate_start <= 1.0

    # Stop token terminates early with ended=True.
    ref_ids, _, _ = _ref_generate(model, prompt_t, (), 6, store=store)
    stop_tok = ref_ids[2]
    stop_idx = ref_ids.index(stop_tok)
    out, _, _, _, ended = runner.answer(
        prompt, (stop_tok,), 6, store, fwem.Policy("window", "gate", 0.0)
    )
    assert out == ref_ids[:stop_idx] and ended is True


@torch.no_grad()
def test_read_policies_thresholds_and_caps():
    model = tiny_fwem(lora=0, max_reads=2, answer_reads=3)
    model.reader.gate.bias.fill_(5.0)
    runner = fwem.FWEMRunner(model, TOK)
    store, _ = runner.write(TOK.encode("memory payload"), chunk=8)
    prompt = TOK.encode("Hello world prompt")

    # Threshold sweep: very low tau hits max_reads=2 before token 0 and answer_reads=3 total.
    out_lo, reads_lo, start_lo, gate_start, ended_lo = runner.answer(
        prompt, (), 5, store, fwem.Policy("window", "gate", -100.0)
    )
    assert len(out_lo) == 5 and not ended_lo
    assert start_lo == 2 and reads_lo == 3
    assert gate_start > 0.99

    # Very high tau suppresses all reads and matches mode="none" and store=None.
    out_hi, reads_hi, start_hi, _, _ = runner.answer(
        prompt, (), 5, store, fwem.Policy("window", "gate", 100.0)
    )
    out_none, reads_none, start_none, _, _ = runner.answer(
        prompt, (), 5, store, fwem.Policy("window", "none")
    )
    out_nil, reads_nil, start_nil, _, _ = runner.answer(
        prompt, (), 5, None, fwem.Policy("window", "gate", -100.0)
    )
    assert out_hi == out_none == out_nil
    assert (reads_hi, start_hi, reads_none, start_none, reads_nil, start_nil) == (0, 0, 0, 0, 0, 0)

    # Fixed policy: min(fixed_reads, max_reads, answer_reads) reads before token 0 only.
    model.cfg = replace(model.cfg, max_reads=4, answer_reads=10)
    _, reads_f, start_f, _, _ = runner.answer(
        prompt, (), 4, store, fwem.Policy("window", "fixed", fixed_reads=3)
    )
    assert reads_f == start_f == 3
    # Fixed capped by max_reads.
    _, reads_fc, start_fc, _, _ = runner.answer(
        prompt, (), 4, store, fwem.Policy("window", "fixed", fixed_reads=16)
    )
    assert reads_fc == start_fc == 4
    # Fixed with store=None does 0 reads.
    _, reads_fn, start_fn, _, _ = runner.answer(
        prompt, (), 4, None, fwem.Policy("window", "fixed", fixed_reads=3)
    )
    assert reads_fn == start_fn == 0

    # Always policy: 1 read before each emitted token, capped by answer_reads.
    model.cfg = replace(model.cfg, max_reads=4, answer_reads=3)
    out_a, reads_a, start_a, _, _ = runner.answer(
        prompt, (), 5, store, fwem.Policy("window", "always")
    )
    assert len(out_a) == 5 and start_a == 1 and reads_a == 3
    model.cfg = replace(model.cfg, max_reads=4, answer_reads=10)
    out_a2, reads_a2, start_a2, _, _ = runner.answer(
        prompt, (), 4, store, fwem.Policy("window", "always")
    )
    assert len(out_a2) == 4 and start_a2 == 1 and reads_a2 == 4

    with pytest.raises(ValueError, match="Unknown read policy mode"):
        runner.answer(prompt, (), 2, store, fwem.Policy("window", "bogus"))


def test_common_prefix_edge_cases():
    assert fwem.common_prefix([]) == 0
    assert fwem.common_prefix([[1, 2, 3]]) == 0
    assert fwem.common_prefix([[1], [1]]) == 0
    assert fwem.common_prefix([[1, 2, 3], [1, 2, 3]]) == 2
    assert fwem.common_prefix([[1, 2, 3, 4], [1, 2, 9, 4]]) == 2
    assert fwem.common_prefix([[1, 2], [1, 2, 3, 4]]) == 1
    assert fwem.common_prefix([[9, 2], [1, 2]]) == 0


@pytest.mark.parametrize("lora", [0, 16])
@torch.no_grad()
def test_shared_prefix_cache_matches_uncached_answer(lora, monkeypatch):
    monkeypatch.setattr(fwem, "CHUNK", 12)
    model = tiny_fwem(lora=lora, max_reads=2, answer_reads=4)
    model.reader.gate.bias.fill_(0.5)
    runner = fwem.FWEMRunner(model, TOK)
    store, _ = runner.write(TOK.encode("long evicted document"), chunk=10)

    shared = "System prompt and recent context window shared across questions "
    prompts = [TOK.encode(shared + suffix) for suffix in ("Q1?", "Q2 longer?", "Q3.")]
    lcp = fwem.common_prefix(prompts)
    assert lcp == len(TOK.encode(shared + "Q"))
    base = runner.prefill_prefix(prompts[0][:lcp])
    base_len = base.get_seq_length()

    policy = fwem.Policy("window", "gate", 0.0)
    for prompt in prompts:
        ref = runner.answer(prompt, (), 5, store, policy)
        cached = runner.answer(prompt[lcp:], (), 5, store, policy, base_cache=base)
        assert cached[:3] == ref[:3] and cached[4] == ref[4]
        assert cached[3] == pytest.approx(ref[3], abs=1e-4)
        # Base cache stays unmutated after every fork.
        assert base.get_seq_length() == base_len


# ---------------------------------------------------------------------------
# run, answers, benches_of, main, sharding, grouping, resume, report
# ---------------------------------------------------------------------------


@pytest.fixture
def harness_job(monkeypatch, tmp_path):
    monkeypatch.setattr(benchmarks, "prompt", prompt_fn)
    monkeypatch.setattr(benchmarks, "score", score_fn)
    monkeypatch.delenv("FWEM_SHARD", raising=False)
    monkeypatch.delenv("FWEM_SHARDS", raising=False)
    fake = FakeMemory()
    loads = []

    def fake_load(cfg, model, revision):
        loads.append((model, revision))
        return TOK, fake

    monkeypatch.setattr(fwem, "load", fake_load)

    def make(*benches, long_prefix=False, **fields):
        data = make_samples(long_prefix=long_prefix)
        monkeypatch.setattr(benchmarks, "load", lambda bench, cfg: list(data))
        monkeypatch.setitem(config.PLANS, "toy", lambda: benches)
        defaults = {"window": 16, "write": 8, "max_answer": 8, "report_interval": -1.0} | fields
        return HarnessConfig(plan="toy", out=tmp_path, **defaults)

    make.fake, make.loads = fake, loads
    return make


def test_run_writes_once_per_doc_uses_prefix_cache_and_logs_full_prompt(harness_job):
    # window=48 keeps a 48-token recent context in the prompt so d1's shared prefix >= PREFIX_MIN
    # while still evicting the earlier tokens of d1 (91 tokens) and d2 (101 tokens).
    cfg = harness_job(
        Bench("longhealth", methods=("fwem",), thinking=True, max_answer=8),
        long_prefix=True,
        window=48,
    )
    fwem.main(cfg)
    rows = read_rows(cfg.out / "toy" / "longhealth" / "fwem.jsonl")
    assert [r["id"] for r in rows] == ["s0", "s1", "s2", "s3"]
    # 3 distinct docs -> exactly 3 write calls (d1 has 2 samples, written once).
    assert len(harness_job.fake.writes) == 3
    # d1 has 2 samples with shared prefix >= PREFIX_MIN -> prefill_prefix called once.
    assert len(harness_job.fake.prefixes) == 1
    assert harness_job.fake.calls[1]["base_cache"] is not None
    assert harness_job.fake.calls[2]["base_cache"] is not None
    assert harness_job.fake.calls[0]["base_cache"] is None

    # Full prompt length and opened(THINK) checked against full prompt even when prefix cached.
    by_id = {s.id: s for s in make_samples(long_prefix=True)}
    for row in rows:
        sample = by_id[row["id"]]
        _, recent = fwem.inputs(cfg, TOK, fwem.POLICIES["fwem"], sample)
        full_prompt = fwem.ask(TOK, Bench("longhealth", thinking=True), sample, recent)
        assert row["prompt_tokens"] == len(full_prompt)
        assert row["answer"] == fwem.THINK + "ans"
        assert row["setting"] == "window"
        assert row["write_seconds"] >= 0 and row["seconds"] >= 0

    wanted = {
        "id",
        "doc",
        "task",
        "length",
        "bin",
        "distance",
        "question",
        "golds",
        "method",
        "setting",
        "answer",
        "answer_tokens",
        "capped",
        "reads",
        "reads_start",
        "gate_start",
        "prompt_tokens",
        "written",
        "writes",
        "write_seconds",
        "seconds",
        "score",
    }
    assert set(rows[0]) == wanted
    assert rows[0]["written"] == 0 and rows[0]["writes"] == 0 and rows[0]["reads"] == 0
    assert rows[1]["written"] > 0 and rows[1]["writes"] > 0 and rows[1]["reads"] == 2
    assert rows[1]["reads_start"] == 1 and rows[1]["gate_start"] == 0.65


def test_longhealth_runs_both_fwem_and_fwem_doc_separately(harness_job):
    cfg = harness_job(Bench("longhealth", methods=("full", "fwem", "fwem_doc")))
    fwem.main(cfg)
    win = read_rows(cfg.out / "toy" / "longhealth" / "fwem.jsonl")
    doc = read_rows(cfg.out / "toy" / "longhealth" / "fwem_doc.jsonl")
    assert len(win) == len(doc) == 4
    assert all(r["method"] == "fwem" and r["setting"] == "window" for r in win)
    assert all(r["method"] == "fwem_doc" and r["setting"] == "document" for r in doc)
    # Short d0 writes 0 in window mode, full doc in document mode.
    assert win[0]["written"] == 0 and doc[0]["written"] == len("short text.")
    assert harness_job.loads == [(cfg.model, cfg.revision)]


def test_fwem_ablate_shares_one_write_across_same_setting_policies_and_resumes(harness_job):
    policies = (
        "fwem_doc_tau_m05",
        "fwem_doc_tau_m03",
        "fwem_doc_tau_p03",
        "fwem_doc_tau_p05",
        "fwem_doc_noread",
        "fwem_doc_fixed",
        "fwem_doc_always",
    )
    cfg = harness_job(Bench("quality", methods=policies))
    # Pre-seed partial completion + truncated trailing line on one policy.
    p0 = cfg.out / "toy" / "quality" / f"{policies[0]}.jsonl"
    append_rows(p0, [{"id": "s0", "score": 1.0}, {"id": "s1", "score": 0.5}])
    p0.write_text(p0.read_text() + '{"id": "s2", "trunc')

    fwem.main(cfg)
    # 3 docs written ONCE total across all 7 policies (not 21 times!).
    assert len(harness_job.fake.writes) == 3
    for method in policies:
        rows = read_rows(cfg.out / "toy" / "quality" / f"{method}.jsonl")
        assert sorted(r["id"] for r in rows) == ["s0", "s1", "s2", "s3"]
    # Pre-seeded rows preserved untouched.
    rows0 = read_rows(p0)
    assert rows0[0] == {"id": "s0", "score": 1.0}
    assert rows0[1] == {"id": "s1", "score": 0.5}

    # Re-running when all done loads nothing and writes nothing.
    prev_writes = len(harness_job.fake.writes)
    fwem.main(cfg)
    assert len(harness_job.fake.writes) == prev_writes
    assert len(harness_job.loads) == 1

    # report.summarize parses every ablation method cleanly (no dots in method names).
    summary = report.summarize(cfg.out / "toy")
    assert {r["method"] for r in summary} == set(policies)


def test_shards_and_benches_of_filtering(harness_job, monkeypatch, capsys):
    cfg = harness_job(
        Bench("quality", methods=("full", "nodoc")),
        Bench("other_lm", methods=("fwem",), model="org/other"),
        Bench("sampled", methods=("fwem",), temperature=0.7),
        Bench("ruler", methods=("fwem",)),
    )
    monkeypatch.setenv("FWEM_SHARDS", "2")
    for shard in (0, 1):
        monkeypatch.setenv("FWEM_SHARD", str(shard))
        fwem.main(cfg)
    out = capsys.readouterr().out
    assert '"skipped": "org/other"' in out and '"temperature": 0.7' in out
    folder = cfg.out / "toy" / "ruler"
    # d0 and d2 -> shard 0 (s0, s3); d1 (both samples s1, s2) -> shard 1.
    assert [r["id"] for r in read_rows(folder / "fwem.0.jsonl")] == ["s0", "s3"]
    assert [r["id"] for r in read_rows(folder / "fwem.1.jsonl")] == ["s1", "s2"]
    assert not (folder / "fwem.jsonl").exists()
    summary = report.summarize(cfg.out / "toy")
    assert sum(r["n"] for r in summary) == 4 and {r["method"] for r in summary} == {"fwem"}


def test_end_to_end_real_lora_model_and_report(tmp_path, monkeypatch):
    model = tiny_fwem(lora=16, max_reads=2, answer_reads=4)
    with torch.no_grad():
        model.reader.gate.bias.fill_(0.2)
    ckpt = save_ckpt(tmp_path / "stage3.pt", model, step=1000)

    monkeypatch.setattr(
        fwem.FWEM,
        "from_pretrained",
        staticmethod(lambda mcfg, device: FWEM(mcfg, Backbone(tiny_lm(), cfg=mcfg)).to(device)),
    )
    monkeypatch.setattr(fwem.AutoTokenizer, "from_pretrained", lambda *a, **k: TOK)
    monkeypatch.setattr(benchmarks, "prompt", prompt_fn)
    monkeypatch.setattr(benchmarks, "score", score_fn)
    monkeypatch.setattr(benchmarks, "load", lambda bench, cfg: make_samples()[:3])
    monkeypatch.setitem(
        config.PLANS, "real", lambda: (Bench("longhealth", methods=("fwem", "fwem_doc")),)
    )
    monkeypatch.delenv("FWEM_SHARD", raising=False)
    monkeypatch.delenv("FWEM_SHARDS", raising=False)

    cfg = HarnessConfig(
        plan="real",
        out=tmp_path / "out",
        model=model.cfg.lm,
        revision=model.cfg.revision,
        fwem_path=ckpt,
        window=16,
        write=8,
        max_answer=4,
        report_interval=-1.0,
    )
    fwem.main(cfg)
    summary = report.summarize(cfg.out / "real")
    assert {r["method"] for r in summary} == {"fwem", "fwem_doc"}
    assert sum(r["n"] for r in summary) == 6


# ---------------------------------------------------------------------------
# cost.measure_fwem and cost.main
# ---------------------------------------------------------------------------


def test_cost_measure_fwem_and_resume_only_fwem_rows(tmp_path, monkeypatch):
    model = tiny_fwem(lora=16, max_reads=2, answer_reads=4)
    with torch.no_grad():
        model.reader.gate.bias.fill_(1.0)
    ckpt = save_ckpt(tmp_path / "best.pt", model, step=500)

    monkeypatch.setattr(fwem, "CHUNK", 16)
    monkeypatch.setattr(cost, "COST_LENGTHS", (16, 40))
    monkeypatch.setattr(cost, "DECODE", 3)
    monkeypatch.setattr(
        fwem.FWEM,
        "from_pretrained",
        staticmethod(lambda mcfg, device: FWEM(mcfg, Backbone(tiny_lm(), cfg=mcfg)).to(device)),
    )
    monkeypatch.setattr(fwem.AutoTokenizer, "from_pretrained", lambda *a, **k: TOK)

    cfg = HarnessConfig(
        out=tmp_path / "eval",
        model=model.cfg.lm,
        revision=model.cfg.revision,
        fwem_path=ckpt,
        window=20,
        write=10,
    )
    runner = fwem.FWEMRunner(model, TOK)
    short_row = cost.measure_fwem(runner, 16, cfg, "math")
    assert short_row["method"] == "fwem" and short_row["context_len"] == 16
    assert "writes 0 evicted tokens in 0 writes" in short_row["notes"]
    assert "reads the last 16 recent tokens" in short_row["notes"]

    long_row = cost.measure_fwem(runner, 40, cfg, "math")
    assert "writes 20 evicted tokens in 2 writes" in long_row["notes"]
    assert "reads the last 20 recent tokens" in long_row["notes"]
    assert "memory reads; attention: math" in long_row["notes"]

    with pytest.raises(ValueError, match="measure_fwem"):
        cost.setup("fwem", model.backbone, cfg, 40)

    # Pre-populate all baseline rows in cost.csv so cost.main skips bare Backbone completely.
    preexisting = [
        {
            "method": m,
            "context_len": n,
            "peak_gb": "",
            "prefill_s_per_1k": "0.1",
            "decode_ms_per_token": "1.0",
            "notes": "done",
        }
        for m in cost.METHODS
        if m != "fwem"
        for n in (16, 40)
    ]
    cost.write(cfg.out / "cost.csv", preexisting)
    monkeypatch.setattr(
        cost.Backbone,
        "from_pretrained",
        staticmethod(lambda *a, **k: pytest.fail("Should not load bare Backbone")),
    )

    cost.main(cfg)
    with (cfg.out / "cost.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    fwem_rows = [r for r in rows if r["method"] == "fwem"]
    assert [int(r["context_len"]) for r in fwem_rows] == [16, 40]
    assert cost.todo(cfg) == []

    # Verify FWEM_EVAL_SKIP=1 excludes FWEM rows from cost.todo and cost.main.
    cost.write(cfg.out / "cost.csv", preexisting)
    monkeypatch.setenv("FWEM_EVAL_SKIP", "1")
    assert "fwem" not in cost.active_methods()
    assert cost.todo(cfg) == []
    monkeypatch.delenv("FWEM_EVAL_SKIP")
    assert cost.todo(cfg) == [("fwem", 16), ("fwem", 40)]

    # Verify OOM handling for FWEM rows.
    cost.write(cfg.out / "cost.csv", preexisting)
    calls = {"n": 0}
    real_measure = cost.measure_fwem

    def oom_on_second(r, length, c, attn):
        calls["n"] += 1
        # Call 1 is warmup, call 2 is length=16, call 3 is length=40 -> OOM.
        if calls["n"] == 3:
            raise torch.OutOfMemoryError("oom")
        return real_measure(r, length, c, attn)

    monkeypatch.setattr(cost, "measure_fwem", oom_on_second)
    cost.main(cfg)
    with (cfg.out / "cost.csv").open(newline="") as f:
        rows2 = list(csv.DictReader(f))
    by_len = {int(r["context_len"]): r for r in rows2 if r["method"] == "fwem"}
    assert by_len[40]["notes"] == "out of memory"
    assert dataclasses.is_dataclass(fwem.Policy("window"))


# ---------------------------------------------------------------------------
# report_interval, cross-shard done_all, LiveReporter, and SIGTERM handling
# ---------------------------------------------------------------------------


def test_report_interval_config_env_overrides(monkeypatch):
    monkeypatch.delenv("FWEM_EVAL_REPORT_INTERVAL", raising=False)
    assert HarnessConfig().report_interval == 1800.0
    monkeypatch.setenv("FWEM_EVAL_REPORT_INTERVAL", "0")
    assert HarnessConfig().report_interval == 0.0
    monkeypatch.setenv("FWEM_EVAL_REPORT_INTERVAL", "-1")
    assert HarnessConfig().report_interval == -1.0
    monkeypatch.setenv("FWEM_EVAL_REPORT_INTERVAL", "600")
    assert HarnessConfig().report_interval == 600.0
    monkeypatch.setenv("FWEM_EVAL_REPORT_INTERVAL", "")
    assert HarnessConfig().report_interval == 1800.0
    monkeypatch.setenv("FWEM_EVAL_REPORT_INTERVAL", "   ")
    assert HarnessConfig().report_interval == 1800.0


def test_done_all_cross_shard_resume_truncation_and_prefix_isolation(harness_job, monkeypatch):
    cfg = harness_job(Bench("longhealth", methods=("fwem", "fwem_doc")))
    bench = Bench("longhealth", methods=("fwem", "fwem_doc"))
    folder = cfg.out / "toy" / "longhealth"
    folder.mkdir(parents=True, exist_ok=True)

    # Complete rows spread across unsharded + shard 0 + shard 5, plus truncated trailing line
    # with torn multi-byte UTF-8 and a corrupt JSON line.
    (folder / "fwem.jsonl").write_text(json.dumps({"id": "s0", "score": 1.0}) + "\n")
    (folder / "fwem.0.jsonl").write_text(json.dumps({"id": "s1", "score": 1.0}) + "\n")
    sibling_raw = (
        json.dumps({"id": "s2", "score": 0.0}) + "\n{not valid json\n" + '{"id": "s3", "trunc'
    ).encode("utf-8") + b"\xe2\x80"
    (folder / "fwem.5.jsonl").write_bytes(sibling_raw)

    # Prefix-collision and non-digit files MUST be ignored for method `fwem`.
    (folder / "fwem_doc.0.jsonl").write_text(json.dumps({"id": "s3", "score": 1.0}) + "\n")
    (folder / "fwem_tau_m05.0.jsonl").write_text(json.dumps({"id": "s3", "score": 1.0}) + "\n")
    (folder / "fwem.abc.jsonl").write_text(json.dumps({"id": "s3", "score": 1.0}) + "\n")
    (folder / "fwem..jsonl").write_text(json.dumps({"id": "s3", "score": 1.0}) + "\n")
    (folder / "fwem.0.1.jsonl").write_text(json.dumps({"id": "s3", "score": 1.0}) + "\n")
    (folder / "fwem.0.tmp").write_text(json.dumps({"id": "s3", "score": 1.0}) + "\n")

    assert fwem.done_all(cfg, bench, "fwem") == {"s0", "s1", "s2"}
    assert fwem.done_all(cfg, bench, "fwem_doc") == {"s3"}
    # Sibling file must never be mutated.
    assert (folder / "fwem.5.jsonl").read_bytes() == sibling_raw

    # Resume under a DIFFERENT shard count (3 shards instead of 6): only missing s3 runs for fwem.
    monkeypatch.setenv("FWEM_SHARDS", "3")
    counts_by_shard = {}
    for shard in range(3):
        monkeypatch.setenv("FWEM_SHARD", str(shard))
        counts_by_shard[shard] = fwem.run(
            bench,
            ("fwem",),
            cfg,
            lambda: (TOK, harness_job.fake),
            shard=shard,
            shards=3,
        )["fwem"]
    assert sum(counts_by_shard.values()) == 1
    assert (folder / "fwem.5.jsonl").read_bytes() == sibling_raw
    # Re-running across any shard count (e.g. 4 shards) skips everything and loads nothing.
    prev_writes = len(harness_job.fake.writes)
    for shard in range(4):
        got = fwem.run(
            bench,
            ("fwem",),
            cfg,
            lambda: pytest.fail("loader must not run when all samples are done"),
            shard=shard,
            shards=4,
        )
        assert got == {"fwem": 0}
    assert len(harness_job.fake.writes) == prev_writes


def test_live_reporter_single_flight_periodic_errors_and_shard_zero(
    harness_job, monkeypatch, capsys
):
    now = [100.0]
    spawned = []

    class FakeProc:
        def __init__(self, cmd, env, stdin, *, exit_code=0, finish_on_wait=True):
            self.cmd = cmd
            self.env = env
            self.stdin = stdin
            self.exit_code = exit_code
            self.finish_on_wait = finish_on_wait
            self.done = False
            self.terminated = False
            self.killed = False

        def poll(self):
            return self.exit_code if self.done else None

        def wait(self, timeout=None):
            if self.done or self.finish_on_wait:
                self.done = True
                return self.exit_code
            raise subprocess.TimeoutExpired(self.cmd, timeout or 0.0)

        def terminate(self):
            self.terminated = True

        def kill(self):
            self.killed = True
            self.done = True

    def fake_popen(cmd, env=None, stdin=None):
        proc = FakeProc(cmd, env, stdin)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(fwem.subprocess, "Popen", fake_popen)

    cfg = harness_job(Bench("longhealth", methods=("fwem",)), report_interval=60.0)
    rep = fwem.LiveReporter(cfg, clock=lambda: now[0])

    # Before interval elapses, maybe_publish does nothing.
    now[0] = 159.0
    assert rep.maybe_publish() is False
    assert len(spawned) == 0

    # Once interval elapses, spawns CPU-only subprocess with plan/out/seed args.
    now[0] = 160.0
    assert rep.maybe_publish() is True
    assert len(spawned) == 1
    p0 = spawned[0]
    assert p0.env["CUDA_VISIBLE_DEVICES"] == ""
    assert p0.cmd[0] == sys.executable and p0.cmd[1] == "-c"
    assert p0.cmd[3:] == ["toy", str(cfg.out), str(cfg.seed)]

    # Single-flight: while p0 is running (poll() is None), periodic trigger skips.
    now[0] = 300.0
    assert rep.maybe_publish() is False
    assert rep.trigger(wait_prev=0.0) is False
    assert len(spawned) == 1

    # Benchmark-end trigger with wait_prev waits for p0 to finish and launches p1.
    assert rep.trigger(wait_prev=15.0) is True
    assert p0.done is True
    assert len(spawned) == 2

    # Non-zero exit code + timeout termination in close() log warnings and never raise.
    spawned[1].finish_on_wait = False
    rep.close(timeout=0.05)
    assert spawned[1].terminated and spawned[1].killed
    err = capsys.readouterr().err
    assert "timed out" in err

    # Popen OSError logs warning and returns False without raising.
    def fail_popen(*a, **k):
        raise OSError("cannot fork")

    monkeypatch.setattr(fwem.subprocess, "Popen", fail_popen)
    assert rep.trigger() is False
    assert "failed to start" in capsys.readouterr().err

    # interval == 0 disables periodic maybe_publish; main() honors < 0 and shard != 0.
    monkeypatch.setattr(fwem.subprocess, "Popen", fake_popen)
    spawned.clear()
    cfg_zero = harness_job(Bench("longhealth", methods=("fwem",)), report_interval=0.0)
    rep_zero = fwem.LiveReporter(cfg_zero, clock=lambda: 9999.0)
    assert rep_zero.maybe_publish() is False
    assert rep_zero.trigger() is True
    rep_zero.close()
    assert len(spawned) == 1

    # Shard 1 never launches LiveReporter.
    spawned.clear()
    cfg_s1 = harness_job(Bench("longhealth", methods=("fwem",)), report_interval=0.0)
    monkeypatch.setenv("FWEM_SHARDS", "2")
    monkeypatch.setenv("FWEM_SHARD", "1")
    fwem.main(cfg_s1)
    assert spawned == []

    # report_interval < 0 disables LiveReporter even on shard 0.
    cfg_off = harness_job(Bench("longhealth", methods=("fwem",)), report_interval=-1.0)
    monkeypatch.setenv("FWEM_SHARD", "0")
    fwem.main(cfg_off)
    assert spawned == []

    # Shard 0 with report_interval == 0 triggers once at benchmark end when new rows were written.
    cfg_on = harness_job(
        Bench("ruler", methods=("fwem",)),
        Bench("quality", methods=("fwem_doc",)),
        report_interval=0.0,
    )
    monkeypatch.delenv("FWEM_SHARD", raising=False)
    monkeypatch.delenv("FWEM_SHARDS", raising=False)
    fwem.main(cfg_on)
    assert len(spawned) == 2

    # close(terminate_now=True) terminates immediately (and kills on timeout) without waiting 60s.
    spawned.clear()
    rep_term = fwem.LiveReporter(cfg_on, clock=lambda: 0.0)
    assert rep_term.trigger() is True
    p_term = spawned[0]
    p_term.finish_on_wait = False
    rep_term.close(timeout=60.0, terminate_now=True)
    assert p_term.terminated and p_term.killed

    # trigger(wait_prev=..., should_stop=...) skips spawning if stop flips True during wait_prev.
    spawned.clear()
    stop_flag = [False]

    class FlipOnWaitProc(FakeProc):
        def wait(self, timeout=None):
            stop_flag[0] = True
            self.done = True
            return 0

    def flip_popen(cmd, env=None, stdin=None):
        proc = FlipOnWaitProc(cmd, env, stdin)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(fwem.subprocess, "Popen", flip_popen)
    rep_race = fwem.LiveReporter(cfg_on, clock=lambda: 0.0)
    assert rep_race.trigger(should_stop=lambda: stop_flag[0]) is True
    assert len(spawned) == 1
    assert rep_race.trigger(wait_prev=15.0, should_stop=lambda: stop_flag[0]) is False
    assert len(spawned) == 1
    rep_race.close()


def test_fwem_should_stop_and_sigterm_clean_shutdown(harness_job, monkeypatch):
    import os
    import signal

    # Mid-doc stop via should_stop: d1 has two samples (s1, s2); stop right after s1 finishes.
    cfg = harness_job(Bench("longhealth", methods=("fwem",)), report_interval=0.0)
    bench = Bench("longhealth", methods=("fwem",))
    seen_progress = []
    calls = {"n": 0}

    class CountingMemory(FakeMemory):
        def answer(self, prompt, ends, limit, store, policy, base_cache=None):
            calls["n"] += 1
            return super().answer(prompt, ends, limit, store, policy, base_cache=base_cache)

    mem = CountingMemory()
    # d0 has s0 (doc 0 finishes -> on_progress(1)); d1 has s1, s2 (stop after call 2 -> s1 only).
    counts = fwem.run(
        bench,
        ("fwem",),
        cfg,
        lambda: (TOK, mem),
        should_stop=lambda: calls["n"] >= 2,
        on_progress=seen_progress.append,
    )
    assert counts == {"fwem": 2}
    assert seen_progress == [1]
    rows = read_rows(cfg.out / "toy" / "longhealth" / "fwem.jsonl")
    assert [r["id"] for r in rows] == ["s0", "s1"]

    # Verify per-sample on_progress(1) fires after each sample (even within multi-sample doc d1).
    cfg_prog = harness_job(Bench("narrativeqa", methods=("fwem",)), report_interval=-1.0)
    all_progress: list[int] = []
    fwem.run(
        Bench("narrativeqa", methods=("fwem",)),
        ("fwem",),
        cfg_prog,
        lambda: (TOK, FakeMemory()),
        on_progress=all_progress.append,
    )
    assert all_progress == [1, 1, 1, 1]

    # Real SIGTERM during fwem.main(): finishes active sample, skips next bench and live trigger,
    # closes reporter with terminate_now=True, and restores SIGTERM handler.
    triggers = []
    closed_flags = []
    monkeypatch.setattr(
        fwem.LiveReporter,
        "trigger",
        lambda self, wait_prev=0.0, should_stop=None: triggers.append(1) or True,
    )
    monkeypatch.setattr(
        fwem.LiveReporter,
        "close",
        lambda self, timeout=60.0, terminate_now=False: closed_flags.append(terminate_now),
    )

    class SigTermMemory(FakeMemory):
        def answer(self, prompt, ends, limit, store, policy, base_cache=None):
            os.kill(os.getpid(), signal.SIGTERM)
            return super().answer(prompt, ends, limit, store, policy, base_cache=base_cache)

    monkeypatch.setattr(fwem, "load", lambda c, m, r: (TOK, SigTermMemory()))
    cfg2 = harness_job(
        Bench("ruler", methods=("fwem",)),
        Bench("quality", methods=("fwem_doc",)),
        report_interval=0.0,
    )
    prev_handler = signal.getsignal(signal.SIGTERM)
    fwem.main(cfg2)
    assert signal.getsignal(signal.SIGTERM) == prev_handler
    assert triggers == []
    assert closed_flags == [True]
    ruler_rows = read_rows(cfg2.out / "toy" / "ruler" / "fwem.jsonl")
    assert [r["id"] for r in ruler_rows] == ["s0"]
    assert not (cfg2.out / "toy" / "quality" / "fwem_doc.jsonl").exists()

    # Non-main thread must not crash trying to register signal.SIGTERM.
    import threading

    monkeypatch.setattr(fwem, "load", lambda c, m, r: (TOK, FakeMemory()))
    cfg_thread = harness_job(Bench("qasper", methods=("fwem_doc",)), report_interval=-1.0)
    errors: list[Exception] = []

    def worker():
        try:
            fwem.main(cfg_thread)
        except Exception as err:  # noqa: BLE001
            errors.append(err)

    t = threading.Thread(target=worker)
    t.start()
    t.join(timeout=10)
    assert errors == []
    assert len(read_rows(cfg_thread.out / "toy" / "qasper" / "fwem_doc.jsonl")) == 4


def test_device_selection(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert fwem._device() == torch.device("cuda")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert fwem._device() == torch.device("mps")

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert fwem._device() == torch.device("cpu")


def test_quickstart_main(monkeypatch, capsys):
    path = Path(__file__).resolve().parents[1] / "examples" / "quickstart.py"
    spec = importlib.util.spec_from_file_location("fwem_quickstart", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    model = tiny_fwem(lora=0, max_reads=2, answer_reads=4)
    with torch.no_grad():
        model.reader.gate.bias.fill_(0.5)
    runner = fwem.FWEMRunner(model, TOK)
    seen = []

    def fake_load(cfg, lm, revision):
        seen.append((cfg.fwem_path, cfg.fwem_repo, lm, revision))
        return TOK, runner

    monkeypatch.setattr(mod, "load", fake_load)
    monkeypatch.delenv("FWEM_PATH", raising=False)
    monkeypatch.delenv("FWEM_REPO", raising=False)
    mod.main()
    out = capsys.readouterr().out
    assert seen == [(None, FWEM_REPO, HarnessConfig.model, HarnessConfig.revision)]
    assert "Without memory:" in out
    assert "Writes: 1 | Reads:" in out
    assert "With FWEM:" in out

    monkeypatch.setenv("FWEM_PATH", "/tmp/local-export")
    mod.main()
    out_local = capsys.readouterr().out
    assert seen[-1] == (
        Path("/tmp/local-export"),
        FWEM_REPO,
        HarnessConfig.model,
        HarnessConfig.revision,
    )
    assert "Without memory:" in out_local
    assert "With FWEM:" in out_local
