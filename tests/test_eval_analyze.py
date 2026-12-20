"""CPU unit tests for FWEM mechanistic and interpretability analysis (`fwem/eval/analyze.py`)."""

import ast
import csv
import json
import re
import string
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from fwem.config import ATTN_LORA_TARGETS, ModelConfig
from fwem.eval import analyze, fwem
from fwem.eval.config import AnalyzeConfig
from fwem.eval.sample import Sample, write_samples
from fwem.models import FWEM, Backbone
from fwem.models.store import rms_norm
from tests.conftest import tiny_lm


class Tok:
    """Stand-in tokenizer with a Qwen3.5-like chat template and word/char tokens."""

    SPECIAL = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>")
    WORDS = (
        " port",
        " 8443",
        " Varga",
        " listened",
        " the",
        " proxy",
        " number",
        " ID",
        ",",
        ".",
        " A",
        " B",
    )
    CHARS = tuple(string.ascii_letters + string.digits + " \n:?|-")
    SIGNS = SPECIAL + WORDS + CHARS
    PARTS = re.compile(
        "|".join(map(re.escape, sorted(SPECIAL + WORDS, key=len, reverse=True))) + "|.",
        re.S,
    )

    def __init__(self):
        self.all_special_ids = list(range(len(self.SPECIAL)))

    def __len__(self):
        return len(self.SIGNS)

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        out = []
        for part in self.PARTS.findall(text):
            if part in self.SIGNS:
                out.append(self.SIGNS.index(part))
            else:
                out.append(self.SIGNS.index(" "))
        return out

    def decode(self, ids, skip_special_tokens=False):
        start = len(self.SPECIAL) if skip_special_tokens else 0
        return "".join(self.SIGNS[i] if i < len(self.SIGNS) else "#" for i in ids if i >= start)

    def batch_decode(self, seqs, skip_special_tokens=False):
        return [self.decode(seq, skip_special_tokens=skip_special_tokens) for seq in seqs]

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking=False):
        assert not tokenize and add_generation_prompt
        turns = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
        tail = "<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"
        return "".join(turns) + "<|im_start|>assistant\n" + tail


TOK = Tok()
ENDS = (TOK.encode("<|im_end|>")[0], TOK.encode("<|endoftext|>")[0])


def tiny_cfg(lora: int = 0, max_reads: int = 2, answer_reads: int = 6) -> ModelConfig:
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


def tiny_fwem(
    lora: int = 0,
    max_reads: int = 2,
    answer_reads: int = 6,
    *,
    trained: bool = True,
    gate_bias: float = 0.25,
) -> FWEM:
    mcfg = tiny_cfg(lora=lora, max_reads=max_reads, answer_reads=answer_reads)
    torch.manual_seed(7)
    backbone = Backbone(tiny_lm(), cfg=mcfg)
    torch.manual_seed(11)
    model = FWEM(mcfg, backbone)
    if trained:
        with torch.no_grad():
            # Perturb zero-initialized write head and gate so writes and gate are non-trivial.
            model.writer.head[-1].weight.normal_(0.0, 0.2)
            model.writer.head[-1].bias.normal_(0.0, 0.05)
            model.reader.gate.weight.normal_(0.0, 0.15)
            model.reader.gate.bias.fill_(gate_bias)
    if lora:
        with torch.no_grad():
            for param in backbone.adapter.values():
                param.normal_(0.0, 0.05)
    model.eval()
    return model


def save_ckpt(path: Path, model: FWEM, step: int = 100) -> Path:
    cfg_dict = {"model": asdict(model.cfg)}
    cfg_dict["model"]["lora_targets"] = list(cfg_dict["model"]["lora_targets"])
    state = {name: mod.state_dict() for name, mod in model.modules_to_save().items()}
    state["contrast"] = {"proj.weight": torch.zeros(2, 2)}
    state["parts"] = {"proj.weight": torch.zeros(2, 2)}
    torch.save({"step": step, "model": state, "opt": [], "cfg": cfg_dict}, path)
    return path


def _save_stream(data: Path, row: dict, ids: list[int]) -> None:
    np.save(data / "streams" / f"{row['id']}.npy", np.array(ids, dtype=np.int32))
    with (data / "streams" / "index.jsonl").open("a") as handle:
        handle.write(json.dumps(row) + "\n")


def read_csv_file(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


# ---------------------------------------------------------------------------
# Import order and forbidden-dependency hygiene
# ---------------------------------------------------------------------------


def test_import_order_and_no_extra_deps():
    src = Path(analyze.__file__).read_text()
    tree = ast.parse(src)
    mods: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.append(node.module)
    for forbidden in ("argparse", "scipy", "sklearn", "pandas", "nltk"):
        assert not any(m == forbidden or m.startswith(f"{forbidden}.") for m in mods)

    top_mods: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_mods.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_mods.append(node.module)
    fwem_idx = next(i for i, m in enumerate(top_mods) if m.startswith("fwem.models"))
    tf_idx = next(i for i, m in enumerate(top_mods) if m.startswith("transformers"))
    assert fwem_idx < tf_idx


# ---------------------------------------------------------------------------
# Exact write-to-read attribution math & O(1) CPU delta storage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("delta_dtype", [torch.float32, torch.bfloat16])
def test_exact_attribution_identity_and_cpu_deltas(delta_dtype):
    model = tiny_fwem(lora=0, trained=True)
    memory = fwem.FWEMRunner(model, TOK)
    ids = TOK.encode("The port 8443 proxy listened on the staging server." * 2)
    chunk = 12

    ref_store, ref_writes = memory.write(ids, chunk)
    store, deltas, norms = analyze.write_with_deltas(memory, ids, chunk, delta_dtype=delta_dtype)

    assert store is not None and ref_store is not None
    assert len(deltas) == ref_writes and ref_writes >= 3
    assert torch.allclose(store.w1, ref_store.w1, atol=1e-6)
    assert torch.allclose(store.w2, ref_store.w2, atol=1e-6)

    # Every delta must live on CPU in the requested compact dtype (O(1) GPU VRAM).
    for d in deltas:
        assert d.device.type == "cpu"
        assert d.dtype == delta_dtype
        assert d.shape == store.w2.shape

    # Per-neuron L2 norms have exact shape [writes, neurons] and are strictly positive.
    assert norms.shape == (ref_writes, model.w1.shape[0])
    assert norms.dtype == np.float32
    assert np.all(np.isfinite(norms)) and np.all(norms > 0)

    # Exact linearity check across multiple random hidden states: sum_k dW2^(k) @ a == store_delta.
    torch.manual_seed(99)
    hiddens = [torch.randn(model.backbone.dim) for _ in range(4)]
    acts = []
    exact_deltas = []
    for h in hiddens:
        act, delta = analyze.read_activation(model, h, store)
        q = model.reader.query(rms_norm(h)).float()
        assert torch.allclose(q + delta, store.read(q), rtol=1e-5, atol=1e-5)
        acts.append(act.cpu())
        exact_deltas.append(delta.cpu())

    shares, total = analyze.attribute_reads(acts, deltas, memory.device)
    exact_mat = torch.stack(exact_deltas, dim=0)
    assert shares.shape == (len(hiddens), len(deltas))
    assert torch.allclose(shares.sum(dim=-1), torch.ones(len(hiddens)), atol=1e-5)
    if delta_dtype == torch.float32:
        assert torch.allclose(total, exact_mat, rtol=1e-4, atol=1e-5)
    else:
        assert torch.allclose(total, exact_mat, rtol=3e-2, atol=2e-2)


def test_attribution_zero_delta_guard_no_nan():
    model = tiny_fwem(lora=0, trained=False)
    memory = fwem.FWEMRunner(model, TOK)
    ids = TOK.encode("alpha beta gamma delta epsilon zeta")
    store, deltas, norms = analyze.write_with_deltas(memory, ids, chunk=8)
    assert store is not None
    assert norms.shape == (len(deltas), model.w1.shape[0])
    act, _ = analyze.read_activation(model, torch.ones(model.backbone.dim), store)
    shares, total = analyze.attribute_reads([act.cpu()], deltas, memory.device)
    assert torch.isfinite(shares).all()
    assert torch.allclose(shares, torch.full_like(shares, 1.0 / len(deltas)), atol=1e-6)
    assert torch.allclose(total, torch.zeros_like(total), atol=1e-6)


# ---------------------------------------------------------------------------
# Traced decoding parity with FWEM.answer
# ---------------------------------------------------------------------------


def test_trace_answer_matches_fwem_answer_exactly():
    model = tiny_fwem(lora=0, max_reads=2, answer_reads=4, trained=True, gate_bias=0.3)
    memory = fwem.FWEMRunner(model, TOK)
    store, _ = memory.write(TOK.encode("Staging server port 8443 proxy."), chunk=10)
    prompt = TOK.encode("Which port?")
    policy = fwem.POLICIES["fwem"]

    out_ref, reads_ref, _, gate_start_ref, ended_ref = memory.answer(prompt, ENDS, 6, store, policy)
    trace = analyze.trace_answer(
        memory,
        TOK,
        prompt,
        ENDS,
        6,
        store,
        policy,
        record_activations=True,
        record_states=True,
        record_memory=True,
    )

    assert trace.out == out_ref
    assert trace.ended == ended_ref
    assert len(trace.events) == reads_ref
    if trace.steps:
        assert abs(trace.steps[0].gate - gate_start_ref) < 1e-5
        assert all(s.entropy >= 0.0 for s in trace.steps)
        assert all(s.category in analyze.CATEGORIES for s in trace.steps)
        assert all(s.hidden is not None for s in trace.steps)


# ---------------------------------------------------------------------------
# Gate helpers: entropy, categories, vocab alignment, probes, Spearman rho
# ---------------------------------------------------------------------------


def test_entropy_categories_and_spearman():
    uniform = torch.zeros(16)
    assert abs(analyze.entropy_nats(uniform) - float(np.log(16))) < 1e-5
    peaked = torch.tensor([100.0, 0.0, 0.0, 0.0])
    assert analyze.entropy_nats(peaked) < 1e-5
    masked = torch.tensor([float("-inf"), 0.0, 0.0])
    assert abs(analyze.entropy_nats(masked) - float(np.log(2))) < 1e-5

    assert analyze.categorize_token(" It", "", 0) == "word"
    assert analyze.categorize_token(" listened", " It", 1) == "word"
    assert analyze.categorize_token(" 8443", " port", 2) == "number"
    assert analyze.categorize_token(" 3.14", " is", 2) == "number"
    assert analyze.categorize_token(" Varga", " Elena", 2) == "name"
    assert analyze.categorize_token(" ID", " the", 2) == "name"
    assert analyze.categorize_token(" iPhone", " an", 2) == "name"
    assert analyze.categorize_token(" I", " and", 3) == "word"
    assert analyze.categorize_token(",", " 8443", 3) == "punctuation"
    assert analyze.categorize_token(".", " proxy", 4) == "punctuation"
    assert analyze.categorize_token("\n", ".", 5) == "punctuation"

    assert abs(analyze._spearman_rho([1, 2, 3, 4], [10, 20, 30, 40]) - 1.0) < 1e-6
    assert abs(analyze._spearman_rho([1, 2, 3, 4], [40, 30, 20, 10]) + 1.0) < 1e-6
    assert abs(analyze._spearman_rho([1, 1, 2, 3], [5, 5, 6, 7]) - 1.0) < 1e-6
    assert analyze._spearman_rho([1, 1, 1], [1, 2, 3]) == 0.0


def test_gate_vocab_alignment():
    model = tiny_fwem(lora=0, trained=True)
    rows = analyze.gate_vocab_rows(model, TOK, top_k=12)
    assert len(rows) >= 24
    scores = [float(r["score"]) for r in rows]
    assert scores == sorted(scores, reverse=True)
    for r in rows:
        tok = str(r["token"])
        assert tok and tok == tok.strip()
        assert not (tok.startswith("<|") and tok.endswith("|>"))
    # Verify exact dot product W_U @ w_G for a known token.
    w_u = model.backbone.lm.lm_head.weight.detach().float()
    w_g = model.reader.gate.weight[0].detach().float()
    tid = TOK.SIGNS.index(" 8443")
    expected = float((w_u[tid] @ w_g).item())
    by_tok = {r["token"]: float(r["score"]) for r in rows}
    if "8443" in by_tok:
        assert abs(by_tok["8443"] - expected) < 1e-4


@torch.no_grad()
def test_linear_probes_under_no_grad():
    torch.manual_seed(0)
    dim = 32
    true_w = torch.randn(dim)
    true_w /= true_w.norm()

    # Primal regime (N >= dim) and dual regime (N < dim) for Ridge probe.
    for n_tr in (80, 16):
        x_tr = rms_norm(torch.randn(n_tr, dim))
        x_val = rms_norm(torch.randn(30, dim))
        y_tr = x_tr @ true_w + 0.05 * torch.randn(n_tr)
        y_val = x_val @ true_w + 0.05 * torch.randn(30)
        w, acc = analyze.fit_ridge_probe(x_tr, y_tr, x_val, y_val)
        assert analyze._cosine(w, true_w) > 0.75
        assert acc > 0.8

    # Logistic probe works inside @torch.no_grad() and handles class imbalance.
    x_tr = rms_norm(torch.randn(100, dim))
    x_val = rms_norm(torch.randn(40, dim))
    y_tr = ((x_tr @ true_w) > 1.0).float()
    y_val = ((x_val @ true_w) > 1.0).float()
    w_log, acc_log = analyze.fit_logistic_probe(x_tr, y_tr, x_val, y_val)
    assert analyze._cosine(w_log, true_w) > 0.7
    assert acc_log > 0.8

    # Degenerate all-zero target produces zero vector and valid accuracy (no NaN).
    w_deg, acc_deg = analyze.fit_logistic_probe(x_tr, torch.zeros(100), x_val, torch.zeros(40))
    assert float(w_deg.norm().item()) == 0.0
    assert acc_deg == 1.0


def test_memory_token_nearest_words_and_control():
    model = tiny_fwem(lora=0, trained=True)
    emb = model.backbone.lm.model.embed_tokens.weight.detach().float()
    port_id = TOK.SIGNS.index(" port")
    other_id = TOK.SIGNS.index(" Varga")
    pairs = [
        ("[start]", emb[port_id].clone(), emb[other_id].clone(), ["port", "8443"]),
        ("It listened on", emb[port_id].clone(), emb[other_id].clone(), ["port", "proxy"]),
        ("The server", emb[port_id].clone(), emb[other_id].clone(), ["port", "the"]),
    ]
    rows, hit_own, hit_other = analyze._memory_token_rows(model, TOK, pairs, limit=10, seed=0)
    assert len(rows) == 6
    assert hit_own == 1.0
    assert hit_other == 0.0
    own_rows = [r for r in rows if r["kind"] == "own"]
    other_rows = [r for r in rows if r["kind"] == "other"]
    assert len(own_rows) == 3 and len(other_rows) == 3
    for o, c in zip(own_rows, other_rows, strict=True):
        assert o["example"] == c["example"]
        assert o["before"] == c["before"] and o["before"] != ""
        assert o["next"] == c["next"]
        assert o["nearest"].split("|")[0] == "port"
        assert c["nearest"].split("|")[0] == "Varga"
        assert len(o["nearest"].split("|")) == analyze.NEAREST_K


def test_locate_fact_write_evicted_boundary_and_window():
    # Build context with needle in chunk 1 (evicted) and verify chunk 1 found.
    ctx = "a" * 16 + " 8443 " + "b" * 40
    all_ids = TOK.encode(ctx)
    write_ids = all_ids[:-16]
    sample = Sample(
        "ruler_distance", "s0", "s0", ctx, "What number?", ["8443"], meta={"distance": 40}
    )
    located = analyze.locate_fact_write(sample, all_ids, write_ids, chunk_size=12, tokenizer=TOK)
    assert located is not None
    fact_w, dist = located
    assert fact_w == 1 and dist == 40

    # Needle split across chunk boundary (chunk 0 and chunk 1) without `measured`.
    ctx_split = "a" * 10 + "987654" + "b" * 30
    all_split = TOK.encode(ctx_split)
    write_split = all_split[:-10]
    sample_split = Sample("ruler", "s1", "s1", ctx_split, "What?", ["987654"])
    loc_split = analyze.locate_fact_write(
        sample_split, all_split, write_split, chunk_size=12, tokenizer=TOK
    )
    assert loc_split is not None
    assert loc_split[0] == 0 and loc_split[1] > 0

    # Needle inside the recent window (`measured <= window`): must return None.
    sample_win = Sample(
        "ruler_distance",
        "s2",
        "s2",
        "a" * 40 + " 8443",
        "What?",
        ["8443"],
        meta={"distance": 8, "measured": 6},
    )
    all_win = TOK.encode(sample_win.context)
    write_win = all_win[:-16]
    assert (
        analyze.locate_fact_write(sample_win, all_win, write_win, chunk_size=12, tokenizer=TOK)
        is None
    )


# ---------------------------------------------------------------------------
# End-to-end pipeline: all 11 files, schemas, LoRA + base, fallbacks
# ---------------------------------------------------------------------------


def _populate_synthetic_workspace(
    root: Path, *, with_ruler: bool = True, with_pretrain: bool = True
):
    eval_dir = root / "eval"
    pretrain_dir = root / "pretrain"

    if with_ruler:
        rd_samples = []
        for idx, (dist, pad_before, pad_after, needle) in enumerate(
            [
                (32, "alpha beta " * 4, "gamma delta " * 3, "8443"),
                (64, "delta alpha " * 2, "beta gamma " * 6, "1998"),
            ]
        ):
            ctx = f"{pad_before}One of the special magic numbers for port is: {needle}. {pad_after}"
            s = Sample(
                "ruler_distance",
                f"rd-{idx}",
                f"rd-{idx}",
                ctx,
                "What is the special magic number for port mentioned in the provided text?",
                [needle],
                task="niah_single_2",
                length=len(TOK.encode(ctx)),
                meta={"bin": 128, "distance": dist, "kind": "number", "many": False},
            )
            rd_samples.append(s)
        write_samples(eval_dir / "ruler_distance.jsonl", rd_samples)

    lh_samples = [
        Sample(
            "longhealth",
            "lh-0",
            "patient-0",
            "Patient Elena Varga visited clinic 14 on port 8443. " * 3,
            "Which option applies?",
            ["A"],
            options=["Option one", "Option two"],
            length=60,
        ),
        Sample(
            "longhealth",
            "lh-1",
            "patient-1",
            "Patient ID 99 was admitted in March 1998 with fever. " * 3,
            "Which year?",
            ["B"],
            options=["1997", "1998"],
            length=60,
        ),
    ]
    write_samples(eval_dir / "longhealth.jsonl", lh_samples)

    q_samples = [
        Sample(
            "quality",
            "q-0",
            "article-0",
            "The server listened on port 8443 behind the proxy in Kestrel.",
            "Which port?",
            ["A"],
            options=["8443", "8080"],
            length=30,
        ),
    ]
    write_samples(eval_dir / "quality.jsonl", q_samples)

    if with_pretrain:
        (pretrain_dir / "streams").mkdir(parents=True, exist_ok=True)
        book_ids = TOK.encode("It listened on port 8443, the same port as the proxy. " * 4)
        agent_ids = TOK.encode("Run pytest ID 14 on Varga proxy port 8443. " * 4)
        for i in range(2):
            _save_stream(
                pretrain_dir,
                {
                    "id": f"pg19-{i}",
                    "source": "pg19",
                    "tokens": len(book_ids),
                    "split": "test",
                    "records": 1,
                },
                book_ids,
            )
            _save_stream(
                pretrain_dir,
                {
                    "id": f"swe-{i}",
                    "source": "swe_agent",
                    "tokens": len(agent_ids),
                    "split": "test",
                    "records": 1,
                },
                agent_ids,
            )

    return eval_dir, pretrain_dir


@pytest.mark.parametrize("lora", [0, 4])
def test_end_to_end_run_schemas_and_lora(tmp_path, lora):
    eval_dir, pretrain_dir = _populate_synthetic_workspace(tmp_path)
    model = tiny_fwem(lora=lora, max_reads=2, answer_reads=6, trained=True, gate_bias=0.35)
    memory = fwem.FWEMRunner(model, TOK)
    cfg = AnalyzeConfig(
        data=eval_dir,
        pretrain=pretrain_dir,
        out=tmp_path / "out",
        model="tiny/qwen3.5",
        revision="rev0",
        window=16,
        write=12,
        attribution_per_distance=2,
        gate_docs=4,
        gate_questions=2,
        cluster_docs=4,
        cluster_writes_per_doc=3,
        memory_reads=20,
        vocab_top=12,
        max_answer=8,
        seed=0,
    )

    summary = analyze.run(cfg, TOK, memory, delta_dtype=torch.float32)
    out_dir = cfg.out / "analysis"

    # All 11 required files exist and zero `.tmp` leftovers remain.
    for filename in analyze.OUTPUT_FILES:
        assert (out_dir / filename).is_file(), f"Missing {filename}"
    assert not list(out_dir.glob("*.tmp"))

    # 1 & 2: attribution.csv & attribution_facts.csv
    attr_cols, attr_rows = read_csv_file(out_dir / "attribution.csv")
    fact_cols, fact_rows = read_csv_file(out_dir / "attribution_facts.csv")
    assert tuple(attr_cols) == analyze.ATTRIBUTION_FIELDS
    assert tuple(fact_cols) == analyze.FACTS_FIELDS
    assert len(fact_rows) >= 1 and len(attr_rows) >= 1
    assert summary["attribution_examples"] == len(fact_rows)

    fact_by_ex = {int(r["example"]): r for r in fact_rows}
    assert list(fact_by_ex) == list(range(len(fact_rows)))
    seen_keys: set[tuple[int, int, int]] = set()
    by_ex_read: dict[tuple[int, int], list[float]] = {}
    for r in attr_rows:
        ex, rd, wr = int(r["example"]), int(r["read"]), int(r["write"])
        key = (ex, rd, wr)
        assert key not in seen_keys
        seen_keys.add(key)
        assert ex in fact_by_ex
        assert 0 <= wr < int(fact_by_ex[ex]["writes"])
        by_ex_read.setdefault((ex, rd), []).append(float(r["share"]))
    # Exact sum-to-one invariant for every (example, read).
    for (ex, _), vals in by_ex_read.items():
        assert len(vals) == int(fact_by_ex[ex]["writes"])
        assert abs(sum(vals) - 1.0) < 1e-4
    # Every example in attribution_facts has 0 <= fact_write < writes and distance > 0.
    for r in fact_rows:
        assert 0 <= int(r["fact_write"]) < int(r["writes"])
        assert int(r["distance"]) > 0

    # 3: gate_example.csv
    ex_cols, ex_rows = read_csv_file(out_dir / "gate_example.csv")
    assert tuple(ex_cols) == analyze.GATE_EXAMPLE_FIELDS
    assert len(ex_rows) >= 1
    assert [int(r["step"]) for r in ex_rows] == list(range(len(ex_rows)))
    assert all(0.0 <= float(r["gate"]) <= 1.0 for r in ex_rows)
    assert all(r["question"] != "" for r in ex_rows)

    # 4: gate_tokens.csv
    tok_cols, tok_rows = read_csv_file(out_dir / "gate_tokens.csv")
    assert tuple(tok_cols) == analyze.GATE_TOKENS_FIELDS
    assert len(tok_rows) >= 1
    assert max(float(r["entropy"]) for r in tok_rows) > 0.5
    for r in tok_rows:
        assert r["category"] in analyze.CATEGORIES
        assert float(r["entropy"]) >= 0.0
        assert 0.0 <= float(r["gate"]) <= 1.0
        assert int(r["read"]) in (0, 1)

    # 5, 6, 7: gate_top.csv, gate_vocab.csv, gate_probes.csv
    top_cols, top_rows = read_csv_file(out_dir / "gate_top.csv")
    assert tuple(top_cols) == analyze.GATE_TOP_FIELDS
    assert len(top_rows) >= 1
    assert all(r["token"].strip() != "" for r in top_rows)

    vocab_cols, vocab_rows = read_csv_file(out_dir / "gate_vocab.csv")
    assert tuple(vocab_cols) == analyze.GATE_VOCAB_FIELDS
    assert len(vocab_rows) >= 24

    probe_cols, probe_rows = read_csv_file(out_dir / "gate_probes.csv")
    assert tuple(probe_cols) == analyze.GATE_PROBES_FIELDS
    assert len(probe_rows) == 5
    for r in probe_rows:
        assert -1.0 <= float(r["cosine"]) <= 1.0
        assert 0.0 <= float(r["accuracy"]) <= 1.0

    # 8: memory_tokens.csv
    mem_cols, mem_rows = read_csv_file(out_dir / "memory_tokens.csv")
    assert tuple(mem_cols) == analyze.MEMORY_TOKENS_FIELDS
    assert len(mem_rows) >= 2 and len(mem_rows) % 2 == 0
    assert {r["kind"] for r in mem_rows} == {"own", "other"}
    assert all(r["before"] != "" and r["nearest"] != "" and r["next"] != "" for r in mem_rows)

    # 9: write_neurons.npy
    wn = np.load(out_dir / "write_neurons.npy")
    assert wn.ndim == 2 and wn.shape[0] >= 1 and wn.shape[1] == model.w1.shape[0]
    assert np.all(np.isfinite(wn)) and np.all(wn > 0)

    # 10 & 11: write_vectors.npy & write_labels.csv
    wv = np.load(out_dir / "write_vectors.npy")
    wl_cols, wl_rows = read_csv_file(out_dir / "write_labels.csv")
    assert tuple(wl_cols) == analyze.WRITE_LABELS_FIELDS
    assert wv.ndim == 2 and wv.shape == (len(wl_rows), model.w1.shape[0])
    assert {r["kind"] for r in wl_rows} == {"book", "agent trace"}


def test_fallbacks_when_ruler_and_pretrain_absent_or_empty(tmp_path):
    # Case 1: ruler_distance.jsonl and pretrain streams absent -> clean fallback to eval docs.
    eval_dir, pretrain_dir = _populate_synthetic_workspace(
        tmp_path / "partial", with_ruler=False, with_pretrain=False
    )
    model = tiny_fwem(lora=0, trained=True, gate_bias=0.35)
    memory = fwem.FWEMRunner(model, TOK)
    cfg = AnalyzeConfig(
        data=eval_dir,
        pretrain=pretrain_dir,
        out=tmp_path / "partial" / "out",
        model="tiny/qwen3.5",
        revision="rev0",
        window=16,
        write=12,
        gate_docs=4,
        gate_questions=2,
        cluster_docs=4,
        cluster_writes_per_doc=2,
        max_answer=6,
    )
    analyze.run(cfg, TOK, memory)
    out_dir = cfg.out / "analysis"
    _, wl_rows = read_csv_file(out_dir / "write_labels.csv")
    assert len(wl_rows) >= 2
    assert {r["kind"] for r in wl_rows} <= {"clinical", "article"}
    assert (out_dir / "write_vectors.npy").is_file()
    assert (out_dir / "write_neurons.npy").is_file()

    # Case 2: completely empty data directory -> no crash, headers only, no empty .npy files!
    empty_cfg = AnalyzeConfig(
        data=tmp_path / "empty" / "eval",
        pretrain=tmp_path / "empty" / "pretrain",
        out=tmp_path / "empty" / "out",
        model="tiny/qwen3.5",
        revision="rev0",
        vocab_top=12,
    )
    summary = analyze.run(empty_cfg, TOK, memory)
    empty_out = empty_cfg.out / "analysis"
    assert summary["attribution_examples"] == 0
    assert summary["gate_tokens"] == 0
    assert summary["gate_vocab_rows"] >= 24
    assert not (empty_out / "write_neurons.npy").exists()
    assert not (empty_out / "write_vectors.npy").exists()
    assert (empty_out / "attribution.csv").is_file()


def test_main_loads_local_checkpoint_with_lora(tmp_path, monkeypatch):
    eval_dir, pretrain_dir = _populate_synthetic_workspace(tmp_path)
    saved_model = tiny_fwem(lora=4, trained=True, gate_bias=0.35)
    ckpt_path = save_ckpt(tmp_path / "best.pt", saved_model)

    def fake_from_pretrained(cls, mcfg, device):
        del cls, device
        torch.manual_seed(999)
        return FWEM(mcfg, Backbone(tiny_lm(), cfg=mcfg))

    monkeypatch.setattr(FWEM, "from_pretrained", classmethod(fake_from_pretrained))
    monkeypatch.setattr(fwem.AutoTokenizer, "from_pretrained", lambda *a, **k: TOK)

    cfg = AnalyzeConfig(
        data=eval_dir,
        pretrain=pretrain_dir,
        out=tmp_path / "out",
        model="tiny/qwen3.5",
        revision="rev0",
        fwem_path=ckpt_path,
        window=16,
        write=12,
        attribution_per_distance=1,
        gate_docs=2,
        gate_questions=1,
        cluster_docs=2,
        cluster_writes_per_doc=2,
        max_answer=5,
        vocab_top=12,
    )
    analyze.main(cfg)
    assert (cfg.out / "analysis" / "attribution.csv").is_file()
    assert (cfg.out / "analysis" / "gate_vocab.csv").is_file()


def test_atomic_io(tmp_path):
    csv_path = tmp_path / "sub" / "demo.csv"
    analyze.write_csv_atomic(csv_path, ("a", "b"), [{"a": 1, "b": "x"}])
    analyze.write_csv_atomic(csv_path, ("a", "b"), [{"a": 2, "b": "y"}])
    _, rows = read_csv_file(csv_path)
    assert rows == [{"a": "2", "b": "y"}]
    assert not list(csv_path.parent.glob("*.tmp*"))

    npy_path = tmp_path / "sub" / "arr.npy"
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    analyze.write_npy_atomic(npy_path, arr)
    assert np.array_equal(np.load(npy_path), arr)
    assert not list(npy_path.parent.glob("*.tmp*"))
