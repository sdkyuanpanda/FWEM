"""Mechanistic and interpretability analysis runner for FWEM."""

import csv
import json
import math
import random
import re
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from einops import einsum, rearrange

from fwem.models import FWEM, Store
from fwem.models.cache import fork
from fwem.models.store import rms_norm

# isort: split
from transformers import PreTrainedTokenizerBase
from transformers.cache_utils import Cache

from fwem.eval import benchmarks, fwem
from fwem.eval.baselines import ask, encode
from fwem.eval.config import AnalyzeConfig, Bench, HarnessConfig
from fwem.eval.sample import Sample, read_samples
from fwem.format import ENDS

ATTRIBUTION_FIELDS = ("example", "read", "token", "write", "share")
FACTS_FIELDS = ("example", "fact_write", "distance", "writes")
GATE_EXAMPLE_FIELDS = ("step", "token", "gate", "reads", "question")
GATE_TOKENS_FIELDS = ("document", "step", "token", "category", "entropy", "gate", "read")
GATE_TOP_FIELDS = ("snippet", "position", "token", "gate")
GATE_VOCAB_FIELDS = ("token", "score")
GATE_PROBES_FIELDS = ("probe", "cosine", "accuracy")
MEMORY_TOKENS_FIELDS = ("example", "kind", "before", "nearest", "next")
WRITE_LABELS_FIELDS = ("document", "write", "kind")

OUTPUT_FILES = (
    "attribution.csv",
    "attribution_facts.csv",
    "gate_example.csv",
    "gate_tokens.csv",
    "gate_top.csv",
    "gate_vocab.csv",
    "gate_probes.csv",
    "memory_tokens.csv",
    "write_neurons.npy",
    "write_vectors.npy",
    "write_labels.csv",
)

CATEGORIES = ("name", "number", "word", "punctuation")

NEAREST_K = 5
NEXT_WORDS = 8
TOP_SNIPPETS = 5
SNIPPET_LEN = 10
BEFORE_CHARS = 60

PRETRAIN_KINDS = {
    "pg19": "book",
    "swe_agent": "agent trace",
    "openhands": "agent trace",
    "swe_smith": "agent trace",
}
BENCH_KINDS = {
    "narrativeqa": "book",
    "ruler_distance": "book",
    "ruler": "book",
    "babilong": "book",
    "quality": "article",
    "longhealth": "clinical",
    "qasper": "paper",
    "longmemeval_s": "dialogue",
    "longmemeval_m": "dialogue",
}
ATTRIBUTION_BENCHES = (
    "ruler_distance",
    "ruler",
    "babilong",
    "longhealth",
    "narrativeqa",
    "quality",
)
GATE_BENCHES = (
    "longhealth",
    "narrativeqa",
    "quality",
    "longmemeval_s",
    "qasper",
    "babilong",
    "ruler_distance",
    "ruler",
)
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")


@dataclass
class ReadEvent:
    """One memory-read event captured during greedy decoding."""

    step: int
    token: str
    before: str
    activation: torch.Tensor | None = None
    mem_own: torch.Tensor | None = None
    mem_other: torch.Tensor | None = None
    hidden: torch.Tensor | None = None


@dataclass
class StepTrace:
    """Per-token trace at one generated text token."""

    step: int
    token_id: int
    token: str
    category: str
    entropy: float
    gate: float
    reads: int
    hidden: torch.Tensor | None = None


@dataclass
class AnswerTrace:
    """Full traced greedy answer for one prompt."""

    out: list[int]
    text: str
    steps: list[StepTrace]
    events: list[ReadEvent]
    ended: bool


def write_csv_atomic(path: Path, fieldnames: Sequence[str], rows: Iterable[dict]) -> int:
    """Writes CSV rows atomically through a `.tmp` sibling file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    count = 0
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            count += 1
    tmp.replace(path)
    return count


def write_npy_atomic(path: Path, array: np.ndarray) -> None:
    """Writes a NumPy `.npy` file atomically through a `.tmp` sibling file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        np.save(handle, array)
    tmp.replace(path)


@torch.no_grad()
def neuron_update_norms(dw1: torch.Tensor, dw2: torch.Tensor) -> torch.Tensor:
    """Returns per-neuron L2 update norms `sqrt(||dw1_i||^2 + ||dw2_i||^2)`."""
    w1_sq = einsum(dw1.float(), dw1.float(), "n d, n d -> n")
    w2_sq = einsum(dw2.float(), dw2.float(), "d n, d n -> n")
    return (w1_sq + w2_sq).sqrt().cpu()


@torch.no_grad()
def write_with_deltas(
    memory: fwem.FWEMRunner,
    ids: list[int],
    chunk: int,
    *,
    delta_dtype: torch.dtype = torch.bfloat16,
    keep_deltas: bool = True,
) -> tuple[Store | None, list[torch.Tensor], np.ndarray]:
    """Writes `ids` sequentially in chunks, returning store, CPU `dW2` deltas, and neuron norms."""
    if chunk <= 0:
        raise ValueError(f"Write chunk size must be positive, got {chunk}.")
    if not ids:
        neurons = memory.model.w1.shape[0]
        return None, [], np.zeros((0, neurons), dtype=np.float32)

    store = memory.model.blank()
    deltas: list[torch.Tensor] = []
    norms: list[np.ndarray] = []
    for first in range(0, len(ids), chunk):
        part = torch.tensor(ids[first : first + chunk], dtype=torch.long, device=memory.device)
        states = memory.model.text_states(torch.cat([memory.given, part]), store)
        dw1, dw2 = memory.model.writer(states)
        norms.append(neuron_update_norms(dw1, dw2).numpy())
        if keep_deltas:
            deltas.append(dw2.detach().to(device="cpu", dtype=delta_dtype))
        store = store.add(dw1, dw2)
        del part, states, dw1, dw2
    return store, deltas, np.stack(norms, axis=0).astype(np.float32)


@torch.no_grad()
def read_activation(
    model: FWEM, hidden: torch.Tensor, store: Store
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes the store read activation `a` and exact output delta `W2 @ a`."""
    query = model.reader.query(rms_norm(hidden)).float()
    act = F.gelu(rms_norm(query) @ store.w1.T)
    delta = act @ store.w2.T
    return act, delta


@torch.no_grad()
def attribute_reads(
    activations: Sequence[torch.Tensor],
    deltas: Sequence[torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Splits each read delta across writes via `r_k = dW2^(k) @ a` with O(1) GPU VRAM."""
    if not activations or not deltas:
        raise ValueError("Attribution requires at least one read activation and one write delta.")
    act_mat = torch.stack([a.float() for a in activations], dim=0).to(device)
    parts: list[torch.Tensor] = []
    for dw2_cpu in deltas:
        w = dw2_cpu.to(device=device, dtype=torch.float32)
        parts.append((act_mat @ w.T).cpu())
        del w
    contribs = torch.stack(parts, dim=0)
    total = contribs.sum(dim=0)
    denom = einsum(total, total, "r d, r d -> r")
    dots = einsum(contribs, total, "k r d, r d -> r k")
    uniform = torch.full_like(dots, 1.0 / len(deltas))
    safe = rearrange(denom > 1e-12, "r -> r 1")
    shares = torch.where(safe, dots / rearrange(denom.clamp_min(1e-12), "r -> r 1"), uniform)
    return shares, total


@torch.no_grad()
def entropy_nats(logits: torch.Tensor) -> float:
    """Returns Shannon entropy in nats of a 1-D logit vector `[vocab]`."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    probs = log_probs.exp()
    terms = torch.where(probs > 0, probs * log_probs, torch.zeros_like(probs))
    return float((-terms.sum()).clamp_min(0.0).item())


def categorize_token(token: str, prev_token: str = "", step: int = 0) -> str:
    """Classifies a decoded text token strictly into `CATEGORIES`."""
    stripped = token.strip()
    if not stripped:
        return "punctuation"
    if any(ch.isdigit() for ch in stripped):
        return "number"
    if not any(ch.isalnum() for ch in stripped):
        return "punctuation"
    alpha = "".join(ch for ch in stripped if ch.isalpha())
    after_boundary = step == 0 or prev_token.rstrip().endswith((".", "!", "?", "\n", ":"))
    if alpha:
        if len(alpha) >= 2 and alpha.isupper():
            return "name"
        if alpha[0].isupper() and not after_boundary and alpha != "I":
            return "name"
        if any(ch.isupper() for ch in alpha[1:]):
            return "name"
    return "word"


def _is_clean_token(text: str, *, allow_pipe: bool) -> bool:
    """Returns True if a decoded vocab token is printable, non-empty, and non-special."""
    stripped = text.strip()
    if not stripped:
        return False
    if "\ufffd" in stripped:
        return False
    if stripped.startswith("<|") and stripped.endswith("|>"):
        return False
    if not allow_pipe and "|" in stripped:
        return False
    return all(ch.isprintable() and not ch.isspace() for ch in stripped)


def clean_vocab(
    tokenizer: PreTrainedTokenizerBase,
    vocab_size: int,
    *,
    allow_pipe: bool = True,
) -> tuple[list[int], list[str]]:
    """Returns `(token_ids, stripped_texts)` for clean printable non-special vocabulary tokens."""
    limit = vocab_size
    if hasattr(tokenizer, "__len__"):
        try:
            tok_len = len(tokenizer)
            if tok_len > 0:
                limit = min(limit, tok_len)
        except TypeError:
            pass
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    candidate_ids = [tid for tid in range(limit) if tid not in special_ids]
    if hasattr(tokenizer, "batch_decode"):
        decoded = tokenizer.batch_decode(
            [[tid] for tid in candidate_ids], skip_special_tokens=False
        )
    else:
        decoded = [tokenizer.decode([tid], skip_special_tokens=False) for tid in candidate_ids]
    ids: list[int] = []
    texts: list[str] = []
    for tid, text in zip(candidate_ids, decoded, strict=True):
        if _is_clean_token(text, allow_pipe=allow_pipe):
            ids.append(tid)
            texts.append(text.strip())
    return ids, texts


@torch.no_grad()
def gate_vocab_rows(
    model: FWEM, tokenizer: PreTrainedTokenizerBase, top_k: int
) -> list[dict[str, object]]:
    """Computes vocabulary alignment `(W_U @ w_G)_v` and returns top/bottom clean tokens."""
    w_u = model.backbone.lm.lm_head.weight.detach().float()
    w_g = model.reader.gate.weight[0].detach().float().to(w_u.device)
    scores = (w_u @ w_g).cpu()
    ids, texts = clean_vocab(tokenizer, int(w_u.shape[0]), allow_pipe=True)
    best: dict[str, float] = {}
    for tid, text in zip(ids, texts, strict=True):
        val = float(scores[tid].item())
        if text not in best or abs(val) > abs(best[text]):
            best[text] = val
    ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)
    if len(ranked) <= 2 * top_k:
        chosen = ranked
    else:
        chosen = ranked[:top_k] + ranked[-top_k:]
    return [{"token": tok, "score": f"{score:.6f}"} for tok, score in chosen]


@torch.no_grad()
def nearest_words(
    vec: torch.Tensor, emb_norm: torch.Tensor, words: Sequence[str], k: int = NEAREST_K
) -> list[str]:
    """Returns the `k` distinct nearest vocabulary words to `vec` by cosine similarity."""
    if emb_norm.shape[0] == 0:
        return []
    q = F.normalize(vec.to(device=emb_norm.device, dtype=torch.float32), dim=-1)
    sims = emb_norm @ q
    pool = min(max(k * 6, 32), int(emb_norm.shape[0]))
    indices = torch.topk(sims, k=pool).indices.tolist()
    out: list[str] = []
    seen: set[str] = set()
    for idx in indices:
        word = words[idx]
        key = word.lower()
        if key not in seen:
            seen.add(key)
            out.append(word)
            if len(out) >= k:
                break
    return out


def _format_before(tokens: Sequence[str]) -> str:
    """Formats the answer prefix before a read; guaranteed non-empty for CSV safety."""
    text = " ".join("".join(tokens).split()).strip()
    if not text:
        return "[start]"
    if len(text) > BEFORE_CHARS:
        text = "..." + text[-(BEFORE_CHARS - 3) :]
    return text


def _extract_next_words(tokens: Sequence[str], limit: int = NEXT_WORDS) -> list[str]:
    """Extracts up to `limit` clean words from tokens generated after a read."""
    text = "".join(tokens)
    words = [w for w in WORD_RE.findall(text) if "|" not in w]
    if words:
        return words[:limit]
    fallback = [t.strip().replace("|", "") for t in tokens if t.strip().replace("|", "")]
    return fallback[:limit]


@torch.no_grad()
def trace_answer(
    memory: fwem.FWEMRunner,
    tokenizer: PreTrainedTokenizerBase,
    prompt: list[int],
    ends: tuple[int, ...],
    limit: int,
    store: Store | None,
    policy: fwem.Policy,
    *,
    base_cache: Cache | None = None,
    other_store: Store | None = None,
    record_activations: bool = False,
    record_states: bool = False,
    record_memory: bool = False,
) -> AnswerTrace:
    """Prefills `prompt` and runs greedy decoding with full gate, entropy, and read tracing."""
    read_room = 0 if store is None or policy.mode == "none" else memory.model.cfg.answer_reads
    extra = len(prompt) + limit + read_room
    cache = (
        memory.model.backbone.cache(size=extra)
        if base_cache is None
        else fork(base_cache, size=extra)
    )
    state = memory.prefill(prompt, cache)

    most, total = memory.model.cfg.max_reads, memory.model.cfg.answer_reads
    out: list[int] = []
    out_texts: list[str] = []
    steps: list[StepTrace] = []
    events: list[ReadEvent] = []
    reads = 0
    ended = False

    while len(out) < limit:
        pre_state = state
        pre_gate = float(memory.model.reader.logit(pre_state).sigmoid().item())
        pre_logits = memory.model.backbone.logits(pre_state)
        pre_entropy = entropy_nats(pre_logits)
        pre_hidden = pre_state.detach().float().cpu() if record_states else None

        row = 0
        pending: list[ReadEvent] = []
        while memory._should_read(state, store, policy, len(out), row, reads, most, total):
            act_cpu: torch.Tensor | None = None
            if record_activations and store is not None:
                act, _ = read_activation(memory.model, state, store)
                act_cpu = act.cpu()
            mem_token = memory.model.reader(state, store)
            mem_own: torch.Tensor | None = None
            mem_other: torch.Tensor | None = None
            read_h: torch.Tensor | None = None
            if record_memory:
                mem_own = mem_token.detach().float().cpu()
                if other_store is not None:
                    mem_other = memory.model.reader(state, other_store).detach().float().cpu()
                else:
                    read_h = state.detach().float().cpu()
            pending.append(
                ReadEvent(
                    step=len(out),
                    token="",
                    before=_format_before(out_texts),
                    activation=act_cpu,
                    mem_own=mem_own,
                    mem_other=mem_other,
                    hidden=read_h,
                )
            )
            state = memory.model.backbone(rearrange(mem_token, "d -> 1 d"), cache)[0]
            reads += 1
            row += 1

        logits = pre_logits if row == 0 else memory.model.backbone.logits(state)
        tok_tensor = logits.argmax(-1)
        tok_id = int(tok_tensor.item())
        if tok_id in ends:
            for ev in pending:
                ev.token = "<eos>"
            events.extend(pending)
            ended = True
            break

        tok_text = tokenizer.decode([tok_id], skip_special_tokens=False)
        clean_label = tok_text.strip() or repr(tok_text)
        for ev in pending:
            ev.token = clean_label
        events.extend(pending)

        prev = out_texts[-1] if out_texts else ""
        steps.append(
            StepTrace(
                step=len(out),
                token_id=tok_id,
                token=tok_text,
                category=categorize_token(tok_text, prev, len(out)),
                entropy=pre_entropy,
                gate=pre_gate,
                reads=row,
                hidden=pre_hidden,
            )
        )
        out.append(tok_id)
        out_texts.append(tok_text)
        state = memory.model.backbone(rearrange(tok_tensor, "-> 1"), cache)[0]

    text = tokenizer.decode(out, skip_special_tokens=True)
    return AnswerTrace(out=out, text=text, steps=steps, events=events, ended=ended)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    """Returns cosine similarity between two 1-D vectors, or 0.0 if either has zero norm."""
    na = float(a.norm().item())
    nb = float(b.norm().item())
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float((torch.dot(a, b) / (na * nb)).clamp(-1.0, 1.0).item())


def fit_ridge_probe(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    l2: float = 1.0,
) -> tuple[torch.Tensor, float]:
    """Fits closed-form L2-regularized Ridge regression and returns `(weight, heldout_accuracy)`."""
    n, dim = x_tr.shape
    x_mean = x_tr.mean(dim=0, keepdim=True)
    y_mean = y_tr.mean()
    xc = x_tr - x_mean
    yc = y_tr - y_mean
    if float(yc.abs().max().item()) <= 1e-12:
        return torch.zeros(dim, dtype=torch.float32), 1.0

    alpha = max(l2 * n, 1e-6)
    if n >= dim:
        gram = xc.T @ xc + alpha * torch.eye(dim, dtype=torch.float32)
        w = torch.linalg.solve(gram, xc.T @ yc)
    else:
        gram = xc @ xc.T + alpha * torch.eye(n, dtype=torch.float32)
        dual = torch.linalg.solve(gram, yc)
        w = xc.T @ dual

    pred_val = (x_val - x_mean) @ w + y_mean
    med = float(y_tr.median().item())
    acc = float(((pred_val >= med) == (y_val >= med)).float().mean().item())
    return w.detach(), acc


def fit_logistic_probe(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    l2: float = 1.0,
) -> tuple[torch.Tensor, float]:
    """Fits class-balanced L2-regularized logistic regression via L-BFGS."""
    dim = x_tr.shape[1]
    pos = int((y_tr > 0.5).sum().item())
    neg = len(y_tr) - pos
    if pos == 0 or neg == 0:
        maj = pos >= neg
        acc = float(((y_val > 0.5) == maj).float().mean().item())
        return torch.zeros(dim, dtype=torch.float32), acc

    x_t = x_tr.detach().float().cpu()
    y_t = y_tr.detach().float().cpu()
    w_pos = 0.5 * len(y_t) / pos
    w_neg = 0.5 * len(y_t) / neg
    sample_w = torch.where(y_t > 0.5, w_pos, w_neg)

    with torch.enable_grad():
        weight = torch.zeros(dim, dtype=torch.float32, requires_grad=True)
        bias = torch.zeros((), dtype=torch.float32, requires_grad=True)
        opt = torch.optim.LBFGS([weight, bias], lr=1.0, max_iter=40, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            opt.zero_grad()
            logits = x_t @ weight + bias
            bce = F.binary_cross_entropy_with_logits(logits, y_t, reduction="none")
            loss = (bce * sample_w).mean() + 0.5 * l2 * weight.pow(2).sum()
            loss.backward()
            return loss

        opt.step(closure)

    w_out = weight.detach()
    b_out = bias.detach()
    pred_val = (x_val.detach().float().cpu() @ w_out + b_out) >= 0.0
    acc = float((pred_val == (y_val.detach().float().cpu() > 0.5)).float().mean().item())
    return w_out, acc


def gate_probe_rows(
    model: FWEM,
    states: Sequence[torch.Tensor],
    doc_ids: Sequence[str],
    entropies: Sequence[float],
    categories: Sequence[str],
    steps: Sequence[int],
) -> list[dict[str, object]]:
    """Trains linear probes in `rms_norm(h)` space and computes cosine with the gate direction."""
    if len(states) < 3:
        return []
    x_all = rms_norm(torch.stack(list(states), dim=0).float().cpu())
    unique_docs = list(dict.fromkeys(doc_ids))
    if len(unique_docs) >= 2:
        n_val_docs = max(1, len(unique_docs) // 5)
        val_docs = set(unique_docs[-n_val_docs:])
        val_mask = torch.tensor([d in val_docs for d in doc_ids], dtype=torch.bool)
        if int((~val_mask).sum().item()) < 2 or int(val_mask.sum().item()) < 1:
            split = max(2, int(0.8 * len(states)))
            val_mask = torch.arange(len(states)) >= split
    else:
        split = max(2, int(0.8 * len(states)))
        val_mask = torch.arange(len(states)) >= split
    tr_mask = ~val_mask

    x_tr, x_val = x_all[tr_mask], x_all[val_mask]
    w_g = model.reader.gate.weight[0].detach().float().cpu()

    y_entropy = torch.tensor(entropies, dtype=torch.float32)
    y_number = torch.tensor(
        [1.0 if c == "number" else 0.0 for c in categories], dtype=torch.float32
    )
    y_name = torch.tensor([1.0 if c == "name" else 0.0 for c in categories], dtype=torch.float32)
    y_start = torch.tensor([1.0 if s == 0 else 0.0 for s in steps], dtype=torch.float32)
    y_pos = torch.tensor([float(s) for s in steps], dtype=torch.float32)

    specs = (
        ("Entropy of the LM", y_entropy, True),
        ("A number next", y_number, False),
        ("A name next", y_name, False),
        ("Start of the answer", y_start, False),
        ("Position", y_pos, True),
    )
    rows: list[dict[str, object]] = []
    for name, target, continuous in specs:
        fitter = fit_ridge_probe if continuous else fit_logistic_probe
        w_probe, acc = fitter(x_tr, target[tr_mask], x_val, target[val_mask])
        cos = _cosine(w_probe, w_g)
        rows.append({"probe": name, "cosine": f"{cos:.6f}", "accuracy": f"{acc:.6f}"})
    return rows


def locate_fact_write(
    sample: Sample,
    all_ids: list[int],
    write_ids: list[int],
    chunk_size: int,
    tokenizer: PreTrainedTokenizerBase,
) -> tuple[int, int] | None:
    """Finds `(fact_write, distance)` for a sample whose fact lies in `write_ids`."""
    if not write_ids or chunk_size <= 0:
        return None
    writes = math.ceil(len(write_ids) / chunk_size)

    measured = sample.meta.get("measured")
    est_write: int | None = None
    if measured is not None:
        fact_tok = len(all_ids) - int(measured)
        if fact_tok >= len(write_ids):
            return None
        est_write = max(0, min(writes - 1, fact_tok // chunk_size))

    golds = [g.strip() for g in sample.golds if g and g.strip()]
    hits: list[int] = []
    if golds:
        for k in range(writes):
            part_ids = write_ids[k * chunk_size : (k + 1) * chunk_size]
            text = tokenizer.decode(part_ids, skip_special_tokens=False)
            if any(g in text for g in golds):
                hits.append(k)
        if not hits:
            low_golds = [g.lower() for g in golds]
            for k in range(writes):
                part_ids = write_ids[k * chunk_size : (k + 1) * chunk_size]
                text = tokenizer.decode(part_ids, skip_special_tokens=False).lower()
                if any(g in text for g in low_golds):
                    hits.append(k)
        if not hits and writes >= 2:
            low_golds = [g.lower() for g in golds]
            for k in range(writes - 1):
                span_ids = write_ids[k * chunk_size : (k + 2) * chunk_size]
                text = tokenizer.decode(span_ids, skip_special_tokens=False).lower()
                if any(g in text for g in low_golds):
                    hits.append(k)

    if hits:
        if est_write is not None:
            fact_write = min(hits, key=lambda k: abs(k - est_write))
        else:
            fact_write = hits[0]
    elif est_write is not None:
        fact_write = est_write
    else:
        return None

    if not (0 <= fact_write < writes):
        return None
    meta_dist = sample.meta.get("distance")
    if meta_dist is not None and int(meta_dist) > 0:
        distance = int(meta_dist)
    else:
        approx_pos = fact_write * chunk_size + min(
            chunk_size // 2, len(write_ids) - fact_write * chunk_size
        )
        distance = max(1, len(all_ids) - approx_pos)
    return fact_write, distance


def select_attribution_samples(cfg: AnalyzeConfig) -> list[Sample]:
    """Selects samples for exact write-to-read attribution from cached eval JSONLs."""
    rd_path = cfg.data / "ruler_distance.jsonl"
    if rd_path.is_file():
        by_dist: dict[int, list[Sample]] = defaultdict(list)
        for sample in read_samples(rd_path):
            dist = int(sample.meta.get("distance", 0))
            if dist > cfg.window and len(by_dist[dist]) < cfg.attribution_per_distance:
                by_dist[dist].append(sample)
        selected: list[Sample] = []
        for dist in sorted(by_dist):
            selected.extend(by_dist[dist])
        if selected:
            return selected

    cap = max(1, cfg.attribution_per_distance * 6)
    for name in ATTRIBUTION_BENCHES[1:]:
        path = cfg.data / f"{name}.jsonl"
        if not path.is_file():
            continue
        found = [s for s in read_samples(path) if s.length == 0 or s.length > cfg.window]
        if not found:
            found = list(read_samples(path))
        if found:
            return found[:cap]
    return []


def select_gate_docs(cfg: AnalyzeConfig) -> list[tuple[str, list[Sample]]]:
    """Selects diverse held-out documents and questions for gate and memory-token analyses."""
    per_bench: list[tuple[str, list[list[Sample]]]] = []
    for name in GATE_BENCHES:
        path = cfg.data / f"{name}.jsonl"
        if not path.is_file():
            continue
        docs: dict[str, list[Sample]] = {}
        for sample in read_samples(path):
            group = docs.setdefault(sample.doc, [])
            if len(group) < cfg.gate_questions:
                group.append(sample)
        if docs:
            per_bench.append((name, list(docs.values())))

    if not per_bench:
        return []

    out: list[tuple[str, list[Sample]]] = []
    cursors = [0] * len(per_bench)
    while len(out) < cfg.gate_docs:
        progressed = False
        for i, (name, doc_list) in enumerate(per_bench):
            if cursors[i] < len(doc_list):
                out.append((name, doc_list[cursors[i]]))
                cursors[i] += 1
                progressed = True
                if len(out) >= cfg.gate_docs:
                    break
        if not progressed:
            break
    return out


def _read_streams(data: Path) -> list[dict]:
    """Returns rows from `<data>/streams/index.jsonl`, or an empty list if absent."""
    path = data / "streams" / "index.jsonl"
    if not path.is_file():
        return []
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _load_stream(data: Path, sid: str) -> np.ndarray:
    """Loads one cached token stream array."""
    arr = np.load(data / "streams" / f"{sid}.npy")
    arr.flags.writeable = False
    return arr


def select_cluster_chunks(
    cfg: AnalyzeConfig, tokenizer: PreTrainedTokenizerBase
) -> list[tuple[str, str, list[int]]]:
    """Selects token streams across text domains for write-vector clustering."""
    max_tokens = cfg.cluster_writes_per_doc * cfg.write
    rng = random.Random(cfg.seed)

    index_path = cfg.pretrain / "streams" / "index.jsonl"
    if index_path.is_file():
        all_rows = _read_streams(cfg.pretrain)
        test_rows = [r for r in all_rows if r.get("split") == "test"]
        pool = test_rows or all_rows
        by_kind: dict[str, list[dict]] = defaultdict(list)
        for row in pool:
            kind = PRETRAIN_KINDS.get(row.get("source", ""))
            sid = row.get("id")
            if kind and sid and (cfg.pretrain / "streams" / f"{sid}.npy").is_file():
                by_kind[kind].append(row)

        if "book" in by_kind and "agent trace" in by_kind:
            drop_ids = set()
            for marker in ("<|im_start|>", "<|im_end|>"):
                try:
                    encoded = encode(tokenizer, marker)
                    if len(encoded) == 1:
                        drop_ids.add(encoded[0])
                except (KeyError, ValueError):
                    pass
            half = max(1, cfg.cluster_docs // 2)
            quotas = (("book", half), ("agent trace", max(1, cfg.cluster_docs - half)))
            out: list[tuple[str, str, list[int]]] = []
            for kind, quota in quotas:
                rows = list(by_kind[kind])
                rng.shuffle(rows)
                for row in rows[:quota]:
                    sid = str(row["id"])
                    arr = _load_stream(cfg.pretrain, sid)
                    if drop_ids:
                        arr = arr[~np.isin(arr, np.array(sorted(drop_ids), dtype=arr.dtype))]
                    offset = 32 if len(arr) > cfg.write + 32 else 0
                    ids = arr[offset : offset + max_tokens].astype(int).tolist()
                    if ids:
                        out.append((sid, kind, ids))
            if out:
                return out

    by_domain: dict[str, list[tuple[str, Sample]]] = defaultdict(list)
    seen_docs: set[str] = set()
    for name in GATE_BENCHES:
        path = cfg.data / f"{name}.jsonl"
        if not path.is_file():
            continue
        kind = BENCH_KINDS.get(name, name)
        for sample in read_samples(path):
            if sample.doc in seen_docs:
                continue
            seen_docs.add(sample.doc)
            by_domain[kind].append((sample.doc, sample))
            if len(by_domain[kind]) >= cfg.cluster_docs:
                break

    if not by_domain:
        return []
    domains = sorted(by_domain)
    out = []
    cursors = {d: 0 for d in domains}
    while len(out) < cfg.cluster_docs:
        progressed = False
        for domain in domains:
            items = by_domain[domain]
            if cursors[domain] < len(items):
                doc_id, sample = items[cursors[domain]]
                cursors[domain] += 1
                ids = encode(tokenizer, sample.context.strip())[:max_tokens]
                if ids:
                    out.append((doc_id, domain, ids))
                progressed = True
                if len(out) >= cfg.cluster_docs:
                    break
        if not progressed:
            break
    return out


def _select_featured_example(candidates: Sequence[dict]) -> int:
    """Deterministically picks the best example index to promote to `example == 0`."""

    def rank_key(idx: int) -> tuple[bool, bool, bool, bool, int]:
        item = candidates[idx]
        writes = int(item["writes"])
        fact_w = int(item["fact_write"])
        n_tokens = len(item["trace"].steps)
        n_reads = len(item["trace"].events)
        mid_fact = (0.2 * writes <= fact_w <= 0.85 * writes) if writes >= 5 else True
        concise_toks = 2 <= n_tokens <= 20
        concise_reads = 1 <= n_reads <= 16
        return (
            not bool(item["correct"]),
            not mid_fact,
            not concise_toks,
            not concise_reads,
            idx,
        )

    return min(range(len(candidates)), key=rank_key)


def _gate_example_rows(trace: AnswerTrace, question: str) -> list[dict[str, object]]:
    """Builds `gate_example.csv` rows from one traced answer."""
    return [
        {
            "step": s.step,
            "token": s.token,
            "gate": f"{s.gate:.6f}",
            "reads": s.reads,
            "question": question,
        }
        for s in trace.steps
    ]


@torch.no_grad()
def run_attribution(
    cfg: AnalyzeConfig,
    harness: HarnessConfig,
    memory: fwem.FWEMRunner,
    tokenizer: PreTrainedTokenizerBase,
    ends: tuple[int, ...],
    *,
    delta_dtype: torch.dtype = torch.bfloat16,
) -> tuple[list[dict], list[dict], list[dict], np.ndarray | None, float]:
    """Runs write-to-read attribution and collects `write_neurons.npy` + `gate_example.csv`."""
    samples = select_attribution_samples(cfg)
    if not samples:
        return [], [], [], None, 0.0

    policy = fwem.POLICIES["fwem"]
    candidates: list[dict] = []
    longest_norms: np.ndarray | None = None

    for sample in samples:
        all_ids = encode(tokenizer, sample.context)
        use_policy = policy if len(all_ids) > cfg.window else fwem.POLICIES["fwem_doc"]
        write_ids, context = fwem.inputs(harness, tokenizer, use_policy, sample)
        located = locate_fact_write(sample, all_ids, write_ids, cfg.write, tokenizer)
        if located is None:
            continue
        fact_write, distance = located

        store, deltas, norms = write_with_deltas(
            memory, write_ids, cfg.write, delta_dtype=delta_dtype, keep_deltas=True
        )
        if store is None or not deltas:
            continue
        if longest_norms is None or norms.shape[0] > longest_norms.shape[0]:
            longest_norms = norms

        bench = Bench(sample.bench, max_answer=cfg.max_answer)
        prompt = ask(tokenizer, bench, sample, context)
        trace = trace_answer(
            memory,
            tokenizer,
            prompt,
            ends,
            cfg.max_answer,
            store,
            use_policy,
            record_activations=True,
        )
        activations = [ev.activation for ev in trace.events if ev.activation is not None]
        if not activations or not trace.steps:
            del store, deltas
            continue

        shares, _ = attribute_reads(activations, deltas, memory.device)
        read_tokens = [ev.token for ev in trace.events if ev.activation is not None]
        for ev in trace.events:
            ev.activation = None
        scored = benchmarks.score(sample, trace.text)
        correct = float(scored.get("score", 0.0)) >= 1.0
        candidates.append(
            {
                "question": sample.question,
                "fact_write": fact_write,
                "distance": distance,
                "writes": len(deltas),
                "trace": trace,
                "read_tokens": read_tokens,
                "shares": shares,
                "correct": correct,
            }
        )
        del store, deltas

    if not candidates:
        return [], [], [], longest_norms, 0.0

    featured_idx = _select_featured_example(candidates)
    order = [featured_idx] + [i for i in range(len(candidates)) if i != featured_idx]
    ordered = [candidates[i] for i in order]

    attr_rows: list[dict] = []
    fact_rows: list[dict] = []
    best_fact_shares: list[float] = []
    for ex_idx, item in enumerate(ordered):
        shares = item["shares"]
        writes = int(item["writes"])
        fact_w = int(item["fact_write"])
        fact_rows.append(
            {
                "example": ex_idx,
                "fact_write": fact_w,
                "distance": int(item["distance"]),
                "writes": writes,
            }
        )
        best_fact_shares.append(float(shares[:, fact_w].max().item()))
        for r_idx, read_tok in enumerate(item["read_tokens"]):
            row_shares = shares[r_idx].tolist()
            for w_idx in range(writes):
                attr_rows.append(
                    {
                        "example": ex_idx,
                        "read": r_idx,
                        "token": read_tok,
                        "write": w_idx,
                        "share": f"{row_shares[w_idx]:.6f}",
                    }
                )

    example_rows = _gate_example_rows(ordered[0]["trace"], str(ordered[0]["question"]))
    median_share = float(np.median(best_fact_shares)) if best_fact_shares else 0.0
    return attr_rows, fact_rows, example_rows, longest_norms, median_share


def _top_gate_rows(traces: Sequence[AnswerTrace], n_snippets: int = TOP_SNIPPETS) -> list[dict]:
    """Selects concise high-gate token windows across distinct answers for `gate_top.csv`."""
    ranked: list[tuple[float, list[StepTrace]]] = []
    for trace in traces:
        visible = [s for s in trace.steps if s.token.strip()]
        if not visible:
            continue
        mid = visible[1:] if len(visible) > 1 else visible
        peak_step = max(mid, key=lambda s: s.gate)
        peak_idx = visible.index(peak_step)
        start = max(0, min(peak_idx - SNIPPET_LEN // 2, len(visible) - SNIPPET_LEN))
        window = visible[start : start + SNIPPET_LEN]
        ranked.append((peak_step.gate, window))

    ranked.sort(key=lambda item: item[0], reverse=True)
    rows: list[dict] = []
    for s_idx, (_, window) in enumerate(ranked[:n_snippets]):
        for pos, step in enumerate(window):
            tok_clean = step.token.replace("\r", " ").replace("\n", " ")
            rows.append(
                {
                    "snippet": s_idx,
                    "position": pos,
                    "token": tok_clean,
                    "gate": f"{step.gate:.6f}",
                }
            )
    return rows


@torch.no_grad()
def _memory_token_rows(
    model: FWEM,
    tokenizer: PreTrainedTokenizerBase,
    pairs: Sequence[tuple[str, torch.Tensor, torch.Tensor, list[str]]],
    limit: int,
    seed: int,
) -> tuple[list[dict], float, float]:
    """Decodes nearest words for paired `(own, other)` memory tokens and computes hit rates."""
    if not pairs:
        return [], 0.0, 0.0

    emb = model.backbone.lm.model.embed_tokens.weight.detach().float()
    clean_ids, clean_words = clean_vocab(tokenizer, int(emb.shape[0]), allow_pipe=False)
    if not clean_ids:
        return [], 0.0, 0.0
    id_tensor = torch.tensor(clean_ids, dtype=torch.long, device=emb.device)
    emb_norm = F.normalize(emb[id_tensor], dim=-1)

    selected = list(pairs)
    if len(selected) > limit:
        rng = random.Random(seed)
        selected = rng.sample(selected, limit)

    rows: list[dict] = []
    own_hits, other_hits = 0, 0
    for ex_idx, (before, mem_own, mem_other, nxt_words) in enumerate(selected):
        own_near = nearest_words(mem_own, emb_norm, clean_words, k=NEAREST_K)
        other_near = nearest_words(mem_other, emb_norm, clean_words, k=NEAREST_K)
        if not own_near or not other_near:
            continue
        nxt_set = {w.lower() for w in nxt_words[:NEXT_WORDS]}
        own_hits += int(bool({w.lower() for w in own_near} & nxt_set))
        other_hits += int(bool({w.lower() for w in other_near} & nxt_set))
        nxt_str = "|".join(nxt_words[:NEXT_WORDS])
        rows.append(
            {
                "example": ex_idx,
                "kind": "own",
                "before": before,
                "nearest": "|".join(own_near),
                "next": nxt_str,
            }
        )
        rows.append(
            {
                "example": ex_idx,
                "kind": "other",
                "before": before,
                "nearest": "|".join(other_near),
                "next": nxt_str,
            }
        )
    n_pairs = len(rows) // 2
    if n_pairs == 0:
        return [], 0.0, 0.0
    return rows, own_hits / n_pairs, other_hits / n_pairs


@torch.no_grad()
def run_gate_and_memory(
    cfg: AnalyzeConfig,
    harness: HarnessConfig,
    memory: fwem.FWEMRunner,
    tokenizer: PreTrainedTokenizerBase,
    ends: tuple[int, ...],
) -> tuple[
    list[dict],
    list[dict],
    list[dict],
    list[dict],
    list[dict],
    np.ndarray | None,
    float,
    float,
]:
    """Runs gate, entropy, top-snippet, linear-probe, and memory-token analyses."""
    docs = select_gate_docs(cfg)
    if not docs:
        return [], [], [], [], [], None, 0.0, 0.0

    token_rows: list[dict] = []
    all_traces: list[AnswerTrace] = []
    probe_states: list[torch.Tensor] = []
    probe_docs: list[str] = []
    probe_entropies: list[float] = []
    probe_cats: list[str] = []
    probe_steps: list[int] = []
    mem_pairs: list[tuple[str, torch.Tensor, torch.Tensor, list[str]]] = []
    deferred_first: list[tuple[str, torch.Tensor, torch.Tensor, list[str]]] = []
    fallback_example: list[dict] = []
    fallback_norms: np.ndarray | None = None

    prev_store: Store | None = None
    for bench_name, samples in docs:
        first = samples[0]
        all_ids = encode(tokenizer, first.context)
        use_doc_mode = bench_name in ("quality", "qasper") or len(all_ids) <= cfg.window
        policy = fwem.POLICIES["fwem_doc"] if use_doc_mode else fwem.POLICIES["fwem"]
        write_ids, context = fwem.inputs(harness, tokenizer, policy, first)
        store, _, norms = write_with_deltas(memory, write_ids, cfg.write, keep_deltas=False)
        if store is None:
            continue
        if fallback_norms is None or norms.shape[0] > fallback_norms.shape[0]:
            fallback_norms = norms

        if deferred_first:
            for before, mem_own, h_cpu, nxt_words in deferred_first:
                mem_other = (
                    memory.model.reader(h_cpu.to(memory.device), store).detach().float().cpu()
                )
                mem_pairs.append((before, mem_own, mem_other, nxt_words))
            deferred_first.clear()

        bench = Bench(bench_name, max_answer=cfg.max_answer)
        rendered = [ask(tokenizer, bench, s, context) for s in samples]
        lcp = fwem.common_prefix(rendered)
        base_cache = memory.prefill_prefix(rendered[0][:lcp]) if lcp >= fwem.PREFIX_MIN else None

        for sample, prompt in zip(samples, rendered, strict=True):
            suffix = prompt[lcp:] if base_cache is not None else prompt
            trace = trace_answer(
                memory,
                tokenizer,
                suffix,
                ends,
                cfg.max_answer,
                store,
                policy,
                base_cache=base_cache,
                other_store=prev_store,
                record_states=True,
                record_memory=True,
            )
            all_traces.append(trace)
            if not fallback_example and trace.steps:
                fallback_example = _gate_example_rows(trace, sample.question)
            elif fallback_example and trace.steps and trace.events:
                if all(int(r["reads"]) == 0 for r in fallback_example):
                    fallback_example = _gate_example_rows(trace, sample.question)

            step_tokens = [s.token for s in trace.steps]
            for s in trace.steps:
                token_rows.append(
                    {
                        "document": sample.doc,
                        "step": s.step,
                        "token": s.token,
                        "category": s.category,
                        "entropy": f"{s.entropy:.6f}",
                        "gate": f"{s.gate:.6f}",
                        "read": int(s.reads > 0),
                    }
                )
                if s.hidden is not None:
                    probe_states.append(s.hidden)
                    probe_docs.append(sample.doc)
                    probe_entropies.append(s.entropy)
                    probe_cats.append(s.category)
                    probe_steps.append(s.step)

            for ev in trace.events:
                if ev.mem_own is None or ev.step >= len(step_tokens):
                    continue
                nxt_words = _extract_next_words(step_tokens[ev.step :], limit=NEXT_WORDS)
                if not nxt_words:
                    continue
                if ev.mem_other is not None:
                    mem_pairs.append((ev.before, ev.mem_own, ev.mem_other, nxt_words))
                elif ev.hidden is not None:
                    deferred_first.append((ev.before, ev.mem_own, ev.hidden, nxt_words))

        del base_cache
        prev_store = store

    if deferred_first:
        blank_store = memory.model.blank()
        for before, mem_own, h_cpu, nxt_words in deferred_first:
            mem_other = (
                memory.model.reader(h_cpu.to(memory.device), blank_store).detach().float().cpu()
            )
            mem_pairs.append((before, mem_own, mem_other, nxt_words))
        del blank_store
    del prev_store

    top_rows = _top_gate_rows(all_traces)
    probe_rows = gate_probe_rows(
        memory.model, probe_states, probe_docs, probe_entropies, probe_cats, probe_steps
    )
    mem_rows, hit_own, hit_other = _memory_token_rows(
        memory.model, tokenizer, mem_pairs, cfg.memory_reads, cfg.seed
    )
    return (
        token_rows,
        top_rows,
        probe_rows,
        mem_rows,
        fallback_example,
        fallback_norms,
        hit_own,
        hit_other,
    )


@torch.no_grad()
def run_write_clusters(
    cfg: AnalyzeConfig, memory: fwem.FWEMRunner, tokenizer: PreTrainedTokenizerBase
) -> tuple[np.ndarray | None, list[dict]]:
    """Computes per-neuron write update norm vectors across domains."""
    chunks = select_cluster_chunks(cfg, tokenizer)
    if not chunks:
        return None, []

    vecs: list[np.ndarray] = []
    labels: list[dict] = []
    for doc_id, kind, ids in chunks:
        store, _, norms = write_with_deltas(memory, ids, cfg.write, keep_deltas=False)
        del store
        if norms.shape[0] == 0:
            continue
        vecs.append(norms)
        for w_idx in range(norms.shape[0]):
            labels.append({"document": doc_id, "write": w_idx, "kind": kind})

    if not vecs:
        return None, []
    return np.concatenate(vecs, axis=0).astype(np.float32), labels


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Computes average ranks (matching `scipy.stats.rankdata` / `pandas.Series.rank`)."""
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    i = 0
    while i < len(sorted_vals):
        j = i + 1
        while j < len(sorted_vals) and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg = 0.5 * (i + j - 1)
        ranks[order[i:j]] = avg
        i = j
    return ranks


def _spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Computes exact tie-aware Spearman rank correlation without `scipy`."""
    if len(xs) < 2:
        return 0.0
    ra = _average_ranks(np.asarray(xs, dtype=np.float64))
    rb = _average_ranks(np.asarray(ys, dtype=np.float64))
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    if denom <= 1e-12:
        return 0.0
    return float((ra * rb).sum() / denom)


@torch.no_grad()
def run(
    cfg: AnalyzeConfig,
    tokenizer: PreTrainedTokenizerBase,
    memory: fwem.FWEMRunner,
    *,
    delta_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, float | int]:
    """Runs mechanistic analyses and writes outputs atomically to `<cfg.out>/analysis/`."""
    started = time.perf_counter()
    out_dir = cfg.out / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    harness = cfg.harness()
    ends = tuple(encode(tokenizer, end)[0] for end in ENDS)

    attr_rows, fact_rows, example_rows, neuron_norms, median_fact_share = run_attribution(
        cfg, harness, memory, tokenizer, ends, delta_dtype=delta_dtype
    )
    (
        token_rows,
        top_rows,
        probe_rows,
        mem_rows,
        fallback_example,
        fallback_norms,
        hit_own,
        hit_other,
    ) = run_gate_and_memory(cfg, harness, memory, tokenizer, ends)
    vocab_rows = gate_vocab_rows(memory.model, tokenizer, cfg.vocab_top)
    cluster_vecs, cluster_labels = run_write_clusters(cfg, memory, tokenizer)

    if not example_rows:
        example_rows = fallback_example
    if neuron_norms is None:
        neuron_norms = fallback_norms
    if neuron_norms is None and cluster_vecs is not None and cluster_labels:
        first_doc = cluster_labels[0]["document"]
        mask = [row["document"] == first_doc for row in cluster_labels]
        neuron_norms = cluster_vecs[mask]

    write_csv_atomic(out_dir / "attribution.csv", ATTRIBUTION_FIELDS, attr_rows)
    write_csv_atomic(out_dir / "attribution_facts.csv", FACTS_FIELDS, fact_rows)
    write_csv_atomic(out_dir / "gate_example.csv", GATE_EXAMPLE_FIELDS, example_rows)
    write_csv_atomic(out_dir / "gate_tokens.csv", GATE_TOKENS_FIELDS, token_rows)
    write_csv_atomic(out_dir / "gate_top.csv", GATE_TOP_FIELDS, top_rows)
    write_csv_atomic(out_dir / "gate_vocab.csv", GATE_VOCAB_FIELDS, vocab_rows)
    write_csv_atomic(out_dir / "gate_probes.csv", GATE_PROBES_FIELDS, probe_rows)
    write_csv_atomic(out_dir / "memory_tokens.csv", MEMORY_TOKENS_FIELDS, mem_rows)
    write_csv_atomic(out_dir / "write_labels.csv", WRITE_LABELS_FIELDS, cluster_labels)
    if neuron_norms is not None and neuron_norms.shape[0] > 0:
        write_npy_atomic(out_dir / "write_neurons.npy", neuron_norms)
    if cluster_vecs is not None and cluster_vecs.shape[0] > 0:
        write_npy_atomic(out_dir / "write_vectors.npy", cluster_vecs)

    rho = _spearman_rho(
        [float(r["entropy"]) for r in token_rows],
        [float(r["gate"]) for r in token_rows],
    )
    summary: dict[str, float | int] = {
        "attribution_examples": len(fact_rows),
        "attribution_median_fact_share": round(median_fact_share, 6),
        "gate_example_tokens": len(example_rows),
        "gate_tokens": len(token_rows),
        "gate_spearman_rho": round(rho, 6),
        "gate_top_rows": len(top_rows),
        "gate_vocab_rows": len(vocab_rows),
        "gate_probes": len(probe_rows),
        "memory_pairs": len(mem_rows) // 2,
        "memory_hit_own": round(hit_own, 6),
        "memory_hit_other": round(hit_other, 6),
        "write_neurons_writes": int(neuron_norms.shape[0]) if neuron_norms is not None else 0,
        "write_clusters_n": len(cluster_labels),
        "seconds": round(time.perf_counter() - started, 2),
    }
    print(json.dumps({"analysis": str(out_dir)} | summary), flush=True)
    return summary


def main(cfg: AnalyzeConfig | None = None) -> None:
    """Loads the FWEM checkpoint and runs all mechanistic and interpretability analyses."""
    cfg = cfg or AnalyzeConfig()
    tokenizer, memory = fwem.load(cfg.harness(), cfg.model, cfg.revision)
    run(cfg, tokenizer, memory)


if __name__ == "__main__":
    main()
