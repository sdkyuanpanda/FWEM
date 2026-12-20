"""Collects curated qualitative examples with exact interleaved memory-token read positions."""

from __future__ import annotations

import csv
import dataclasses
import gc
import io
import json
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from fwem.eval import benchmarks
from fwem.eval.config import Bench, HarnessConfig
from fwem.eval.sample import Sample

PINNED_IDS: dict[tuple[str, str], tuple[str, ...]] = {
    ("babilong", "fwem"): ("qa1-512k-002",),
    ("longhealth", "fwem"): ("patient_01_q10",),
    ("narrativeqa", "fwem"): ("0431126a12d83a266d88603f505ac4f1014bcb3d8cc02c10",),
}
SUMMARY_COLUMNS = (
    "category",
    "bench",
    "method",
    "id",
    "task",
    "bin",
    "context_tokens",
    "written_tokens",
    "writes",
    "reads",
    "reads_start",
    "reads_mid",
    "gate_start",
    "score",
    "trace_matches_eval",
    "question",
    "golds",
    "interleaved",
    "full_answer",
    "window_answer",
    "stream_answer",
    "notes_answer",
)
BASELINE_METHODS = ("full", "window", "stream", "notes", "nodoc", "fwem", "fwem_doc")
RIVAL_METHODS = ("deltamem", "d2l", "lclm", "am")


@dataclass
class Slot:
    """Selection quota for one qualitative example category."""

    category: str
    bench: str
    method: str
    count: int
    task: str = ""
    bin_len: int = 0


DEFAULT_SLOTS: tuple[Slot, ...] = (
    Slot("win", "babilong", "fwem", 4, task="qa1", bin_len=524288),
    Slot("win", "babilong", "fwem", 3, task="qa5", bin_len=524288),
    Slot("win", "longmemeval_m", "fwem", 5),
    Slot("win", "longmemeval_s", "fwem", 5),
    Slot("win", "longhealth", "fwem_doc", 3),
    Slot("win", "longhealth", "fwem", 3),
    Slot("win", "narrativeqa", "fwem", 4),
    Slot("win", "quality", "fwem_doc", 3),
    Slot("win", "qasper", "fwem_doc", 3),
    Slot("control_in_window", "babilong", "fwem", 2, task="qa1", bin_len=8192),
    Slot("failure", "babilong", "fwem", 2, task="qa1", bin_len=524288),
    Slot("failure", "longmemeval_m", "fwem", 2),
    Slot("failure", "longmemeval_s", "fwem", 2),
    Slot("failure", "longhealth", "fwem_doc", 1),
    Slot("failure", "narrativeqa", "fwem", 1),
    Slot("failure", "quality", "fwem_doc", 1),
    Slot("failure", "qasper", "fwem_doc", 1),
    Slot("boundary_ruler", "ruler", "fwem", 2, bin_len=524288),
)


@dataclass
class TraceConfig:
    """Configuration for qualitative read-position tracing."""

    plan: str = "baselines"
    rivals_plan: str = "rivals"
    out_subdir: str = "qualitative_traces"
    slots: tuple[Slot, ...] = field(default_factory=lambda: DEFAULT_SLOTS)

    def harness(self) -> HarnessConfig:
        """Returns the `HarnessConfig` targeting `self.plan`."""
        return HarnessConfig(plan=self.plan)


def format_interleaved(
    steps: list[dict], eos_reads: int = 0
) -> tuple[str, list[list[object]], int, int]:
    """Builds the exact `[m_a..m_b]` interleaved answer string and step table."""
    pieces: list[str] = []
    step_rows: list[list[object]] = []
    cursor = 0
    reads_start = 0
    for idx, st in enumerate(steps):
        n_read = int(st["reads"])
        if idx == 0:
            reads_start = n_read
        chip = ""
        if n_read > 0:
            first = cursor + 1
            last = cursor + n_read
            chip = f"m_{first}" if first == last else f"m_{first}..m_{last}"
            pieces.append(f"[{chip}]")
            cursor = last
        tok_text = str(st["token"])
        pieces.append(tok_text)
        step_rows.append(
            [
                int(st["step"]),
                n_read,
                chip,
                round(float(st["gate"]), 4),
                round(float(st["entropy"]), 4),
                tok_text,
            ]
        )
    if eos_reads > 0:
        first = cursor + 1
        last = cursor + eos_reads
        chip = f"m_{first}" if first == last else f"m_{first}..m_{last}"
        pieces.append(f"[{chip}]")
        cursor = last
    return "".join(pieces), step_rows, cursor, reads_start


def load_plan_rows(
    plan_dir: Path, bench: str, methods: tuple[str, ...]
) -> dict[str, dict[str, dict]]:
    """Loads deduplicated result rows per `(sample_id -> method -> row)` for one benchmark."""
    folder = plan_dir / bench
    if not folder.is_dir():
        return {}
    by_id: dict[str, dict[str, dict]] = defaultdict(dict)
    for method in methods:
        files = sorted(
            p
            for p in folder.iterdir()
            if p.is_file()
            and (
                p.name == f"{method}.jsonl"
                or (
                    p.name.startswith(f"{method}.")
                    and p.name.endswith(".jsonl")
                    and p.name[len(method) + 1 : -6].isdigit()
                )
            )
        )
        files.sort(key=lambda p: (len(p.name.split(".")) > 2, p.name))
        for path in files:
            with path.open() as f:
                for raw in f:
                    text = raw.strip()
                    if not text:
                        continue
                    try:
                        row = json.loads(text)
                    except json.JSONDecodeError:
                        continue
                    sid = str(row.get("id", ""))
                    if not sid:
                        continue
                    prev = by_id[sid].get(method)
                    if (
                        prev is not None
                        and prev.get("score") is not None
                        and row.get("score") is None
                    ):
                        continue
                    by_id[sid][method] = row
    return by_id


def _score(row: dict | None) -> float | None:
    if row is None or row.get("score") is None:
        return None
    return float(row["score"])


def _select_for_slot(
    slot: Slot,
    by_id: dict[str, dict[str, dict]],
    rivals_by_id: dict[str, dict[str, dict]],
    already_picked: set[tuple[str, str, str]],
) -> list[tuple[str, dict[str, dict]]]:
    """Ranks and selects up to `slot.count` sample IDs matching `slot`."""
    pinned = PINNED_IDS.get((slot.bench, slot.method), ())
    candidates: list[tuple[tuple, str, dict[str, dict]]] = []

    for sid, methods in by_id.items():
        if (slot.bench, slot.method, sid) in already_picked:
            continue
        row = methods.get(slot.method)
        sc = _score(row)
        if row is None or sc is None:
            continue
        if slot.task and str(row.get("task", "")) != slot.task:
            continue
        if slot.bin_len and int(row.get("bin") or 0) != slot.bin_len:
            continue

        reads = int(row.get("reads") or 0)
        reads_start = int(row.get("reads_start") or 0)
        reads_mid = max(reads - reads_start, 0)
        ans_len = len(str(row.get("answer", "")))
        s_win = _score(methods.get("window"))
        s_str = _score(methods.get("stream"))
        s_not = _score(methods.get("notes"))
        s_nod = _score(methods.get("nodoc"))
        s_ful = _score(methods.get("full"))
        r_row = rivals_by_id.get(sid, {})
        s_dm = _score(r_row.get("deltamem"))
        s_d2l = _score(r_row.get("d2l"))

        is_pinned = sid in pinned and slot.category == "win"

        if slot.category == "control_in_window":
            if sc < 0.99 or reads != 0:
                continue
            rank = (0 if s_win == 1.0 else 1, ans_len, sid)
        elif slot.category == "boundary_ruler":
            if sc > 0.01 or reads <= 0:
                continue
            rank = (0 if s_ful == 1.0 else 1, -reads, sid)
        elif slot.category == "failure":
            if slot.bench in ("narrativeqa", "qasper"):
                if sc >= 0.15 or reads <= 0:
                    continue
            else:
                if sc > 0.01 or reads <= 0:
                    continue
            want_verbose = slot.bench == "qasper"
            want_short = slot.bench == "quality"
            rank = (
                0 if (s_ful is not None and s_ful >= 0.5) else 1,
                0
                if (want_verbose and ans_len > 150)
                else (0 if (want_short and reads <= 4) else 1),
                0 if reads_mid > 0 else 1,
                -reads if want_verbose else abs(reads - 6),
                sid,
            )
        else:
            is_f1 = slot.bench in ("narrativeqa", "qasper")
            min_sc = 0.35 if is_f1 else 0.99
            if not is_pinned and (sc < min_sc or reads <= 0):
                continue
            beat_win = s_win is None or sc > s_win + 0.05
            beat_str = s_str is None or sc > s_str + 0.05
            beat_nod = s_nod is None or sc > s_nod + 0.05
            beat_not = s_not is None or sc > s_not + 0.05
            beat_ful = s_ful is not None and sc > s_ful + 0.05
            beat_rivals = (s_dm is not None and sc > s_dm + 0.05) or (
                s_d2l is not None and sc > s_d2l + 0.05
            )
            concise = 0 if 1 <= ans_len <= 320 else 1
            rank = (
                0 if is_pinned else 1,
                0 if (beat_win and beat_str and beat_nod) else 1,
                0 if beat_not else 1,
                0 if beat_ful else 1,
                0 if beat_rivals else 1,
                0 if reads_mid > 0 else 1,
                concise,
                -sc,
                abs(reads - 10),
                sid,
            )
        candidates.append((rank, sid, methods))

    candidates.sort(key=lambda item: item[0])
    chosen: list[tuple[str, dict[str, dict]]] = []
    used_docs: set[str] = set()
    for _, sid, methods in candidates:
        doc = str(methods[slot.method].get("doc", sid))
        if doc in used_docs:
            continue
        used_docs.add(doc)
        chosen.append((sid, methods))
        if len(chosen) >= slot.count:
            break
    if len(chosen) < slot.count:
        chosen_ids = {sid for sid, _ in chosen}
        for _, sid, methods in candidates:
            if sid in chosen_ids:
                continue
            chosen.append((sid, methods))
            chosen_ids.add(sid)
            if len(chosen) >= slot.count:
                break
    return chosen


def select_examples(
    cfg: TraceConfig, baselines_dir: Path, rivals_dir: Path
) -> list[tuple[Slot, str, dict[str, dict], dict[str, dict]]]:
    """Selects all qualitative examples across `cfg.slots` from completed eval logs."""
    cache_base: dict[str, dict[str, dict[str, dict]]] = {}
    cache_rival: dict[str, dict[str, dict[str, dict]]] = {}
    picked: set[tuple[str, str, str]] = set()
    plan: list[tuple[Slot, str, dict[str, dict], dict[str, dict]]] = []

    for slot in cfg.slots:
        if slot.bench not in cache_base:
            cache_base[slot.bench] = load_plan_rows(baselines_dir, slot.bench, BASELINE_METHODS)
            cache_rival[slot.bench] = load_plan_rows(rivals_dir, slot.bench, RIVAL_METHODS)
        chosen = _select_for_slot(slot, cache_base[slot.bench], cache_rival[slot.bench], picked)
        for sid, base_methods in chosen:
            picked.add((slot.bench, slot.method, sid))
            plan.append((slot, sid, base_methods, cache_rival[slot.bench].get(sid, {})))
    return plan


def load_done_traces(path: Path) -> dict[tuple[str, str, str], dict]:
    """Reads already-traced records from `traces.jsonl` keyed by `(bench, method, id)`."""
    done: dict[tuple[str, str, str], dict] = {}
    if not path.exists():
        return done
    with path.open() as f:
        for raw in f:
            text = raw.strip()
            if not text:
                continue
            try:
                rec = json.loads(text)
            except json.JSONDecodeError:
                continue
            key = (str(rec.get("bench", "")), str(rec.get("method", "")), str(rec.get("id", "")))
            if all(key):
                done[key] = rec
    return done


def write_summary_csv(path: Path, records: list[dict]) -> None:
    """Atomically writes compact `summary.csv` from full trace records."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, SUMMARY_COLUMNS, restval="")
    writer.writeheader()
    for r in records:
        bases = r.get("baselines", {})
        writer.writerow(
            {
                "category": r.get("category", ""),
                "bench": r.get("bench", ""),
                "method": r.get("method", ""),
                "id": r.get("id", ""),
                "task": r.get("task", ""),
                "bin": r.get("bin", ""),
                "context_tokens": r.get("context_tokens", ""),
                "written_tokens": r.get("written_tokens", ""),
                "writes": r.get("writes", ""),
                "reads": r.get("reads", ""),
                "reads_start": r.get("reads_start", ""),
                "reads_mid": r.get("reads_mid", ""),
                "gate_start": r.get("gate_start", ""),
                "score": r.get("score", ""),
                "trace_matches_eval": r.get("trace_matches_eval", ""),
                "question": r.get("question", ""),
                "golds": " | ".join(str(g) for g in r.get("golds", [])),
                "interleaved": r.get("interleaved", ""),
                "full_answer": bases.get("full", {}).get("answer", ""),
                "window_answer": bases.get("window", {}).get("answer", ""),
                "stream_answer": bases.get("stream", {}).get("answer", ""),
                "notes_answer": bases.get("notes", {}).get("answer", ""),
            }
        )
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(buf.getvalue())
    os.replace(tmp, path)


def _find_evidence_snippet(sample: Sample) -> str:
    """Finds a short verbatim context snippet containing the gold answer when unambiguous."""
    ctx = sample.context
    if not ctx or not sample.golds:
        return ""
    gold = next((g.strip() for g in sample.golds if len(g.strip()) >= 3), "")
    if not gold:
        return ""
    pos = ctx.lower().rfind(gold.lower())
    if pos < 0:
        return ""
    lo = max(0, pos - 90)
    hi = min(len(ctx), pos + len(gold) + 90)
    return ctx[lo:hi].replace("\n", " ").strip()


def run(cfg: TraceConfig | None = None) -> list[dict]:
    """Selects curated examples and traces exact memory-token read positions."""
    import torch

    from fwem.eval import analyze, fwem
    from fwem.eval.baselines import ask, encode
    from fwem.format import ENDS

    started = time.perf_counter()
    cfg = cfg or TraceConfig()
    harness = cfg.harness()
    out_dir = harness.out / cfg.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "traces.jsonl"
    csv_path = out_dir / "summary.csv"

    baselines_dir = harness.out / cfg.plan
    rivals_dir = harness.out / cfg.rivals_plan
    selected = select_examples(cfg, baselines_dir, rivals_dir)
    print(
        json.dumps({"selected": len(selected), "out_dir": str(out_dir)}),
        flush=True,
    )

    done = load_done_traces(jsonl_path)
    pending = [item for item in selected if (item[0].bench, item[0].method, item[1]) not in done]

    if pending:
        benches_by_name: dict[str, Bench] = {b.name: b for b in harness.benches}
        samples_by_key: dict[tuple[str, str], Sample] = {}
        needed_benches = {item[0].bench for item in pending}
        needed_ids = {(item[0].bench, item[1]) for item in pending}
        for bname in sorted(needed_benches):
            bench = benches_by_name[bname]
            for sample in benchmarks.load(bench, harness):
                key = (bname, str(sample.id))
                if key in needed_ids:
                    samples_by_key[key] = sample

        tokenizer, memory = fwem.load(harness, harness.model, harness.revision)
        ends = tuple(encode(tokenizer, end)[0] for end in ENDS)

        groups: dict[tuple[str, str, str], list[tuple[Slot, str, dict, dict, Sample]]] = (
            defaultdict(list)
        )
        for slot, sid, base_methods, rival_methods in pending:
            sample = samples_by_key.get((slot.bench, sid))
            if sample is None:
                continue
            setting = fwem.POLICIES[slot.method].setting
            groups[(slot.bench, setting, sample.doc)].append(
                (slot, sid, base_methods, rival_methods, sample)
            )

        for (bname, setting, doc_id), items in groups.items():
            bench = benches_by_name[bname]
            first_sample = items[0][4]
            write_policy = fwem.Policy(setting)
            ids, context = fwem.inputs(harness, tokenizer, write_policy, first_sample)
            t_w0 = time.perf_counter()
            store, writes = memory.write(ids, harness.write)
            write_s = round(time.perf_counter() - t_w0, 3)
            ctx_tokens = first_sample.length or (
                len(ids) + (0 if not context else len(encode(tokenizer, context)))
            )

            for slot, sid, base_methods, rival_methods, sample in items:
                policy = fwem.POLICIES[slot.method]
                prompt_ids = ask(tokenizer, bench, sample, context)
                limit = harness.answer_of(bench)
                trace = analyze.trace_answer(
                    memory=memory,
                    tokenizer=tokenizer,
                    prompt=prompt_ids,
                    ends=ends,
                    limit=limit,
                    store=store,
                    policy=policy,
                )
                step_dicts = [dataclasses.asdict(st) for st in trace.steps]
                eos_reads = sum(1 for ev in trace.events if ev.token == "<eos>")
                interleaved, step_rows, total_reads, reads_start = format_interleaved(
                    step_dicts, eos_reads=eos_reads
                )
                gate_start = (
                    round(float(trace.steps[0].gate), 4)
                    if trace.steps
                    else round(float(base_methods[slot.method].get("gate_start") or 0.0), 4)
                )
                eval_row = base_methods[slot.method]
                eval_ans = str(eval_row.get("answer", ""))
                all_methods: dict[str, dict[str, object]] = {}
                for mname, mrow in (base_methods | rival_methods).items():
                    all_methods[mname] = {
                        "answer": str(mrow.get("answer", "")),
                        "score": _score(mrow),
                        "reads": mrow.get("reads"),
                    }
                record = {
                    "category": slot.category,
                    "bench": bname,
                    "method": slot.method,
                    "setting": setting,
                    "id": sid,
                    "doc": doc_id,
                    "task": sample.task,
                    "bin": int(sample.meta.get("bin", 0)),
                    "context_tokens": ctx_tokens,
                    "written_tokens": len(ids),
                    "writes": writes,
                    "write_seconds": write_s,
                    "question": sample.question,
                    "options": sample.options,
                    "golds": sample.golds,
                    "evidence_snippet": _find_evidence_snippet(sample),
                    "answer": trace.text,
                    "eval_answer": eval_ans,
                    "trace_matches_eval": trace.text.strip() == eval_ans.strip(),
                    "score": _score(eval_row),
                    "interleaved": interleaved,
                    "reads": total_reads,
                    "reads_start": reads_start,
                    "reads_mid": max(total_reads - reads_start, 0),
                    "eos_reads": eos_reads,
                    "gate_start": gate_start,
                    "answer_tokens": len(trace.out),
                    "steps": step_rows,
                    "baselines": all_methods,
                }
                with jsonl_path.open("a") as f:
                    f.write(json.dumps(record) + "\n")
                done[(bname, slot.method, sid)] = record
                print(
                    json.dumps(
                        {
                            "traced": f"{bname}/{slot.method}/{sid}",
                            "category": slot.category,
                            "reads": total_reads,
                            "reads_mid": record["reads_mid"],
                            "match": record["trace_matches_eval"],
                            "interleaved": interleaved[:140],
                        }
                    ),
                    flush=True,
                )

            del store
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    ordered = [
        done[(slot.bench, slot.method, sid)]
        for slot, sid, _, _ in selected
        if (slot.bench, slot.method, sid) in done
    ]
    write_summary_csv(csv_path, ordered)
    elapsed = time.perf_counter() - started
    print(json.dumps({"done": len(ordered), "seconds": round(elapsed, 2)}), flush=True)
    return ordered


def main(cfg: TraceConfig | None = None) -> None:
    """Entry point: runs qualitative read-position tracing."""
    run(cfg)


if __name__ == "__main__":
    main()
