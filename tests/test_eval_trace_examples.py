"""Unit tests for fwem.eval.trace_examples."""

import json
from pathlib import Path

from fwem.eval import trace_examples as te


def test_format_interleaved_matches_chip_schema() -> None:
    steps = [
        {"step": 0, "reads": 4, "gate": 0.6109, "entropy": 0.4967, "token": "The"},
        {"step": 1, "reads": 0, "gate": 0.4101, "entropy": 5.9671, "token": " cat"},
        {"step": 2, "reads": 1, "gate": 0.5406, "entropy": 0.0568, "token": " sat"},
        {"step": 3, "reads": 3, "gate": 0.5272, "entropy": 6.2384, "token": "."},
    ]
    interleaved, rows, total, reads_start = te.format_interleaved(steps, eos_reads=2)
    assert interleaved == "[m_1..m_4]The cat[m_5] sat[m_6..m_8].[m_9..m_10]"
    assert total == 10
    assert reads_start == 4
    assert rows[0] == [0, 4, "m_1..m_4", 0.6109, 0.4967, "The"]
    assert rows[2][2] == "m_5"


def test_select_examples_prioritizes_wins_and_failures(tmp_path: Path) -> None:
    base = tmp_path / "baselines" / "babilong"
    rivals = tmp_path / "rivals" / "babilong"
    base.mkdir(parents=True)
    rivals.mkdir(parents=True)

    fwem_rows = [
        {
            "id": "qa1-512k-002",
            "doc": "d0",
            "task": "qa1",
            "bin": 524288,
            "score": 1.0,
            "reads": 11,
            "reads_start": 4,
            "answer": "kitchen",
        },
        {
            "id": "qa1-512k-005",
            "doc": "d1",
            "task": "qa1",
            "bin": 524288,
            "score": 1.0,
            "reads": 8,
            "reads_start": 3,
            "answer": "garden",
        },
        {
            "id": "qa1-512k-009",
            "doc": "d2",
            "task": "qa1",
            "bin": 524288,
            "score": 0.0,
            "reads": 9,
            "reads_start": 4,
            "answer": "hallway",
        },
        {
            "id": "qa1-8k-001",
            "doc": "d3",
            "task": "qa1",
            "bin": 8192,
            "score": 1.0,
            "reads": 0,
            "reads_start": 0,
            "answer": "office",
        },
    ]
    win_rows = [
        {"id": "qa1-512k-002", "score": 0.0, "answer": "unknown"},
        {"id": "qa1-512k-005", "score": 0.0, "answer": "unknown"},
        {"id": "qa1-512k-009", "score": 0.0, "answer": "unknown"},
        {"id": "qa1-8k-001", "score": 1.0, "answer": "office"},
    ]
    full_rows = [
        {"id": "qa1-512k-002", "score": 0.0, "answer": "hospital"},
        {"id": "qa1-512k-005", "score": 1.0, "answer": "garden"},
        {"id": "qa1-512k-009", "score": 1.0, "answer": "kitchen"},
        {"id": "qa1-8k-001", "score": 1.0, "answer": "office"},
    ]
    (base / "fwem.0.jsonl").write_text("\n".join(json.dumps(r) for r in fwem_rows) + "\n")
    (base / "window.jsonl").write_text("\n".join(json.dumps(r) for r in win_rows) + "\n")
    (base / "full.jsonl").write_text("\n".join(json.dumps(r) for r in full_rows) + "\n")

    cfg = te.TraceConfig(
        slots=(
            te.Slot("win", "babilong", "fwem", 2, task="qa1", bin_len=524288),
            te.Slot("control_in_window", "babilong", "fwem", 1, task="qa1", bin_len=8192),
            te.Slot("failure", "babilong", "fwem", 1, task="qa1", bin_len=524288),
        )
    )
    selected = te.select_examples(cfg, tmp_path / "baselines", tmp_path / "rivals")
    got = [(s.category, sid) for s, sid, _, _ in selected]
    assert got == [
        ("win", "qa1-512k-002"),
        ("win", "qa1-512k-005"),
        ("control_in_window", "qa1-8k-001"),
        ("failure", "qa1-512k-009"),
    ]


def test_load_done_traces_and_write_summary(tmp_path: Path) -> None:
    jsonl = tmp_path / "traces.jsonl"
    rec = {
        "category": "win",
        "bench": "babilong",
        "method": "fwem",
        "id": "qa1-512k-002",
        "task": "qa1",
        "bin": 524288,
        "context_tokens": 524000,
        "written_tokens": 516000,
        "writes": 126,
        "reads": 11,
        "reads_start": 4,
        "reads_mid": 7,
        "gate_start": 0.6109,
        "score": 1.0,
        "trace_matches_eval": True,
        "question": "Where is Mary?",
        "golds": ["kitchen"],
        "interleaved": "[m_1..m_4]kitchen",
        "baselines": {"full": {"answer": "hospital"}, "window": {"answer": "unknown"}},
    }
    jsonl.write_text(json.dumps(rec) + "\n{broken\n")
    done = te.load_done_traces(jsonl)
    assert ("babilong", "fwem", "qa1-512k-002") in done
    csv_path = tmp_path / "summary.csv"
    te.write_summary_csv(csv_path, [rec])
    text = csv_path.read_text()
    assert "[m_1..m_4]kitchen" in text
    assert "hospital" in text
