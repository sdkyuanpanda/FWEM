"""Unit tests for fwem.eval.rivals.cost."""

import json
from pathlib import Path

from fwem.eval.rivals import cost


class _StubTokenizer:
    """Word-level stub tokenizer for CPU testing."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [i + 1 for i, _ in enumerate(text.split())]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return " ".join(f"w{i}" for i in ids)


def test_make_text_exact_length() -> None:
    tok = _StubTokenizer()
    text = cost.make_text(tok, 137)
    assert len(tok.encode(text)) == 137


def test_save_and_resume_rows(tmp_path: Path) -> None:
    path = tmp_path / "rivals_cost.csv"
    rows = [
        cost.make_row("deltamem", 6144, "doc", 11.2, 0.25, 0.05, 19.5, "ok"),
        cost.oom_row("d2l", 1048576, "doc", RuntimeError("oom")),
    ]
    cost.save_rows(path, cost.COLUMNS, rows)
    loaded = cost.load_rows(path)
    assert len(loaded) == 2
    assert cost.done_keys(loaded) == {("deltamem", 6144), ("d2l", 1048576)}
    assert loaded[0]["total_prefill_s"] == "0.3"
    assert "out of memory" in loaded[1]["notes"]


def test_decode_split_separates_prefill_and_decode() -> None:
    calls: list[int] = []

    def fake_generate(n_new: int) -> int:
        calls.append(n_new)
        return n_new

    prefill_s, decode_ms, measured = cost._decode_split(fake_generate, "cpu", steps=64)
    assert calls == [1, 65]
    assert measured == 64
    assert prefill_s >= 0.0
    assert decode_ms >= 0.0


def test_summarize_observed_writes_dedups_per_doc(tmp_path: Path) -> None:
    q_dir = tmp_path / "quality"
    q_dir.mkdir()
    lines = [
        {"id": "q1", "doc": "d1", "write_seconds": 1.0, "chunks": 1},
        {"id": "q2", "doc": "d1", "write_seconds": 1.0, "chunks": 1},
        {"id": "q3", "doc": "d2", "write_seconds": 3.0, "chunks": 1},
    ]
    (q_dir / "d2l.0.jsonl").write_text("\n".join(json.dumps(x) for x in lines[:2]) + "\n")
    (q_dir / "d2l.1.jsonl").write_text(json.dumps(lines[2]) + "\n{truncated\n")

    rows = cost.summarize_observed_writes(tmp_path)
    assert len(rows) == 1
    assert rows[0]["method"] == "d2l"
    assert rows[0]["bench"] == "quality"
    assert rows[0]["docs"] == 2
    assert rows[0]["mean_write_s"] == 2.0
    assert rows[0]["median_write_s"] == 2.0
    assert rows[0]["mean_tokens"] == 8192
