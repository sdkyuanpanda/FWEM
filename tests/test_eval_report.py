import pytest

from fwem.eval.config import HarnessConfig
from fwem.eval.report import (
    FIELDS,
    examples,
    main,
    method_of,
    read_rows,
    summarize,
    write_summary,
)
from fwem.eval.sample import append_rows


def test_method_of_shards(tmp_path):
    assert method_of(tmp_path / "full.jsonl") == "full"
    assert method_of(tmp_path / "full.3.jsonl") == "full"


def test_summary_merges_shards_and_counts_waiting_yarn_and_capped(tmp_path):
    root = tmp_path / "scan" / "babilong"
    rows = [{"id": str(i), "task": "qa1", "bin": 32768, "score": float(i % 2)} for i in range(10)]
    # YaRN rows of both factors, and three answers that stopped at their budget.
    rows[0] |= {"engine": "yarn", "factor": 2.0}
    rows[1] |= {"engine": "yarn", "factor": 4.0}
    for row in rows[:3]:
        row["capped"] = True
    rows[3]["capped"] = False
    append_rows(root / "full.0.jsonl", rows[:5])
    append_rows(root / "full.1.jsonl", rows[5:])
    append_rows(root / "window.jsonl", [{"id": "0", "task": "qa1", "bin": 32768}])

    found = summarize(tmp_path / "scan")

    full, window = found
    assert (full["method"], full["n"], full["score"]) == ("full", 10, 0.5)
    assert full["low"] <= 0.5 <= full["high"]
    assert (full["yarn"], full["capped"], full["distance"]) == (2, 3, 0)
    assert (window["method"], window["n"], window["waiting"], window["score"]) == (
        "window",
        0,
        1,
        None,
    )
    assert window["capped"] == 0


def test_summary_has_a_row_for_each_distance(tmp_path):
    root = tmp_path / "distance" / "ruler_distance"
    rows = []
    for n, distance in enumerate((4096, 4096, 8192)):
        row = {"id": str(n), "task": "niah_single_2", "bin": 524288, "distance": distance}
        rows.append(row | {"score": float(distance == 4096)})
    append_rows(root / "full.jsonl", rows)
    found = summarize(tmp_path / "distance")
    assert [(r["distance"], r["n"], r["score"]) for r in found] == [(4096, 2, 1.0), (8192, 1, 0.0)]


def test_a_line_that_a_stop_cut_off_is_not_a_row(tmp_path):
    path = tmp_path / "front" / "babilong" / "full.jsonl"
    append_rows(path, [{"id": "0", "score": 1.0}, {"id": "1", "score": 0.0}])
    text = path.read_text()
    path.write_text(text[:-5])
    assert read_rows(path) == [{"id": "0", "score": 1.0}]
    assert [row["n"] for row in summarize(tmp_path / "front")] == [1]
    # The report does not change the file.
    assert path.read_text() == text[:-5]


def test_main_writes_csv(tmp_path):
    root = tmp_path / "front" / "babilong"
    append_rows(root / "full.jsonl", [{"id": "0", "task": "qa1", "bin": 8192, "score": 1.0}])

    main(HarnessConfig(plan="front", out=tmp_path))

    lines = (tmp_path / "front" / "summary.csv").read_text().splitlines()
    assert lines[0] == ",".join(FIELDS)
    assert lines[0].startswith("bench,task,bin,distance,method,score,low,high,n,waiting,yarn,")
    assert lines[1].startswith("babilong,qa1,8192,0,full,1.0")


@pytest.fixture
def test_report_read_stats_and_backward_compat(tmp_path):
    root = tmp_path / "ablate" / "longhealth"
    append_rows(
        root / "fwem.0.jsonl",
        [
            {
                "id": "0",
                "score": 1.0,
                "reads": 10,
                "reads_start": 4,
                "answer_tokens": 50,
                "gate_start": 0.8,
            },
            {
                "id": "1",
                "score": 0.0,
                "reads": 20,
                "reads_start": 6,
                "answer_tokens": 100,
                "gate_start": 0.6,
            },
        ],
    )
    append_rows(
        root / "fwem_noread.jsonl",
        [{"id": "0", "score": 0.0, "reads": 0, "reads_start": 0, "answer_tokens": 0}],
    )
    append_rows(
        root / "fwem_tok.jsonl",
        [{"id": "0", "score": 1.0, "reads": 10, "read_tokens": 3, "answer_tokens": 10}],
    )
    append_rows(root / "full.jsonl", [{"id": "0", "score": 1.0}])

    by_method = {row["method"]: row for row in summarize(tmp_path / "ablate")}
    fwem = by_method["fwem"]
    assert fwem["reads"] == pytest.approx(15.0)
    assert fwem["reads_start"] == pytest.approx(5.0)
    assert fwem["answer_tokens"] == pytest.approx(75.0)
    assert fwem["read_rate"] == pytest.approx(30.0 / 150.0)
    assert fwem["gate_start"] == pytest.approx(0.7)

    assert by_method["fwem_noread"]["read_rate"] == 0.0
    # Prefers distinct `read_tokens` over total `reads` when present.
    assert by_method["fwem_tok"]["read_rate"] == pytest.approx(0.3)

    full = by_method["full"]
    for key in ("reads", "reads_start", "answer_tokens", "read_rate", "gate_start"):
        assert full[key] is None

    out_csv = tmp_path / "ablate" / "summary.csv"
    write_summary(out_csv, list(by_method.values()))
    assert out_csv.is_file()


def test_report_examples_prefers_longest_distance(tmp_path):
    dist_root = tmp_path / "distance" / "ruler_distance"
    full_rows = [
        {"id": f"s{i}", "bin": 524288, "distance": 4096, "question": f"near{i}", "score": 1.0}
        for i in range(6)
    ] + [
        {"id": f"f{i}", "bin": 524288, "distance": 524288, "question": f"far{i}", "score": 0.0}
        for i in range(6)
    ]
    append_rows(dist_root / "full.0.jsonl", full_rows[::2])
    append_rows(dist_root / "full.1.jsonl", full_rows[1::2])
    append_rows(dist_root / "fwem.jsonl", list(reversed(full_rows)))

    picked = examples(tmp_path / "distance")
    full_ids = [r["id"] for r in picked if r["method"] == "full"]
    fwem_ids = [r["id"] for r in picked if r["method"] == "fwem"]
    assert full_ids == fwem_ids == ["f0", "f1", "f2", "f3", "f4"]


def test_summary_and_examples_deduplicate_unsharded_and_sharded_rows(tmp_path):
    root = tmp_path / "baselines" / "longhealth"
    # Stale unsharded file has all 3 ids; sharded files override scored ids without doubling n.
    append_rows(
        root / "full.jsonl",
        [
            {"id": "s0", "score": 0.0, "answer": "old0"},
            {"id": "s1", "score": 1.0, "answer": "old1"},
            {"id": "s2", "score": 1.0, "answer": "only_unsharded"},
        ],
    )
    append_rows(root / "full.0.jsonl", [{"id": "s0", "score": 1.0, "answer": "new0"}])
    # Unscored sharded duplicate must not clobber an already-scored unsharded row.
    append_rows(root / "full.1.jsonl", [{"id": "s1", "answer": "waiting1"}])

    (row,) = summarize(tmp_path / "baselines")
    assert (row["n"], row["waiting"], row["score"]) == (3, 0, 1.0)
    shown = {r["id"]: r["answer"] for r in examples(tmp_path / "baselines")}
    assert shown == {"s0": "new0", "s1": "old1", "s2": "only_unsharded"}


def test_write_summary_is_atomic_and_cleans_tmp_on_error(tmp_path, monkeypatch):
    import csv as csv_mod

    out = tmp_path / "plan" / "summary.csv"
    row1 = {f: "" for f in FIELDS} | {"bench": "longhealth", "method": "fwem", "n": 10}
    write_summary(out, [row1])
    initial = out.read_text()
    assert "longhealth" in initial
    assert list(out.parent.glob("*.tmp")) == []

    # Simulate a mid-write crash: existing summary.csv stays intact and no .tmp file lingers.
    def boom(self, rows):
        raise RuntimeError("disk full")

    monkeypatch.setattr(csv_mod.DictWriter, "writerows", boom)
    row2 = {f: "" for f in FIELDS} | {"bench": "ruler", "method": "fwem", "n": 5}
    with pytest.raises(RuntimeError, match="disk full"):
        write_summary(out, [row2])
    assert out.read_text() == initial
    assert list(out.parent.glob("*.tmp")) == []


def test_read_rows_handles_torn_utf8_malformed_lines_and_missing_files(tmp_path):
    missing = tmp_path / "missing.jsonl"
    assert read_rows(missing) == []

    no_nl = tmp_path / "no_newline.jsonl"
    no_nl.write_bytes(b'{"id": "0", "score": 1.0}')
    assert read_rows(no_nl) == []

    path = tmp_path / "corrupt.jsonl"
    raw = (
        b'{"id": "0", "score": 1.0}\n'
        b"\n"
        b"{not json\n"
        b"[1, 2, 3]\n"
        b"\xff\xfe bad utf8\n"
        b'{"id": "1", "score": 0.5}\n'
        b'{"id": "2", "answer": "torn \xe2\x80'
    )
    path.write_bytes(raw)
    assert read_rows(path) == [{"id": "0", "score": 1.0}, {"id": "1", "score": 0.5}]
    assert path.read_bytes() == raw
