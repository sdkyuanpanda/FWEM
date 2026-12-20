"""The scores of a plan as a table: `python -m fwem.eval.report`."""

import csv
import json
import os
import random
from collections import defaultdict
from pathlib import Path

from fwem.eval.config import HarnessConfig

FIELDS = (
    "bench",
    "task",
    "bin",
    "distance",
    "method",
    "score",
    "low",
    "high",
    "n",
    "waiting",
    "yarn",
    "capped",
    "reads",
    "reads_start",
    "answer_tokens",
    "read_rate",
    "gate_start",
)
KEY = 5
RESAMPLES = 1000
EXAMPLES = 5
EXAMPLE_FIELDS = (
    "bench",
    "method",
    "id",
    "task",
    "bin",
    "distance",
    "question",
    "golds",
    "answer",
    "score",
)


def method_of(path: Path) -> str:
    """Returns the method of a result file: `full.jsonl` and `full.3.jsonl` are of `full`."""
    return path.name.split(".")[0]


def _is_sharded(path: Path) -> bool:
    """Returns True for sharded files like `full.0.jsonl` (vs unsharded `full.jsonl`)."""
    return len(path.name.split(".")) > 2


def _group_rows(root: Path) -> dict[tuple[str, str], list[dict]]:
    """Loads rows per `(bench, method)` with duplicate sample ids deduplicated."""
    by_files: dict[tuple[str, str], list[Path]] = defaultdict(list)
    for path in sorted(root.glob("*/*.jsonl")):
        by_files[(path.parent.name, method_of(path))].append(path)
    out: dict[tuple[str, str], list[dict]] = {}
    for key, paths in sorted(by_files.items()):
        ordered_paths = sorted(paths, key=lambda p: (_is_sharded(p), p.name))
        by_id: dict[str, dict] = {}
        extra: list[dict] = []
        for path in ordered_paths:
            for row in read_rows(path):
                row_id = row.get("id")
                if row_id is None:
                    extra.append(row)
                    continue
                sid = str(row_id)
                prev = by_id.get(sid)
                if prev is None or row.get("score") is not None or prev.get("score") is None:
                    by_id[sid] = row
        out[key] = list(by_id.values()) + extra
    return out


def read_rows(path: Path) -> list[dict]:
    """Returns the rows of a result file without a last line that a stop cut off."""
    try:
        raw = path.read_bytes()
    except OSError:
        return []
    end = raw.rfind(b"\n") + 1
    if end <= 0:
        return []
    rows: list[dict] = []
    for raw_line in raw[:end].splitlines():
        if not raw_line.strip():
            continue
        try:
            row = json.loads(raw_line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def interval(scores: list[float], seed: int) -> tuple[float, float]:
    """Returns the 95% bootstrap interval of the mean of the scores (percentile method)."""
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(scores, k=len(scores))) / len(scores) for _ in range(RESAMPLES))
    return means[int(0.025 * RESAMPLES)], means[int(0.975 * RESAMPLES) - 1]


def _mean(rows: list[dict], key: str) -> float | None:
    values = [float(r[key]) for r in rows if r.get(key) is not None]
    return sum(values) / len(values) if values else None


def _read_rate(rows: list[dict]) -> float | None:
    pairs = [
        (float(r["read_tokens"]), float(r["answer_tokens"]))
        for r in rows
        if r.get("read_tokens") is not None and r.get("answer_tokens") is not None
    ]
    if not pairs:
        pairs = [
            (float(r["reads"]), float(r["answer_tokens"]))
            for r in rows
            if r.get("reads") is not None and r.get("answer_tokens") is not None
        ]
    if not pairs:
        return None
    total_reads = sum(r for r, _ in pairs)
    total_tokens = sum(t for _, t in pairs)
    if total_tokens > 0:
        return total_reads / total_tokens
    return 0.0 if total_reads == 0 else None


def summarize(root: Path, seed: int = 0) -> list[dict]:
    """Returns one summary row for each benchmark, task, nominal length, distance, and method."""
    groups = defaultdict(list)
    for (bench, method), loaded in _group_rows(root).items():
        for row in loaded:
            key = (bench, row.get("task", ""), row.get("bin", 0))
            key += (row.get("distance", 0), method)
            groups[key].append(row)
    rows = []
    for key, found in sorted(groups.items()):
        scores = [r["score"] for r in found if r.get("score") is not None]
        row = dict(zip(FIELDS[:KEY], key, strict=True))
        row |= {"n": len(scores), "waiting": len(found) - len(scores)}
        row["yarn"] = sum(r.get("engine") == "yarn" for r in found)
        row["capped"] = sum(bool(r.get("capped")) for r in found)
        row |= {
            "reads": _mean(found, "reads"),
            "reads_start": _mean(found, "reads_start"),
            "answer_tokens": _mean(found, "answer_tokens"),
            "read_rate": _read_rate(found),
            "gate_start": _mean(found, "gate_start"),
        }
        if scores:
            low, high = interval(scores, seed)
            row |= {"score": sum(scores) / len(scores), "low": low, "high": high}
        else:
            row |= {"score": None, "low": None, "high": None}
        rows.append(row)
    return rows


def write_summary(path: Path, rows: list[dict]) -> None:
    """Writes summary rows atomically to a CSV file with columns `FIELDS`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
            f.flush()
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def examples(root: Path) -> list[dict]:
    """Returns up to `EXAMPLES` rows per benchmark and method, sorted by longest bin/distance."""
    groups = _group_rows(root)
    out = []
    for (bench, method), found in sorted(groups.items()):
        ordered = sorted(
            found,
            key=lambda r: (
                -int(r.get("bin") or 0),
                -int(r.get("distance") or 0),
                str(r.get("id", "")),
            ),
        )
        for row in ordered[:EXAMPLES]:
            out.append(row | {"bench": bench, "method": method})
    return out


def main(cfg: HarnessConfig | None = None) -> None:
    """Writes and prints the summary table of `cfg.plan`."""
    cfg = cfg or HarnessConfig()
    root = cfg.out / cfg.plan
    root.mkdir(parents=True, exist_ok=True)
    rows = summarize(root, cfg.seed)
    write_summary(root / "summary.csv", rows)
    for row in rows:
        score = "--" if row["score"] is None else f"{100 * row['score']:.1f}"
        span = "" if row["low"] is None else f" [{100 * row['low']:.1f}, {100 * row['high']:.1f}]"
        extra = ""
        if row["reads"] is not None:
            extra += f" reads={row['reads']:.1f}"
        if row["read_rate"] is not None:
            extra += f" rate={100 * row['read_rate']:.1f}%"
        print(
            f"{row['bench']:14} {row['task']:16} {row['bin']:>8} {row['distance']:>7} "
            f"{row['method']:8} {score}{span}  n={row['n']} waiting={row['waiting']} "
            f"yarn={row['yarn']} capped={row['capped']}{extra}"
        )


if __name__ == "__main__":
    main()
