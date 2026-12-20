"""The rows of the harness: one sample of a benchmark, and the result of one method on it."""

import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Sample:
    """One question of a benchmark, with the long input that it is about."""

    bench: str
    id: str
    doc: str
    context: str
    question: str
    golds: list[str]
    options: list[str] = field(default_factory=list)
    task: str = ""
    length: int = 0
    meta: dict = field(default_factory=dict)


ROW_META = ("bin", "distance")


def row_fields(sample: Sample) -> dict:
    """Returns the fields of a sample in its result row of every method."""
    row = {"id": sample.id, "doc": sample.doc, "task": sample.task, "length": sample.length}
    row |= {key: sample.meta[key] for key in ROW_META if key in sample.meta}
    return row | {"question": sample.question, "golds": sample.golds}


def write_samples(path: Path, samples: Iterable[Sample]) -> int:
    """Writes samples to a JSONL file, one per line. Returns the number of samples."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w") as f:
        for sample in samples:
            f.write(json.dumps(asdict(sample)) + "\n")
            count += 1
    return count


def read_samples(path: Path) -> Iterator[Sample]:
    """Reads the samples of a JSONL file of `write_samples`."""
    with path.open() as f:
        for line in f:
            yield Sample(**json.loads(line))


def append_rows(path: Path, rows: Iterable[dict]) -> None:
    """Appends result rows to a JSONL file. A row of a method has at least `id` and `score`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def read_rows(path: Path) -> list[dict]:
    """Reads the result rows of a JSONL file. No file: no rows."""
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f]


def done(path: Path) -> set[str]:
    """Returns the ids of the samples that a result file has: a job skips them."""
    return {row["id"] for row in read_rows(path)}


def _matching_result_files(folder: Path, method: str) -> list[Path]:
    """Returns `<method>.jsonl` and `<method>.<digits>.jsonl` files in `folder`."""
    if not folder.is_dir():
        return []
    exact = f"{method}.jsonl"
    prefix = f"{method}."
    suffix = ".jsonl"
    try:
        entries = sorted(folder.iterdir())
    except OSError:
        return []
    matched: list[Path] = []
    for path in entries:
        if not path.is_file():
            continue
        name = path.name
        if name == exact:
            matched.append(path)
        elif name.startswith(prefix) and name.endswith(suffix):
            shard_part = name[len(prefix) : -len(suffix)]
            if shard_part.isascii() and shard_part.isdigit():
                matched.append(path)
    return matched


def done_in_dir(folder: Path, method: str) -> set[str]:
    """Returns finished sample ids for `method` across all shard files in `folder`."""
    ids: set[str] = set()
    for path in _matching_result_files(folder, method):
        try:
            raw = path.read_bytes()
        except OSError:
            continue
        end = raw.rfind(b"\n") + 1
        if end <= 0:
            continue
        for raw_line in raw[:end].splitlines():
            if not raw_line.strip():
                continue
            try:
                row = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(row, dict) and row.get("id") is not None:
                ids.add(str(row["id"]))
    return ids
