"""Readers of the downloaded data of the benchmarks. Only `fwem.eval.prepare` uses them (CPU)."""

import functools
import hashlib
import json
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from fwem.eval.sample import Sample

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

PROMPT_DIR = Path(__file__).parent / "prompts"
PROMPTS = yaml.safe_load((PROMPT_DIR / "eval.yaml").read_text())
BABILONG = "RMT-team/babilong"
LONGMEMEVAL = "xiaowu0162/longmemeval-cleaned"
PG19 = "emozilla/pg19"
LONGBENCH = ("zai-org/LongBench", "5e628be450b7e67fb7ae6e201bd6d8f7056f7672")
QUALITY = "QuALITY.v1.0.1.htmlstripped.dev"
QUALITY_ARTICLES = 50
LONGHEALTH = "longhealth_benchmark_v5.json"
LONGHEALTH_GROUP = 5
QASPER = "qasper_cache/qasper-dev-v0.3.json"
COMPACTION_REPO = "https://github.com/adamzweiger/compaction"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CHARS = 1 << 26


@functools.cache
def tokenizer(model: str, revision: str | None) -> "PreTrainedTokenizerBase":
    """Returns the tokenizer of the backbone."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model, revision=revision)


def hub_file(repo: str, filename: str, revision: str | None = None) -> Path:
    """Returns the path of a file of a dataset repo in the HF cache. Downloads it if missing."""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, filename, repo_type="dataset", revision=revision))


def lengths(tok: "PreTrainedTokenizerBase", batch: list[str]) -> list[int]:
    """Returns the tokens of each text of one call, without special tokens."""
    backend = getattr(tok, "backend_tokenizer", None)
    if backend is None:
        return [len(ids) for ids in tok(batch, add_special_tokens=False)["input_ids"]]
    return [
        len(encoding) for encoding in backend.encode_batch_fast(batch, add_special_tokens=False)
    ]


def count(tok: "PreTrainedTokenizerBase", texts: list[str]) -> list[int]:
    """Returns the tokens of each text, without special tokens."""
    out, batch, size = [], [], 0
    for text in texts:
        batch.append(text)
        size += len(text)
        if size >= CHARS:
            out += lengths(tok, batch)
            batch, size = [], 0
    if batch:
        out += lengths(tok, batch)
    return out


def chat_tokens(tok: "PreTrainedTokenizerBase", messages: list[dict]) -> int:
    """Returns the tokens of messages in the chat template, up to the open answer."""
    if getattr(tok, "chat_template", None):
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    else:
        text = "\n".join(m["content"] for m in messages)
    return count(tok, [text])[0]


def measure(samples: list[Sample], tok: "PreTrainedTokenizerBase") -> None:
    """Sets `length` of each sample that has none. Samples with one `doc` share one count."""
    texts = {}
    for sample in samples:
        if not sample.length:
            texts.setdefault(sample.doc, sample.context)
    lengths = dict(zip(texts, count(tok, list(texts.values())), strict=True))
    for sample in samples:
        if not sample.length:
            sample.length = lengths[sample.doc]


def label(length: int) -> str:
    """Returns the name of a length in BABILong: 32768 is "32k", 1048576 is "1M"."""
    if length % (1 << 20) == 0:
        return f"{length >> 20}M"
    return f"{length >> 10}k"


def babilong(wanted: dict[tuple[str, int], int]) -> list[Sample]:
    """Returns the samples of BABILong, from the files of its configs (32k is data/qa1/32k.json)."""
    out = []
    for (task, length), limit in wanted.items():
        path = hub_file(BABILONG, f"data/{task}/{label(length)}.json")
        rows = json.loads(path.read_text())
        if len(rows) < limit:
            print(f"babilong: {task} {label(length)} has {len(rows)} samples, not {limit}.")
        for i, row in enumerate(rows[: limit or None]):
            sid = f"{task}-{label(length)}-{i:03d}"
            out.append(
                Sample(
                    bench="babilong",
                    id=sid,
                    doc=sid,
                    context=row["input"].strip(),
                    question=row["question"].strip(),
                    golds=[row["target"]],
                    task=task,
                    meta={"bin": length},
                )
            )
    return out


def history(row: dict) -> str:
    """Returns the chat history of a LongMemEval question as text: all sessions by date."""
    dated = zip(row["haystack_dates"], row["haystack_sessions"], strict=True)
    sessions = sorted(dated, key=lambda s: s[0])
    template = PROMPTS["longmemeval"]["session"]
    parts = []
    for index, (date, session) in enumerate(sessions, start=1):
        turns = [{k: v for k, v in turn.items() if k != "has_answer"} for turn in session]
        content = "\n" + json.dumps(turns)
        parts.append(template.format(index=index, date=date, content=content))
    return "".join(parts)


def longmemeval(name: str) -> list[Sample]:
    """Returns the 500 questions of LongMemEval_S or LongMemEval_M, each with its history."""
    with hub_file(LONGMEMEVAL, f"{name}_cleaned.json").open() as f:
        rows = json.load(f)
    out = []
    for row in rows:
        qid = row["question_id"]
        meta = {
            "type": row["question_type"],
            "abstention": "_abs" in qid,
            "date": row["question_date"],
        }
        golds = [str(row["answer"])]
        out.append(Sample(name, qid, qid, history(row), row["question"], golds, meta=meta))
    return out


def compaction_file(root: Path, relative: str) -> Path:
    """Returns a benchmark data file inside the `adamzweiger/compaction` clone."""
    path = root / "data" / relative
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing compaction benchmark file {path}. "
            f"Clone {COMPACTION_REPO} into {root} "
            "(or set HarnessConfig.repos / FWEM_REPOS)."
        )
    return path


def quality(root: Path) -> list[Sample]:
    """Returns the questions of the first 50 articles of the QuALITY dev file of compaction."""
    articles = {}
    with compaction_file(root, QUALITY).open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row["article_id"], row.get("article", "").strip())
            articles.setdefault(key, []).extend(row.get("questions", []))
    out = []
    for (aid, text), questions in list(articles.items())[:QUALITY_ARTICLES]:
        for q in questions:
            gold = LETTERS[q["gold_label"] - 1]
            out.append(
                Sample(
                    "quality",
                    q["question_unique_id"],
                    f"quality_{aid}",
                    text,
                    q["question"],
                    [gold],
                    options=q["options"],
                )
            )
    return out


def longhealth(root: Path) -> list[Sample]:
    """Returns the 400 questions of LongHealth, with the notes of 5 patients as one document."""
    raw = json.loads(compaction_file(root, LONGHEALTH).read_text())
    ids = sorted(raw)
    out = []
    for group in range(len(ids) // LONGHEALTH_GROUP):
        members = ids[group * LONGHEALTH_GROUP : (group + 1) * LONGHEALTH_GROUP]
        notes = [
            PROMPTS["compaction"]["note"].format(id=nid, text=text)
            for pid in members
            for nid, text in raw[pid]["texts"].items()
        ]
        context = "\n\n".join(notes).strip()
        first, last = group * LONGHEALTH_GROUP + 1, (group + 1) * LONGHEALTH_GROUP
        doc = f"longhealth_group_{group:02d}_patients_{first:02d}-{last:02d}"
        for pid in members:
            out += patient_samples(pid, raw[pid], doc, context)
    return out


def patient_samples(pid: str, patient: dict, doc: str, context: str) -> list[Sample]:
    """Returns the samples of the questions of one LongHealth patient."""
    text = PROMPTS["compaction"]
    info = text["patient"].format(
        id=pid, name=patient["name"], birthday=patient["birthday"], diagnosis=patient["diagnosis"]
    )
    out = []
    for i, q in enumerate(patient["questions"]):
        options = [q[f"answer_{c}"] for c in "abcde"]
        right = [j for j, option in enumerate(options) if option.strip() == q["correct"].strip()]
        if not right:
            print(f"longhealth: no option is the answer of {pid} question {i}. Gold: A.")
        question = text["patient_question"].format(patient=info, question=q["question"])
        sid = f"{pid}_q{q.get('No', i)}"
        gold = LETTERS[right[0] if right else 0]
        out.append(Sample("longhealth", sid, doc, context, question, [gold], options=options))
    return out


def qasper_answer(answer: dict) -> str:
    """Returns the text of one annotator answer of QASPER. Empty: the answer has no text."""
    if answer["unanswerable"]:
        return "Unanswerable"
    if answer["yes_no"] is not None:
        return "Yes" if answer["yes_no"] else "No"
    if answer["extractive_spans"]:
        return ", ".join(answer["extractive_spans"])
    return (answer["free_form_answer"] or "").strip()


def qasper(root: Path) -> list[Sample]:
    """Returns the questions of the QASPER dev split that have an answer."""
    raw = json.loads(compaction_file(root, QASPER).read_text())
    out = []
    for pid, paper in raw.items():
        parts = []
        for sec in paper["full_text"]:
            if sec["section_name"]:
                parts.append(PROMPTS["compaction"]["section"].format(name=sec["section_name"]))
            parts.extend(sec["paragraphs"])
        body = "\n\n".join(parts)
        context = f"{paper['abstract']}\n\n{body}".strip()
        for qa in paper["qas"]:
            golds = [text for a in qa["answers"] if (text := qasper_answer(a["answer"]))]
            if golds:
                sid = f"qasper_{pid}_{qa['question_id']}"
                out.append(Sample("qasper", sid, f"qasper_{pid}", context, qa["question"], golds))
    return out


def narrativeqa() -> list[Sample]:
    """Returns the 200 questions of NarrativeQA in LongBench v1. `doc` is a hash of the story."""
    repo, revision = LONGBENCH
    with (
        zipfile.ZipFile(hub_file(repo, "data.zip", revision)) as z,
        z.open("data/narrativeqa.jsonl") as f,
    ):
        rows = [json.loads(line) for line in f]
    out = []
    for row in rows:
        doc = "narrativeqa_" + hashlib.sha1(row["context"].encode()).hexdigest()[:16]
        out.append(
            Sample("narrativeqa", row["_id"], doc, row["context"], row["input"], row["answers"])
        )
    return out


def pg19(words: int) -> str:
    """Returns the first books of the PG19 test split, at least `words` words in all."""
    from datasets import load_dataset

    texts, total = [], 0
    for record in load_dataset(PG19, split="test"):
        texts.append(record["text"])
        total += len(record["text"].split())
        if total >= words:
            break
    return "\n".join(texts)
