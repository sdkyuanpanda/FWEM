"""The benchmarks of the paper: their samples, their prompts, and their scores."""

import itertools
import re
from collections import Counter
from typing import TYPE_CHECKING

from fwem.eval import metrics, ruler, sources
from fwem.eval.config import (
    BABILONG_TASKS,
    DISTANCE_TASK,
    PLANS,
    RULER_TASKS,
    Bench,
    HarnessConfig,
)
from fwem.eval.sample import Sample, read_samples

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

BENCHMARKS: tuple[str, ...] = (
    "babilong",
    "ruler",
    "ruler_distance",
    "longmemeval_s",
    "longmemeval_m",
    "longhealth",
    "narrativeqa",
    "quality",
    "qasper",
)
PROMPTS = sources.PROMPTS
GROUP = {
    "babilong": "babilong",
    "ruler": "ruler",
    "ruler_distance": "ruler",
    "longmemeval_s": "longmemeval",
    "longmemeval_m": "longmemeval",
    "longhealth": "compaction",
    "quality": "compaction",
    "qasper": "compaction",
    "narrativeqa": "narrativeqa",
}
TASKS = {"babilong": BABILONG_TASKS, "ruler": RULER_TASKS, "ruler_distance": (DISTANCE_TASK,)}
JUDGE = {
    "single-session-user": "basic",
    "single-session-assistant": "basic",
    "multi-session": "basic",
    "temporal-reasoning": "temporal-reasoning",
    "knowledge-update": "knowledge-update",
    "single-session-preference": "single-session-preference",
}
VERDICT = re.compile(r"\b(yes|no)\b")


def wanted(name: str) -> dict[tuple, int]:
    """Returns the most samples of each (task, length) of a benchmark over all plans."""
    tasks = TASKS[name]
    out = {}
    for plan in PLANS.values():
        for bench in plan():
            if bench.name != name:
                continue
            axes = [bench.tasks or tasks, bench.lengths]
            if name == "ruler_distance":
                axes.append(bench.distances)
            for key in itertools.product(*axes):
                old = out.get(key, bench.limit)
                out[key] = 0 if 0 in (old, bench.limit) else max(old, bench.limit)
    return dict(sorted(out.items(), key=lambda kv: (tasks.index(kv[0][0]), *kv[0][1:])))


def prepare(name: str, cfg: HarnessConfig) -> list[Sample]:
    """Builds all samples of one benchmark from the downloaded data, with their lengths."""
    tok = sources.tokenizer(cfg.model, cfg.revision)
    root = cfg.repos / "compaction"
    if name == "babilong":
        samples = sources.babilong(wanted(name))
    elif name in ("ruler", "ruler_distance"):
        samples = ruler_samples(name, cfg, tok)
    elif name in ("longmemeval_s", "longmemeval_m"):
        samples = sources.longmemeval(name)
    elif name == "longhealth":
        samples = sources.longhealth(root)
    elif name == "quality":
        samples = sources.quality(root)
    elif name == "qasper":
        samples = sources.qasper(root)
    elif name == "narrativeqa":
        samples = sources.narrativeqa()
    else:
        raise ValueError(f"unknown benchmark {name!r}")
    sources.measure(samples, tok)
    ids = Counter(sample.id for sample in samples)
    if len(ids) != len(samples):
        raise ValueError(f"{name}: ids that repeat: {[i for i, n in ids.items() if n > 1][:5]}")
    return samples


def ruler_samples(name: str, cfg: HarnessConfig, tok: "PreTrainedTokenizerBase") -> list[Sample]:
    """Returns the samples of RULER for every key of `wanted`."""
    want = wanted(name)
    text = ruler.essay(sources.pg19(max(key[1] for key in want)), tok)

    def reserve(sample: Sample) -> int:
        return sources.chat_tokens(tok, prompt(sample, "")) + ruler.ANSWER + 2

    out = []
    for key, limit in want.items():
        task, length = key[:2]
        distance = key[2] if name == "ruler_distance" else 0
        count = limit or ruler.COUNT
        out += ruler.generate(task, length, count, cfg.seed, tok, text, reserve, distance=distance)
    return out


def load(bench: Bench, cfg: HarnessConfig) -> list[Sample]:
    """Returns the samples of one benchmark of a plan: its tasks, lengths, distances, and limit."""
    taken = Counter()
    out = []
    for sample in read_samples(cfg.data / f"{bench.name}.jsonl"):
        key = (sample.task, sample.meta.get("bin"), sample.meta.get("distance"))
        if bench.tasks and sample.task not in bench.tasks:
            continue
        if bench.lengths and key[1] not in bench.lengths:
            continue
        if bench.distances and key[2] not in bench.distances:
            continue
        if bench.limit and taken[key] >= bench.limit:
            continue
        taken[key] += 1
        out.append(sample)
    return out


def choice(sample: Sample, thinking: bool = False) -> str:
    """Returns a multiple-choice question with its options and the instruction of the answer."""
    text = PROMPTS["compaction"]
    letters = sources.LETTERS[: len(sample.options)]
    options = "\n".join(
        text["option"].format(letter=letter, text=option)
        for letter, option in zip(letters, sample.options, strict=True)
    )
    named = text["letters"].format(rest=", ".join(letters[:-1]), last=letters[-1])
    template = text["instruction"]["thinking" if thinking else "direct"]
    instruction = template.format(letters=named)
    return text["choice"].format(question=sample.question, options=options, instruction=instruction)


def asked(sample: Sample, thinking: bool = False) -> str:
    """Returns the question turn of a sample of compaction (QuALITY, LongHealth, QASPER)."""
    if sample.bench == "qasper":
        return PROMPTS["compaction"]["qasper"].format(question=sample.question)
    return choice(sample, thinking)


def user(sample: Sample, context: str) -> str:
    """Returns the user message of a sample: the context and the question in its template."""
    text = PROMPTS[GROUP[sample.bench]]
    if sample.bench == "babilong":
        task = text["tasks"][sample.task]
        filled = text["user"].format(**task, context=context.strip(), question=sample.question)
        return filled.strip()
    if GROUP[sample.bench] == "ruler":
        kind = sample.meta["kind"]
        intro = text["intro_many" if sample.meta["many"] else "intro_one"].format(kind=kind)
        return text["user"].format(intro=intro, context=context, question=sample.question)
    if GROUP[sample.bench] == "longmemeval":
        date = sample.meta["date"]
        return text["user"].format(context=context, date=date, question=sample.question)
    return text["user"].format(context=context, question=sample.question)


def prompt(sample: Sample, context: str, *, thinking: bool = False) -> list[dict]:
    """Returns the chat messages that ask the question of a sample."""
    group = GROUP[sample.bench]
    system = {"role": "system", "content": PROMPTS[group]["system"]}
    if group == "compaction":
        return [
            system,
            {"role": "user", "content": context.strip()},
            {"role": "user", "content": asked(sample, thinking)},
        ]
    return [system, {"role": "user", "content": user(sample, context)}]


def score(sample: Sample, answer: str) -> dict[str, float]:
    """Scores one answer with the metric of the benchmark."""
    if judged(sample):
        return {}
    answer = metrics.strip_thinking(answer)
    if sample.bench == "babilong":
        right = metrics.babilong_match(sample.golds[0], answer, sample.question, sample.task)
        return {"score": float(right)}
    if GROUP[sample.bench] == "ruler":
        return {"score": metrics.match_all(answer, sample.golds)}
    if sample.options:
        picked = metrics.parse_choice(answer, len(sample.options))
        right = picked is not None and sources.LETTERS[picked - 1] == sample.golds[0]
        return {"score": float(right), "parsed": float(picked is not None)}
    return {"score": max(metrics.token_f1(answer, gold) for gold in sample.golds)}


def judged(sample: Sample) -> bool:
    """Returns True if an LM judges the answers of this sample (LongMemEval)."""
    return GROUP[sample.bench] == "longmemeval"


def judge_prompt(sample: Sample, answer: str) -> list[dict]:
    """Returns the chat messages that ask the judge whether an answer is right."""
    templates = PROMPTS["longmemeval"]["judge"]
    kind = "abstention" if sample.meta["abstention"] else JUDGE[sample.meta["type"]]
    content = templates[kind].format(
        question=sample.question, answer=sample.golds[0], response=answer
    )
    return [{"role": "user", "content": content}]


def judge_score(text: str) -> float:
    """Returns the score of an answer from the output of the judge: 1.0 or 0.0."""
    if "<think>" in text and "</think>" not in text:
        return 0.0
    words = VERDICT.findall(metrics.strip_thinking(text).lower())
    return float(bool(words) and words[0] == "yes")
