"""The 8 needle tasks of RULER, made here with books of PG19 as the haystack."""

import bisect
import itertools
import random
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fwem.eval.sample import Sample
from fwem.eval.sources import PROMPTS, count, label

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

TEXT = PROMPTS["ruler"]
ADJECTIVES = TEXT["adjectives"].split()
NOUNS = TEXT["nouns"].split()
DEPTHS = tuple(round(i * 100 / 39) for i in range(40))
COUNT = 500
ANSWER = 128
CHUNK = 4096
SENTENCE = re.compile(r"(?<=[.!?])\s+|(?<=[.!?][\"'”’])\s+")


@dataclass(frozen=True)
class Task:
    """One needle task of RULER (scripts/synthetic.yaml)."""

    haystack: str
    key: str
    value: str
    keys: int
    values: int
    queries: int


TASKS = {
    "niah_single_1": Task("noise", "words", "numbers", 1, 1, 1),
    "niah_single_2": Task("essay", "words", "numbers", 1, 1, 1),
    "niah_single_3": Task("essay", "words", "uuids", 1, 1, 1),
    "niah_multikey_1": Task("essay", "words", "numbers", 4, 1, 1),
    "niah_multikey_2": Task("needle", "words", "numbers", 1, 1, 1),
    "niah_multikey_3": Task("needle", "uuids", "uuids", 1, 1, 1),
    "niah_multivalue": Task("essay", "words", "numbers", 1, 4, 1),
    "niah_multiquery": Task("essay", "words", "numbers", 4, 1, 4),
}


@dataclass
class Haystack:
    """The units of a haystack, each with the separator that joins it to its neighbor."""

    units: list[str]
    sums: list[int]


def haystack(units: list[str], tok: "PreTrainedTokenizerBase") -> Haystack:
    """Returns a haystack of units, with the sums of their tokens."""
    return Haystack(units, list(itertools.accumulate(count(tok, units), initial=0)))


def essay(text: str, tok: "PreTrainedTokenizerBase") -> Haystack:
    """Returns the essay haystack: the sentences of a text, with its white space as one space."""
    sentences = SENTENCE.split(" ".join(text.split()))
    return haystack([" " + s for s in sentences if s], tok)


def draw(rng: random.Random, kind: str) -> str:
    """Returns a random key or value: 7 digits, a UUID, or an adjective-noun pair."""
    if kind == "numbers":
        return str(rng.randint(10**6, 10**7 - 1))
    if kind == "uuids":
        return str(uuid.UUID(int=rng.getrandbits(128), version=4))
    return f"{rng.choice(ADJECTIVES)}-{rng.choice(NOUNS)}"


def lines(
    task: Task, rng: random.Random, keys: list[str], budget: int, tok: "PreTrainedTokenizerBase"
) -> Haystack:
    """Returns a haystack of lines with at least `budget` tokens: noise or distractor needles."""
    if task.haystack == "noise":
        unit = TEXT["noise"] + "\n"
        size = count(tok, [unit])[0]
        n = budget // size + 1
        return Haystack([unit] * n, [size * i for i in range(n + 1)])
    units, sums = [], [0]
    while sums[-1] < budget:
        chunk = []
        while len(chunk) < CHUNK:
            key = draw(rng, task.key)
            if key not in keys:
                value = draw(rng, task.value)
                chunk.append(TEXT["needle"].format(kind=task.value, key=key, value=value) + "\n")
        units += chunk
        base = sums[-1]
        sums += [base + n for n in itertools.accumulate(count(tok, chunk))]
    return Haystack(units, sums)


def build(units: list[str], needles: list[str], cuts: list[int]) -> str:
    """Returns the context: the units with each needle after the first `cut` units (sorted)."""
    parts, last = [], 0
    for cut, needle in zip(cuts, needles, strict=True):
        parts += units[last:cut]
        parts.append(needle)
        last = cut
    parts += units[last:]
    return "".join(parts).strip()


@dataclass
class Draft:
    """A sample before its context: the needles, their places, and the haystack to fill."""

    sample: Sample
    hay: Haystack
    needles: list[str]
    depths: list[int]
    target: int
    distance: int = 0


def places(item: Draft, n: int, needles: int) -> list[int]:
    """Returns the place of each needle among the first `n` units: the units before it."""
    if not item.distance:
        return [n * depth // 100 for depth in item.depths]
    sums = item.hay.sums
    return [bisect.bisect_left(sums, sums[n] - (item.distance - needles), 0, n)]


def fill(drafts: list[Draft], tok: "PreTrainedTokenizerBase") -> None:
    """Sets the context of each draft: the longest context of whole units within `target` tokens."""
    sizes = iter(count(tok, [needle for draft in drafts for needle in draft.needles]))
    needles = [sum(next(sizes) for _ in item.needles) for item in drafts]
    todo = {}
    for i, item in enumerate(drafts):
        budget = item.target - needles[i]
        if item.hay.sums[-1] < budget:
            raise ValueError(
                f"the haystack has {item.hay.sums[-1]} tokens, and {budget} are needed"
            )
        todo[i] = bisect.bisect_right(item.hay.sums, budget) - 1
    while todo:
        for i, n in todo.items():
            if n < 0:
                raise ValueError(f"the needles alone have more than {drafts[i].target} tokens")
        cuts = {i: places(drafts[i], n, needles[i]) for i, n in todo.items()}
        contexts = {
            i: build(drafts[i].hay.units[:n], drafts[i].needles, cuts[i]) for i, n in todo.items()
        }
        lengths = count(tok, list(contexts.values()))
        for (i, context), length in zip(contexts.items(), lengths, strict=True):
            item, n = drafts[i], todo.pop(i)
            if length > item.target:
                todo[i] = n - 1 - (length - item.target) * n // length
                continue
            item.sample.context, item.sample.length = context, length
            if item.distance:
                after = item.hay.sums[n] - item.hay.sums[cuts[i][0]]
                item.sample.meta["measured"] = needles[i] + after


def draft(
    task: str,
    length: int,
    index: int,
    seed: int,
    tok: "PreTrainedTokenizerBase",
    text: Haystack,
    reserve: Callable[[Sample], int],
    distance: int = 0,
) -> Draft:
    """Returns the draft of one sample of a needle task: all but its context (see `sample`)."""
    spec = TASKS[task]
    if distance and spec.keys * spec.values > 1:
        raise ValueError(f"{task} has more than one needle: it has no distance.")
    rng = random.Random(f"{seed}/{task}/{length}/{index}")
    keys = []
    while len(keys) < spec.keys:
        key = draw(rng, spec.key)
        if key not in keys:
            keys.append(key)
    values = [[draw(rng, spec.value) for _ in range(spec.values)] for _ in keys]
    needles = [
        TEXT["needle"].format(kind=spec.value, key=key, value=value)
        for key, vals in zip(keys, values, strict=True)
        for value in vals
    ]
    rng.shuffle(needles)
    asked = rng.sample(range(spec.keys), spec.queries)
    queries = [keys[i] for i in asked]
    query = queries[0]
    if len(queries) > 1:
        query = TEXT["query"].format(rest=", ".join(queries[:-1]), last=queries[-1])
    many = spec.values * spec.queries > 1
    kind = spec.value if many else spec.value[:-1]
    question = TEXT["question_many" if many else "question_one"].format(kind=kind, query=query)
    golds = [value for i in asked for value in values[i]]
    meta = {"bin": length, "kind": kind, "many": many}
    if distance:
        sid = f"{task}-{label(length)}-{label(distance)}-{index:03d}"
        out = Sample("ruler_distance", sid, sid, "", question, golds, task=task, meta=meta)
        out.meta["distance"] = distance
        depths = []
    else:
        sid = f"{task}-{label(length)}-{index:03d}"
        out = Sample("ruler", sid, sid, "", question, golds, task=task, meta=meta)
        depths = sorted(rng.sample(DEPTHS, len(needles)))
        out.meta["depths"] = depths
    target = length - reserve(out)
    if spec.haystack == "essay":
        needles = [" " + needle for needle in needles]
        hay = text
    else:
        needles = [needle + "\n" for needle in needles]
        hay = lines(spec, rng, keys, target, tok)
    return Draft(out, hay, needles, depths, target, distance)


def sample(
    task: str,
    length: int,
    index: int,
    seed: int,
    tok: "PreTrainedTokenizerBase",
    text: Haystack,
    reserve: Callable[[Sample], int],
    distance: int = 0,
) -> Sample:
    """Returns one sample of a needle task."""
    return generate(task, length, 1, seed, tok, text, reserve, first=index, distance=distance)[0]


def generate(
    task: str,
    length: int,
    samples: int,
    seed: int,
    tok: "PreTrainedTokenizerBase",
    text: Haystack,
    reserve: Callable[[Sample], int],
    first: int = 0,
    distance: int = 0,
) -> list[Sample]:
    """Returns the samples `first` to `first + samples - 1` of a needle task at one length."""
    drafts = [
        draft(task, length, i, seed, tok, text, reserve, distance)
        for i in range(first, first + samples)
    ]
    fill(drafts, tok)
    return [d.sample for d in drafts]
