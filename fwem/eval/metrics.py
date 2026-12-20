"""The answer checks of the benchmarks, ported from their official code."""

import re
import string
from collections import Counter

BABILONG_LABELS = {
    "qa1": ("bathroom", "bedroom", "garden", "hallway", "kitchen", "office"),
    "qa2": ("bathroom", "bedroom", "garden", "hallway", "kitchen", "office"),
    "qa3": ("bathroom", "bedroom", "garden", "hallway", "kitchen", "office"),
    "qa4": ("bathroom", "bedroom", "garden", "hallway", "kitchen", "office"),
    "qa5": ("Bill", "Fred", "Jeff", "Mary", "apple", "football", "milk"),
}


def strip_thinking(text: str) -> str:
    """Returns the text after the last `</think>`, or the whole text if no thought ends."""
    if "</think>" in text:
        return text.rsplit("</think>", maxsplit=1)[-1].strip()
    return text


def babilong_match(target: str, output: str, question: str, task: str) -> bool:
    """Returns True if the first sentence of the output names the target and no other label."""
    output = output.lower().split(".")[0]
    for stop in ("<context>", "<example>", "Question"):
        output = output.split(stop)[0]
    target = target.lower()
    labels = {label.lower() for label in BABILONG_LABELS[task]}
    asked = {label for label in labels if label in question.lower()}
    found = {label for label in labels if label in output} - asked
    if "," in target and len(target) > 3:
        parts = target.split(",")
        return all(part in found for part in parts) and len(found) == len(parts)
    return target in found and len(found) == 1


def match_all(answer: str, golds: list[str]) -> float:
    """Returns the share of the gold values that the answer holds, without case."""
    answer = answer.lower()
    return sum(gold.lower() in answer for gold in golds) / len(golds)


def parse_choice(answer: str, options: int) -> int | None:
    """Returns the option that an answer chooses, from 1 (A), or None if it chooses none."""
    if "<think>" in answer and "</think>" not in answer:
        return None
    if "</think>" in answer:
        answer = answer.rsplit("</think>", maxsplit=1)[-1].strip()
    elif "<think>" not in answer:
        lines = [line.strip() for line in answer.splitlines() if line.strip()]
        answer = lines[-1] if lines else answer
    lower = answer.lower()
    letters = tuple(chr(ord("a") + i) for i in range(options))
    for pattern in ("answer:", "answer is", "correct option is"):
        if pattern in lower:
            tail = lower.split(pattern)[-1].strip().lstrip(":").strip().rstrip(".").strip()
            tail = tail.replace("*", "")
            if tail and tail[0] in letters:
                return letters.index(tail[0]) + 1
    first = lower.split(".")[0].strip().replace("*", "")
    if first in letters:
        return letters.index(first) + 1
    upper = "".join(letters).upper()
    found = re.findall(rf"(?<![a-zA-Z])([{upper}])(?![a-zA-Z])", answer)
    if found:
        return upper.index(found[-1]) + 1
    return None


def normalize(text: str) -> str:
    """Lowers a text and removes its punctuation, its articles, and extra white space."""
    text = "".join(ch for ch in text.lower() if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def token_f1(prediction: str, gold: str) -> float:
    """Returns the F1 of the words of a prediction against the words of a gold answer."""
    pred = normalize(prediction).split()
    ref = normalize(gold).split()
    if not pred or not ref:
        return float(pred == ref)
    same = sum((Counter(pred) & Counter(ref)).values())
    if same == 0:
        return 0.0
    precision = same / len(pred)
    recall = same / len(ref)
    return 2 * precision * recall / (precision + recall)
