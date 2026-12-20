"""Base-model capability retention evaluation: Qwen3.5-4B vs FWEM with empty memory."""

import contextlib
import csv
import functools
import io
import json
import os
import re
import signal
import string
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Protocol

from transformers import PreTrainedTokenizerBase

from fwem.eval import fwem, report
from fwem.eval.baselines import chat, encode, repair, shard_of
from fwem.eval.config import RETENTION_BENCHMARKS, RETENTION_METHODS, RetentionConfig
from fwem.eval.metrics import parse_choice, strip_thinking
from fwem.eval.sample import append_rows
from fwem.format import ENDS

EMPTY_POLICY = fwem.Policy("window", "none")
SYSTEM_PROMPT = "You are a helpful assistant."
MMLU_LETTERS = ("A", "B", "C", "D")

_ABBREV = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|Fig|No|Inc|Ltd|Co|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|"
    r"Sept|Oct|Nov|Dec|e\.g|i\.e|U\.S|U\.K|Ph\.D)\.",
    flags=re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[+-]?\.\d+")
_FRAC_RE = re.compile(
    r"\\(?:d|t)?frac\s*\{\s*([+-]?\d+(?:\.\d+)?)\s*\}\s*\{\s*([+-]?\d+(?:\.\d+)?)\s*\}"
)
_ANSWER_CUE_RE = re.compile(
    r"(?:the\s+final\s+answer\s+is|final\s+answer\s*[:=]|the\s+answer\s+is|answer\s*[:=])([^\n]*)",
    flags=re.IGNORECASE,
)

_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset(
        "the be to of and a in that have it for not on with he as you do at this but his by from "
        "they we say her she or an will my one all would there their what is are was were".split()
    ),
    "es": frozenset(
        "el la los las de del y en que un una por para con no es son como más pero sus sobre "
        "este esta entre cuando muy sin también fue ser tiene hacer todo esta".split()
    ),
    "fr": frozenset(
        "le la les de des du un une et est sont en dans pour pas que qui sur avec par plus ne "
        "se ce cette mais ou vous nous il elle au aux tout bien fait être avoir".split()
    ),
    "de": frozenset(
        "der die das und in zu den von nicht mit sich des auf für ist im dem ein eine als auch "
        "es an werden aus er hat dass sie nach wird bei einer um am sind noch wie".split()
    ),
    "it": frozenset(
        "il lo la i gli le di del della un una e è sono in che per non con su da al alla come "
        "più ma se si anche tutto questa questo essere hanno fare tra molto".split()
    ),
    "pt": frozenset(
        "o a os as de do da dos das um uma e é são em no na para com não por que se como mais "
        "mas foi ser tem muito também pela pelo este esta tudo entre sobre".split()
    ),
    "fi": frozenset(
        "ja on ei että se oli ovat en ole kun kuin mutta tai jos niin myös vain nyt jo hän he "
        "me te tämä tuo joka jotka kaikki hyvin paljon voidaan tehdä".split()
    ),
    "sw": frozenset(
        "na ya wa za la kwa katika ni au kama hii huu pia sana lakini ili kuwa katika yako "
        "watu siku mimi wewe yeye sisi wao kila kitu zaidi bila kuhusu".split()
    ),
    "vi": frozenset(
        "và là của có trong không được cho một các những người này để với từ khi về như cũng "
        "đã sẽ theo trên tại nhiều hơn rất hay hoặc".split()
    ),
    "id": frozenset(
        "yang dan di ke dari ini itu untuk dengan tidak pada adalah dalam oleh sebagai juga "
        "atau bisa akan telah dapat lebih sangat ada saya kita mereka".split()
    ),
    "tr": frozenset(
        "ve bir bu için ile de da ne çok daha en var yok ama gibi olarak olan kadar sonra "
        "önce her ben sen biz onlar tüm nasıl neden".split()
    ),
    "nl": frozenset(
        "de het een en van ik te dat die in is was op aan met als voor had er maar om hem dan "
        "zou of wat mijn men dit zo door over ze zich bij ook tot je".split()
    ),
    "pl": frozenset(
        "i w na z do nie się to że o jest jak ale za od po co przez dla są lub oraz czy bardzo "
        "tylko już też ten ta tym tego był być".split()
    ),
    "sv": frozenset(
        "och i att det som en på är av för med till den har de inte om ett han men var jag sig "
        "från vi så kan man när år säger hon".split()
    ),
    "tl": frozenset(
        "ang ng sa na at ay mga ito hindi ko mo siya sila kami tayo para kung dahil pero "
        "isang may walang lahat din rin naman kaya".split()
    ),
}
_SCRIPT_RANGES: tuple[tuple[str, tuple[tuple[int, int], ...]], ...] = (
    ("ja", ((0x3040, 0x30FF),)),
    ("ko", ((0xAC00, 0xD7AF), (0x1100, 0x11FF))),
    ("zh", ((0x4E00, 0x9FFF), (0x3400, 0x4DBF))),
    ("ar", ((0x0600, 0x06FF), (0x0750, 0x077F))),
    ("he", ((0x0590, 0x05FF),)),
    ("hi", ((0x0900, 0x097F),)),
    ("bn", ((0x0980, 0x09FF),)),
    ("pa", ((0x0A00, 0x0A7F),)),
    ("gu", ((0x0A80, 0x0AFF),)),
    ("ta", ((0x0B80, 0x0BFF),)),
    ("te", ((0x0C00, 0x0C7F),)),
    ("kn", ((0x0C80, 0x0CFF),)),
    ("ml", ((0x0D00, 0x0D7F),)),
    ("th", ((0x0E00, 0x0E7F),)),
    ("el", ((0x0370, 0x03FF),)),
    ("ru", ((0x0400, 0x04FF),)),
)


@dataclass
class RetentionItem:
    """One short-context retention sample."""

    bench: str
    id: str
    question: str
    messages: list[dict[str, str]]
    golds: list[str]
    meta: dict = field(default_factory=dict)


class RetentionModel(Protocol):
    """Generation seam for retention evaluation. A test gives a stand-in."""

    def generate(
        self, prompt: list[int], ends: tuple[int, ...], limit: int, method: str
    ) -> tuple[list[int], int, int, float, bool]:
        """Generates one greedy answer for `method` (`base` or `fwem_empty`)."""


class FWEMRetentionRunner:
    """Wraps a loaded `FWEMRunner` evaluator to compare base LM vs FWEM empty-memory decoding."""

    def __init__(self, fwem_runner: fwem.FWEMRunner):
        self.fwem = fwem_runner

    def generate(
        self, prompt: list[int], ends: tuple[int, ...], limit: int, method: str
    ) -> tuple[list[int], int, int, float, bool]:
        """Generates one greedy non-thinking answer with empty memory (`store = None`)."""
        if method not in RETENTION_METHODS:
            raise ValueError(f"Unknown retention method: {method}.")
        ctx = self.fwem.model.backbone.base() if method == "base" else contextlib.nullcontext()
        with ctx:
            return self.fwem.answer(prompt, ends, limit, store=None, policy=EMPTY_POLICY)


def mmlu_messages(question: str, choices: list[str]) -> list[dict[str, str]]:
    """Builds the chat messages for one MMLU 4-way multiple-choice question."""
    options = "\n".join(
        f"{letter}. {choice}" for letter, choice in zip(MMLU_LETTERS, choices, strict=True)
    )
    user = (
        f"Question: {question.strip()}\n\n{options}\n\n"
        "Respond with only the letter (A, B, C, or D) of the correct option."
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def gsm8k_messages(question: str) -> list[dict[str, str]]:
    """Builds the chat messages for one GSM8K math word problem."""
    user = (
        f"{question.strip()}\n\n"
        "Solve step by step and give the final numerical answer on the last line after ####."
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def ifeval_messages(prompt: str) -> list[dict[str, str]]:
    """Builds the chat messages for one IFEval instruction-following prompt."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt.strip()},
    ]


def load_benchmark(bench: str, cfg: RetentionConfig) -> list[RetentionItem]:
    """Loads one retention benchmark from the local HF datasets cache."""
    from datasets import load_dataset

    if bench == "mmlu":
        rows = load_dataset(cfg.mmlu_repo, cfg.mmlu_config, split=cfg.mmlu_split)
        items = []
        for idx, row in enumerate(rows):
            if cfg.limit and idx >= cfg.limit:
                break
            ans = row["answer"]
            gold = MMLU_LETTERS[int(ans)] if isinstance(ans, int) else str(ans).strip().upper()
            choices = [str(c) for c in row["choices"]]
            question = str(row["question"])
            items.append(
                RetentionItem(
                    bench="mmlu",
                    id=f"mmlu-{idx:05d}",
                    question=question,
                    messages=mmlu_messages(question, choices),
                    golds=[gold],
                    meta={"subject": str(row.get("subject", "")), "options": len(choices)},
                )
            )
        return items

    if bench == "gsm8k":
        rows = load_dataset(cfg.gsm8k_repo, cfg.gsm8k_config, split=cfg.gsm8k_split)
        items = []
        for idx, row in enumerate(rows):
            if cfg.limit and idx >= cfg.limit:
                break
            question = str(row["question"])
            gold = extract_gsm8k_gold(str(row["answer"]))
            items.append(
                RetentionItem(
                    bench="gsm8k",
                    id=f"gsm8k-{idx:04d}",
                    question=question,
                    messages=gsm8k_messages(question),
                    golds=[gold],
                )
            )
        return items

    if bench == "ifeval":
        rows = load_dataset(cfg.ifeval_repo, split=cfg.ifeval_split)
        items = []
        for idx, row in enumerate(rows):
            if cfg.limit and idx >= cfg.limit:
                break
            prompt = str(row["prompt"])
            key = row.get("key", idx)
            inst_ids = list(row["instruction_id_list"])
            kwargs_list = [dict(kw) if kw is not None else {} for kw in row["kwargs"]]
            items.append(
                RetentionItem(
                    bench="ifeval",
                    id=f"ifeval-{key}",
                    question=prompt,
                    messages=ifeval_messages(prompt),
                    golds=[],
                    meta={"instruction_id_list": inst_ids, "kwargs": kwargs_list},
                )
            )
        return items

    raise ValueError(f"Unknown retention benchmark: {bench}.")


def score_mmlu(item: RetentionItem, answer: str) -> dict:
    """Scores one MMLU answer via `fwem.eval.metrics.parse_choice`."""
    options = int(item.meta.get("options", 4))
    choice = parse_choice(answer, options)
    letter = MMLU_LETTERS[choice - 1] if choice is not None and choice <= len(MMLU_LETTERS) else ""
    out = {"score": float(letter == item.golds[0]), "parsed": choice is not None}
    if item.meta.get("subject"):
        out["subject"] = item.meta["subject"]
    return out


def _clean_number(raw: str) -> str:
    """Strips currency, commas, percent signs, and trailing periods from a number token."""
    cleaned = raw.strip().replace("$", "").replace("€", "").replace("£", "")
    return cleaned.rstrip("%.,").replace(",", "").strip()


def _to_decimal(raw: str | None) -> Decimal | None:
    """Parses a numeric string (or simple LaTeX fraction) into a `Decimal`."""
    if not raw:
        return None
    frac = _FRAC_RE.search(raw)
    if frac:
        try:
            num, den = Decimal(frac.group(1)), Decimal(frac.group(2))
            return None if den == 0 else num / den
        except InvalidOperation:
            return None
    cleaned = _clean_number(raw)
    if not cleaned:
        return None
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def extract_gsm8k_gold(solution: str) -> str:
    """Extracts the canonical final numerical answer from a GSM8K reference solution."""
    tail = solution.rsplit("####", maxsplit=1)[-1]
    match = _NUMBER_RE.search(tail)
    return _clean_number(match.group(0)) if match else _clean_number(tail)


def _last_boxed(text: str) -> str | None:
    r"""Returns the inner text of the last `\boxed{...}` span, supporting nested braces."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    for pos in range(start, len(text)):
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
            if depth == 0:
                return text[start:pos]
    return None


def _extract_last_value(text: str) -> str | None:
    """Extracts the last LaTeX fraction or numeric token from `text`."""
    fracs = list(_FRAC_RE.finditer(text))
    nums = [
        m
        for m in _NUMBER_RE.finditer(text)
        if not any(f.start() <= m.start() and m.end() <= f.end() for f in fracs)
    ]
    candidates = [(f.end(), f.group(0)) for f in fracs] + [
        (n.end(), _clean_number(n.group(0))) for n in nums
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def extract_gsm8k_answer(text: str) -> str | None:
    """Extracts the predicted numerical answer from a GSM8K model response."""
    body = re.sub(r"([+-])\s*[$€£]\s*", r"\1", strip_thinking(text).strip())
    if not body:
        return None
    if "####" in body:
        tail = body.rsplit("####", maxsplit=1)[-1].lstrip()
        if tail:
            val = _extract_last_value(tail.splitlines()[0])
            if val is not None:
                return val
    boxed = _last_boxed(body)
    if boxed is not None:
        val = _extract_last_value(boxed)
        if val is not None:
            return val
    for cue_tail in reversed(_ANSWER_CUE_RE.findall(body)):
        val = _extract_last_value(cue_tail)
        if val is not None:
            return val
    return _extract_last_value(body)


def gsm8k_match(prediction: str, gold: str) -> bool:
    """Returns True when the extracted GSM8K prediction equals `gold` numerically."""
    pred_val = _to_decimal(extract_gsm8k_answer(prediction))
    gold_val = _to_decimal(gold)
    if pred_val is None or gold_val is None:
        return False
    return pred_val == gold_val


def score_gsm8k(item: RetentionItem, answer: str) -> dict:
    """Scores one GSM8K answer by exact decimal equality."""
    extracted = extract_gsm8k_answer(answer)
    pred_val = _to_decimal(extracted)
    gold_val = _to_decimal(item.golds[0])
    matched = pred_val is not None and gold_val is not None and pred_val == gold_val
    return {"score": float(matched), "extracted": extracted}


def _compare(count: int, target: int, relation: str) -> bool:
    if relation == "less than":
        return count < target
    return count >= target


def _count_words(text: str) -> int:
    return len(re.findall(r"\w+", text))


def _count_sentences(text: str) -> int:
    """Counts sentences in `text` using pure-Python regex rules (no nltk)."""
    cleaned = text.strip()
    if not cleaned:
        return 0
    protected = _ABBREV.sub(lambda m: m.group(0).replace(".", "<DOT>"), cleaned)
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)
    protected = protected.replace("...", "<ELLIPSIS>")
    parts = [p.strip() for p in re.split(r"[.!?]+(?:\s+|$)|\n+", protected) if p.strip()]
    return len(parts)


def detect_language(text: str) -> str:
    """Detects the ISO 639-1 language code of `text` using Unicode scripts and stopwords."""
    if not text or not text.strip():
        return "en"
    counts: dict[str, int] = {}
    latin = 0
    for ch in text:
        code = ord(ch)
        if (0x0041 <= code <= 0x024F) or (0x1E00 <= code <= 0x1EFF):
            latin += 1
            continue
        for lang, ranges in _SCRIPT_RANGES:
            if any(lo <= code <= hi for lo, hi in ranges):
                counts[lang] = counts.get(lang, 0) + 1
                break
    non_latin = sum(counts.values())
    if non_latin > 0 and non_latin >= latin:
        if counts.get("ja", 0) >= 3:
            return "ja"
        top = max(counts, key=counts.__getitem__)
        if top == "ru":
            lower = text.lower()
            if any(ch in lower for ch in "іїєґ"):
                return "uk"
            bg_words = {"ще", "че", "са", "това", "също", "който", "която"}
            if sum(w in bg_words for w in re.findall(r"[^\W\d_]+", lower)) >= 2:
                return "bg"
        if top == "ar":
            if any(ch in text for ch in "ٹڈڑںےھ"):
                return "ur"
            if any(ch in text for ch in "پچژگ"):
                return "fa"
        if top == "hi":
            words = set(text.split())
            if words & {"आहे", "आणि", "नाही", "होते"}:
                return "mr"
            if words & {"छ", "छन्", "र", "थियो", "गर्न"}:
                return "ne"
        return top

    lower = text.lower()
    vi_chars = "đơưảạằắẳẵặầấẩẫậẻẽẹềếểễệỉĩịỏọồốổỗộờớởỡợủũụừứửữựỷỹỵ"
    if sum(ch in lower for ch in vi_chars) >= 2:
        return "vi"
    words = re.findall(r"[a-zA-ZÀ-ÿĀ-ž]+", lower)
    if not words:
        return "en"
    scores = {lang: 0.0 for lang in _STOPWORDS}
    for word in words:
        for lang, vocab in _STOPWORDS.items():
            if word in vocab:
                scores[lang] += 1.0
    if "ß" in lower:
        scores["de"] += 3.0
    if "ñ" in lower or "¿" in lower or "¡" in lower:
        scores["es"] += 3.0
    if any(ch in lower for ch in "ãõ"):
        scores["pt"] += 3.0
    if any(ch in lower for ch in "ğşı"):
        scores["tr"] += 3.0
    if any(ch in lower for ch in "łżźśąćęń"):
        scores["pl"] += 3.0
    best_lang = max(scores, key=scores.__getitem__)
    return best_lang if scores[best_lang] > 0 else "en"


def check_ifeval_instruction(inst_id: str, kw: dict, response: str) -> bool:
    """Verifies one official IFEval instruction constraint against `response`."""
    text = response
    lower = text.lower()

    if inst_id == "keywords:existence":
        keywords = kw.get("keywords") or []
        return all(str(word).lower() in lower for word in keywords)

    if inst_id == "keywords:frequency":
        keyword = str(kw.get("keyword") or "")
        freq = int(kw.get("frequency") or 1)
        relation = str(kw.get("relation") or "at least")
        count = len(re.findall(re.escape(keyword), text, flags=re.IGNORECASE)) if keyword else 0
        return _compare(count, freq, relation)

    if inst_id == "keywords:forbidden_words":
        forbidden = kw.get("forbidden_words") or []
        return all(
            not re.search(r"\b" + re.escape(str(word)) + r"\b", text, flags=re.IGNORECASE)
            for word in forbidden
        )

    if inst_id == "keywords:letter_frequency":
        letter = str(kw.get("letter") or "").lower()
        freq = int(kw.get("let_frequency") or 1)
        relation = str(kw.get("let_relation") or "at least")
        count = lower.count(letter) if letter else 0
        return _compare(count, freq, relation)

    if inst_id == "language:response_language":
        target = str(kw.get("language") or "en").lower().split("-")[0]
        return detect_language(text) == target

    if inst_id == "length_constraints:number_sentences":
        target = int(kw.get("num_sentences") or 1)
        relation = str(kw.get("relation") or "at least")
        return _compare(_count_sentences(text), target, relation)

    if inst_id == "length_constraints:number_paragraphs":
        target = int(kw.get("num_paragraphs") or 1)
        paragraphs = re.split(r"\s?\*\*\*\s?", text)
        count = len(paragraphs)
        for idx, para in enumerate(paragraphs):
            if not para.strip():
                if idx in (0, len(paragraphs) - 1):
                    count -= 1
                else:
                    return False
        return count == target

    if inst_id == "length_constraints:number_words":
        target = int(kw.get("num_words") or 1)
        relation = str(kw.get("relation") or "at least")
        return _compare(_count_words(text), target, relation)

    if inst_id == "length_constraints:nth_paragraph_first_word":
        target_paras = int(kw.get("num_paragraphs") or 1)
        nth = int(kw.get("nth_paragraph") or 1)
        first_word = str(kw.get("first_word") or "").strip().lower()
        paragraphs = [p for p in re.split(r"\n\n", text) if p.strip()]
        if len(paragraphs) != target_paras or not 1 <= nth <= len(paragraphs):
            return False
        para = paragraphs[nth - 1].strip()
        tokens = para.split()
        if not tokens:
            return False
        word = tokens[0].strip(string.punctuation).lower()
        return word == first_word

    if inst_id == "detectable_content:number_placeholders":
        target = int(kw.get("num_placeholders") or 1)
        return len(re.findall(r"\[.*?\]", text)) >= target

    if inst_id == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker") or "P.S.")
        if marker == "P.P.S":
            pattern = r"(?:^|\s)p\.\s?p\.\s?s.*$"
        elif marker == "P.S.":
            pattern = r"(?:^|\s)p\.\s?s\..*$"
        else:
            pattern = r"(?:^|\s)" + re.escape(marker.lower()) + r".*$"
        return bool(re.search(pattern, lower, flags=re.MULTILINE))

    if inst_id == "detectable_format:number_bullet_lists":
        target = int(kw.get("num_bullets") or 1)
        star = re.findall(r"^\s*\*[^\*].*$", text, flags=re.MULTILINE)
        dash = re.findall(r"^\s*-\s[^\-].*$", text, flags=re.MULTILINE)
        return len(star) + len(dash) == target

    if inst_id == "detectable_format:constrained_response":
        stripped = text.strip()
        allowed = ("My answer is yes.", "My answer is no.", "My answer is maybe.")
        return any(option in stripped for option in allowed)

    if inst_id == "detectable_format:number_highlighted_sections":
        target = int(kw.get("num_highlights") or 1)
        bold = re.findall(r"\*\*([^\n*]+)\*\*", text)
        italic = re.findall(r"(?<!\*)\*([^\n*]+)\*(?!\*)", text)
        count = sum(1 for span in bold + italic if span.strip())
        return count >= target

    if inst_id == "detectable_format:multiple_sections":
        splitter = str(kw.get("section_spliter") or kw.get("section_splitter") or "Section")
        target = int(kw.get("num_sections") or 1)
        matches = re.findall(r"\s?" + re.escape(splitter) + r"\s?\d+\s?", text)
        return len(matches) >= target

    if inst_id == "detectable_format:json_format":
        candidate = text.strip()
        for prefix in ("```json", "```JSON", "```"):
            if candidate.startswith(prefix):
                candidate = candidate[len(prefix) :]
                break
        if candidate.endswith("```"):
            candidate = candidate[:-3]
        try:
            json.loads(candidate.strip())
            return True
        except ValueError:
            return False

    if inst_id == "detectable_format:title":
        titles = re.findall(r"<<([^\n]+)>>", text)
        return any(title.strip() for title in titles)

    if inst_id == "combination:two_responses":
        parts = text.split("******")
        valid = []
        for idx, part in enumerate(parts):
            if not part.strip():
                if idx not in (0, len(parts) - 1):
                    return False
            else:
                valid.append(part.strip())
        return len(valid) == 2 and valid[0] != valid[1]

    if inst_id == "combination:repeat_prompt":
        prompt_text = str(kw.get("prompt_to_repeat") or "").strip().lower()
        return text.strip().lower().startswith(prompt_text)

    if inst_id == "startend:end_checker":
        phrase = str(kw.get("end_phrase") or "").strip().strip('"').lower()
        cleaned = text.strip().strip('"').lower()
        return cleaned.endswith(phrase)

    if inst_id == "change_case:capital_word_frequency":
        target = int(kw.get("capital_frequency") or 1)
        relation = str(kw.get("capital_relation") or "at least")
        words = re.findall(r"\w+", text)
        count = sum(1 for w in words if w.isupper())
        return _compare(count, target, relation)

    if inst_id == "change_case:english_capital":
        return text.isupper() and detect_language(text) == "en"

    if inst_id == "change_case:english_lowercase":
        return text.islower() and detect_language(text) == "en"

    if inst_id == "punctuation:no_comma":
        return "," not in text

    if inst_id == "startend:quotation":
        stripped = text.strip()
        return len(stripped) > 1 and stripped[0] == '"' and stripped[-1] == '"'

    raise ValueError(f"Unknown IFEval instruction id: {inst_id}.")


def score_ifeval(item: RetentionItem, answer: str) -> dict:
    """Scores one IFEval response on prompt-level and instruction-level strict accuracy."""
    body = strip_thinking(answer)
    inst_ids = item.meta.get("instruction_id_list", [])
    kwargs_list = item.meta.get("kwargs", [])
    if not inst_ids:
        return {"score": 1.0, "instruction_score": 1.0}
    passed = [
        check_ifeval_instruction(inst_id, kw, body)
        for inst_id, kw in zip(inst_ids, kwargs_list, strict=True)
    ]
    return {
        "score": float(all(passed)),
        "instruction_score": sum(passed) / len(passed),
    }


def score_item(item: RetentionItem, answer: str) -> dict:
    """Dispatches scoring to the benchmark scorer of `item`."""
    if item.bench == "mmlu":
        return score_mmlu(item, answer)
    if item.bench == "gsm8k":
        return score_gsm8k(item, answer)
    if item.bench == "ifeval":
        return score_ifeval(item, answer)
    raise ValueError(f"Unknown retention benchmark: {item.bench}.")


def result_file(cfg: RetentionConfig, bench: str, method: str, shard: int, shards: int) -> Path:
    """Returns the JSONL output path for one retention benchmark, method, and shard."""
    name = f"{method}.{shard}.jsonl" if shards > 1 else f"{method}.jsonl"
    return cfg.out / "retention" / bench / name


def done_all(cfg: RetentionConfig, bench: str, method: str) -> set[str]:
    """Returns finished sample ids for `method` across all shard files of `bench`."""
    return fwem.done_in_dir(cfg.out / "retention" / bench, method)


def load_model(cfg: RetentionConfig) -> tuple[PreTrainedTokenizerBase, FWEMRetentionRunner]:
    """Loads the FWEM checkpoint once and wraps it for base vs empty-memory comparison."""
    tokenizer, runner = fwem.load(cfg.harness(), cfg.model, cfg.revision)
    return tokenizer, FWEMRetentionRunner(runner)


def run(
    cfg: RetentionConfig,
    loaded: Callable[[], tuple[PreTrainedTokenizerBase, RetentionModel]],
    loader: Callable[[str, RetentionConfig], list[RetentionItem]] | None = None,
    shard: int = 0,
    shards: int = 1,
    should_stop: Callable[[], bool] | None = None,
) -> dict[tuple[str, str], int]:
    """Runs unfinished shard samples across all configured retention benchmarks and methods."""
    bad_benches = [b for b in cfg.benchmarks if b not in RETENTION_BENCHMARKS]
    if bad_benches:
        raise ValueError(f"Unknown retention benchmarks: {bad_benches}.")
    bad_methods = [m for m in cfg.methods if m not in RETENTION_METHODS]
    if bad_methods:
        raise ValueError(f"Unknown retention methods: {bad_methods}.")

    load_items = loader or load_benchmark
    paths: dict[tuple[str, str], Path] = {}
    finished: dict[tuple[str, str], set[str]] = {}
    counts: dict[tuple[str, str], int] = {}
    pending: dict[str, list[tuple[RetentionItem, list[str]]]] = {}

    for bench in cfg.benchmarks:
        for method in cfg.methods:
            path = result_file(cfg, bench, method, shard, shards)
            repair(path)
            paths[(bench, method)] = path
            finished[(bench, method)] = done_all(cfg, bench, method)
            counts[(bench, method)] = 0
        items = load_items(bench, cfg)[shard::shards]
        bench_pending = []
        for item in items:
            todo_methods = [m for m in cfg.methods if str(item.id) not in finished[(bench, m)]]
            if todo_methods:
                bench_pending.append((item, todo_methods))
        if bench_pending:
            pending[bench] = bench_pending

    if not pending or (should_stop is not None and should_stop()):
        return counts

    tokenizer, runner = loaded()
    ends = tuple(encode(tokenizer, end)[0] for end in ENDS)
    for bench, entries in pending.items():
        if should_stop is not None and should_stop():
            break
        limit = cfg.max_answer_of(bench)
        for item, todo_methods in entries:
            if should_stop is not None and should_stop():
                break
            prompt = chat(tokenizer, item.messages, thinking=False)
            for method in todo_methods:
                if should_stop is not None and should_stop():
                    break
                start = time.perf_counter()
                out, reads, reads_start, gate_start, ended = runner.generate(
                    prompt, ends, limit, method
                )
                text = tokenizer.decode(out, skip_special_tokens=True)
                elapsed = time.perf_counter() - start
                row = {
                    "id": item.id,
                    "doc": item.id,
                    "task": "",
                    "bin": 0,
                    "distance": 0,
                    "method": method,
                    "question": item.question,
                    "golds": item.golds,
                    "answer": text,
                    "answer_tokens": len(out),
                    "capped": not ended,
                    "reads": reads,
                    "reads_start": reads_start,
                    "gate_start": gate_start,
                    "prompt_tokens": len(prompt),
                    "seconds": elapsed,
                }
                row |= score_item(item, text)
                append_rows(paths[(bench, method)], [row])
                counts[(bench, method)] += 1
                if should_stop is not None and should_stop():
                    break
            if should_stop is not None and should_stop():
                break
    return counts


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    """Atomically writes `rows` to `path` with header `columns`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(buf.getvalue())
    os.replace(tmp, path)


def summarize_and_track(cfg: RetentionConfig | None = None) -> list[dict]:
    """Summarizes all retention shards to `<out>/retention/{summary,retention}.csv`."""
    cfg = cfg or RetentionConfig()
    root = cfg.out / "retention"
    root.mkdir(parents=True, exist_ok=True)
    rows = report.summarize(root, cfg.seed)
    fields = tuple(report.FIELDS)
    _write_csv(root / "summary.csv", fields, rows)
    _write_csv(root / "retention.csv", fields, rows)
    for row in rows:
        score = "--" if row["score"] is None else f"{100 * row['score']:.1f}"
        span = "" if row["low"] is None else f" [{100 * row['low']:.1f}, {100 * row['high']:.1f}]"
        print(
            f"{row['bench']:10} {row['method']:12} {score}{span}  "
            f"n={row['n']} capped={row['capped']}",
            flush=True,
        )
    return rows


def main(cfg: RetentionConfig | None = None) -> None:
    """Runs retention evaluation for this shard and summarizes on single-shard runs."""
    cfg = cfg or RetentionConfig()
    shard, shards = shard_of()
    loader = functools.cache(functools.partial(load_model, cfg))
    stop = False

    def _on_term(_signum: int, _frame: object) -> None:
        nonlocal stop
        stop = True

    installed_term = False
    prev_term = None
    if threading.current_thread() is threading.main_thread():
        prev_term = signal.signal(signal.SIGTERM, _on_term)
        installed_term = True
    try:
        counts = run(cfg, loader, shard=shard, shards=shards, should_stop=lambda: stop)
    finally:
        if installed_term:
            signal.signal(signal.SIGTERM, prev_term)
    for (bench, method), new in sorted(counts.items()):
        print(
            json.dumps({"bench": bench, "method": method, "shard": shard, "new_rows": new}),
            flush=True,
        )
    if stop:
        print(json.dumps({"shard": shard, "stopped": "SIGTERM"}), flush=True)
    elif shards == 1:
        summarize_and_track(cfg)


if __name__ == "__main__":
    main()
