"""Tests of the benchmarks of the harness: small fixtures in the format of each source."""

import json
import re
import subprocess
import sys
import zipfile
from dataclasses import replace
from pathlib import Path

import pytest

from fwem.eval import benchmarks, metrics, prepare, ruler, sources
from fwem.eval.config import DISTANCES, Bench, HarnessConfig, K
from fwem.eval.sample import Sample, read_samples, write_samples


class Words:
    """Stand-in tokenizer: a token is a word or a mark, with the white space before it."""

    pattern = re.compile(r"\s*\w+|\s*[^\w\s]")

    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [self.pattern.findall(text) for text in texts]}


@pytest.fixture
def harness(tmp_path, monkeypatch):
    hub = tmp_path / "hub"

    def hub_file(repo, filename, revision=None):
        return hub / repo / filename

    monkeypatch.setattr(sources, "hub_file", hub_file)
    monkeypatch.setattr(sources, "tokenizer", lambda model, revision: Words())
    return HarnessConfig(data=tmp_path / "data", repos=tmp_path / "repos")


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_benchmarks_import_no_torch():
    # The vLLM venv imports benchmarks.py: no torch and no datasets at module level.
    code = (
        "import sys, fwem.eval.benchmarks; "
        "print([m for m in ('torch', 'datasets') if m in sys.modules])"
    )
    root = Path(__file__).parents[1]
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=root
    )
    assert out.stdout.strip() == "[]"


def test_wanted_takes_union_of_plans():
    # The plan "baselines" has every task at every length of the front page, 100 each.
    ruler_want = benchmarks.wanted("ruler")
    assert ruler_want[("niah_multikey_1", 512 * K)] == 100
    assert ruler_want[("niah_single_1", 32 * K)] == 100
    assert len(ruler_want) == 8 * 7
    babilong_want = benchmarks.wanted("babilong")
    assert babilong_want[("qa1", 8 * K)] == 100
    assert babilong_want[("qa1", 512 * K)] == 100
    assert babilong_want[("qa2", 512 * K)] == 100
    assert next(iter(babilong_want)) == ("qa1", 8 * K)
    # The plan "distance" has 50 samples at each distance; "smoke" has 2 at two of them.
    far = benchmarks.wanted("ruler_distance")
    assert far == {("niah_single_2", 512 * K, d): 50 for d in DISTANCES}
    assert list(far)[0] == ("niah_single_2", 512 * K, 4 * K)


def test_distance_plan_and_its_smoke():
    cfg = HarnessConfig(plan="distance")
    (bench,) = cfg.benches
    assert (bench.name, bench.tasks, bench.lengths, bench.limit) == (
        "ruler_distance",
        ("niah_single_2",),
        (512 * K,),
        50,
    )
    assert bench.distances == DISTANCES == tuple(2**n * K for n in range(2, 10))
    # Every method of `baselines`, greedy, in non-thinking mode, with the budget of RULER.
    assert "fwem" in HarnessConfig.methods
    assert cfg.methods_of(bench) == HarnessConfig.methods
    assert (bench.temperature, bench.thinking, cfg.answer_of(bench)) == (0.0, False, 128)
    (smoke,) = [b for b in replace(cfg, plan="smoke").benches if b.name == "ruler_distance"]
    assert (smoke.distances, smoke.limit) == ((4 * K, 512 * K), 2)
    # The smoke leaves out the long loop of the notes: RULER's smoke runs the same code.
    assert cfg.methods_of(smoke) == tuple(m for m in HarnessConfig.methods if m != "notes")
    assert "fwem" in cfg.methods_of(smoke)


def test_babilong(harness, monkeypatch):
    hub = harness.data.parent / "hub" / sources.BABILONG / "data"
    rows = [
        {
            "input": f" Mary went to the bathroom. Text {i}. ",
            "question": "Where is Mary? ",
            "target": "bathroom",
        }
        for i in range(3)
    ]
    write_json(hub / "qa1" / "1k.json", rows)
    write_json(hub / "qa2" / "2k.json", rows)
    monkeypatch.setattr(benchmarks, "wanted", lambda name: {("qa1", 1024): 2, ("qa2", 2048): 0})
    samples = benchmarks.prepare("babilong", harness)
    assert [s.id for s in samples] == [
        "qa1-1k-000",
        "qa1-1k-001",
        "qa2-2k-000",
        "qa2-2k-001",
        "qa2-2k-002",
    ]
    s = samples[0]
    assert s.meta == {"bin": 1024} and s.question == "Where is Mary?"
    assert s.context == "Mary went to the bathroom. Text 0." and s.length == 9

    system, user = benchmarks.prompt(s, s.context)
    assert system == {"role": "system", "content": "You are a helpful assistant."}
    assert user["content"].startswith("I will give you context with the facts about positions")
    assert user["content"].endswith(
        "<context>\nMary went to the bathroom. Text 0.\n</context>\n\nQuestion: Where is Mary?"
    )
    assert "<context>\n\n</context>" in benchmarks.prompt(s, "")[1]["content"]

    assert benchmarks.score(s, "The most recent location of Mary is bathroom.") == {"score": 1.0}
    assert benchmarks.score(s, "Mary is in the kitchen or the bathroom.")["score"] == 0.0
    assert benchmarks.score(s, "Bathroom. Then the kitchen.")["score"] == 1.0
    assert not benchmarks.judged(s)


def test_babilong_file_with_fewer_rows(harness, monkeypatch, capsys):
    hub = harness.data.parent / "hub" / sources.BABILONG / "data"
    rows = [
        {"input": "Mary went to the hallway.", "question": "Where is Mary?", "target": "hallway"}
    ]
    write_json(hub / "qa1" / "1k.json", rows * 3)
    monkeypatch.setattr(benchmarks, "wanted", lambda name: {("qa1", 1024): 100})
    write_samples(harness.data / "babilong.jsonl", benchmarks.prepare("babilong", harness))
    assert "has 3 samples, not 100" in capsys.readouterr().out
    assert len(benchmarks.load(Bench("babilong", ("qa1",), (1024,), 100), harness)) == 3


class Encoding:
    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size


class Backend:
    def encode_batch_fast(self, texts, add_special_tokens):
        assert add_special_tokens is False
        return [Encoding(len(Words.pattern.findall(text))) for text in texts]


def test_count_uses_backend_of_fast_tokenizer(monkeypatch):
    fast = Words()
    fast.backend_tokenizer = Backend()
    monkeypatch.setattr(sources, "CHARS", 10)
    texts = ["a b c", "d e f g h i", "", "j k."]
    assert sources.count(fast, texts) == sources.count(Words(), texts) == [3, 6, 0, 3]


def test_plan_answer_budgets_and_modes():
    cfg = HarnessConfig()
    budgets = {
        "babilong": 20,
        "ruler": ruler.ANSWER,
        "ruler_distance": ruler.ANSWER,
        "longmemeval_s": 500,
        "longmemeval_m": 500,
        "narrativeqa": 128,
        "longhealth": 2048,
        "quality": 2048,
        "qasper": 2048,
    }
    for plan in ("baselines", "distance", "smoke", "table", "scan", "front", "fwem_ablate"):
        for bench in replace(cfg, plan=plan).benches:
            assert cfg.answer_of(bench) == budgets[bench.name] and not bench.thinking
            assert cfg.model_of(bench) == (cfg.model, cfg.revision)
    base = {bench.name: bench for bench in replace(cfg, plan="baselines").benches}
    assert cfg.methods_of(base["longhealth"]) == (*HarnessConfig.methods, "fwem_doc")
    assert cfg.methods_of(base["quality"]) == ("full", "nodoc", "fwem_doc")
    assert cfg.methods_of(base["qasper"]) == ("full", "nodoc", "fwem_doc")
    repro = {bench.name: bench for bench in replace(cfg, plan="repro").benches}
    assert repro["quality"].thinking and repro["qasper"].thinking
    assert not repro["longhealth"].thinking
    assert {cfg.answer_of(bench) for bench in repro.values()} == {2048}
    assert cfg.model_of(repro["longhealth"]) == (
        "Qwen/Qwen3-4B-Instruct-2507",
        "cdbee75f17c01a7cc42f958dc650907174af0554",
    )


def test_babilong_match_skips_labels_of_question():
    assert metrics.babilong_match(
        "apple", "Fred gave the apple to Bill.", "What did Fred give to Bill?", "qa5"
    )
    assert not metrics.babilong_match("Fred", "Fred", "What did Fred give to Bill?", "qa5")


def test_load_filters_tasks_lengths_limit(harness):
    samples = [
        Sample("babilong", f"{task}-{n}-{i}", "d", "c", "q", ["x"], task=task, meta={"bin": n})
        for task in ("qa1", "qa2")
        for n in (1024, 2048)
        for i in range(3)
    ]
    write_samples(harness.data / "babilong.jsonl", samples)
    assert len(benchmarks.load(Bench("babilong"), harness)) == 12
    picked = benchmarks.load(Bench("babilong", ("qa1",), (2048,), 2), harness)
    assert [s.id for s in picked] == ["qa1-2048-0", "qa1-2048-1"]
    assert len(benchmarks.load(Bench("babilong", lengths=(1024,), limit=1), harness)) == 2


def essay_text(sentences: int) -> str:
    words = ("alpha", "beta", "gamma", "delta", "omega")
    return " ".join(
        f"Line {i} has {words[i % 5]} and {words[(i * 3) % 5]} in it." for i in range(sentences)
    )


@pytest.fixture
def essay():
    return ruler.essay(essay_text(800), Words())


def reserve_of(tok, answer=128):
    def reserve(sample):
        return sources.chat_tokens(tok, benchmarks.prompt(sample, "")) + answer

    return reserve


@pytest.mark.parametrize("task", list(ruler.TASKS))
def test_ruler_fills_length(task, essay):
    tok = Words()
    reserve = reserve_of(tok)
    samples = ruler.generate(task, 2048, 3, 0, tok, essay, reserve)
    spec = ruler.TASKS[task]
    for s in samples:
        target = 2048 - reserve(s)
        assert s.length == sources.count(tok, [s.context])[0]
        assert target - 40 < s.length <= target
        total = sources.chat_tokens(tok, benchmarks.prompt(s, s.context)) + 128
        assert total <= 2048 + 2
        assert len(s.golds) == spec.values * spec.queries
        assert all(s.context.count(gold) == 1 for gold in s.golds)
        assert s.meta["bin"] == 2048 and len(s.meta["depths"]) == spec.keys * spec.values
        assert s.context.count("One of the special magic") >= spec.keys * spec.values
    assert len({s.context for s in samples}) == 3
    again = ruler.generate(task, 2048, 1, 0, tok, essay, reserve)
    assert again[0] == samples[0]
    # The contexts of a batch are counted together: one sample alone is the same.
    assert ruler.sample(task, 2048, 2, 0, tok, essay, reserve) == samples[2]
    assert ruler.generate(task, 2048, 1, 1, tok, essay, reserve)[0].context != samples[0].context


def test_ruler_question_forms(essay):
    tok = Words()
    one = ruler.sample("niah_single_2", 2048, 0, 0, tok, essay, reserve_of(tok))
    assert one.question.startswith("What is the special magic number for ")
    user = benchmarks.prompt(one, one.context)[1]["content"]
    assert user.startswith("A special magic number is hidden within the following text.")
    assert user.endswith("\n" + one.question)
    many = ruler.sample("niah_multiquery", 2048, 0, 0, tok, essay, reserve_of(tok))
    assert many.question.startswith("What are all the special magic numbers for ")
    assert many.question.count(", ") == 3 and ", and " in many.question
    uuids = ruler.sample("niah_multikey_3", 2048, 0, 0, tok, essay, reserve_of(tok))
    assert (
        re.fullmatch(r"[0-9a-f-]{36}", uuids.golds[0])
        and "special magic uuid for" in uuids.question
    )
    noise = ruler.sample("niah_single_1", 2048, 0, 0, tok, essay, reserve_of(tok))
    assert noise.context.count("The grass is green.") > 20


def test_ruler_needle_haystack_hides_one_key(essay):
    tok = Words()
    s = ruler.sample("niah_multikey_2", 2048, 0, 0, tok, essay, reserve_of(tok))
    lines = s.context.split("\n")
    assert len(lines) > 20 and all(
        line.startswith("One of the special magic numbers for ") for line in lines
    )
    key = s.question.split(" for ")[1].split(" mentioned")[0]
    assert sum(f" for {key} is:" in line for line in lines) == 1


def test_ruler_score():
    s = Sample("ruler", "r", "r", "", "q", ["1234567", "7654321"], task="niah_multivalue")
    assert benchmarks.score(s, "They are 1234567 and 7654321.") == {"score": 1.0}
    assert benchmarks.score(s, "It is 1234567.") == {"score": 0.5}


def test_ruler_prepare(harness, monkeypatch):
    monkeypatch.setattr(sources, "pg19", lambda words: essay_text(800))
    monkeypatch.setattr(
        benchmarks,
        "wanted",
        lambda name: {("niah_single_2", 1024): 2, ("niah_multikey_1", 2048): 1},
    )
    samples = benchmarks.prepare("ruler", harness)
    assert [s.id for s in samples] == [
        "niah_single_2-1k-000",
        "niah_single_2-1k-001",
        "niah_multikey_1-2k-000",
    ]
    assert all(s.length > 0 for s in samples)


def test_ruler_distance_puts_the_needle_at_its_distance_from_the_end(essay):
    tok = Words()
    reserve = reserve_of(tok)
    # A sentence of the essay has 9 tokens. 8K tokens do not fit in the context.
    found = {}
    for distance in (1024, 2048, 8192):
        (s,) = ruler.generate("niah_single_2", 4096, 1, 0, tok, essay, reserve, distance=distance)
        found[distance] = s
        name = sources.label(distance)
        assert (s.bench, s.id, s.doc) == ("ruler_distance", f"niah_single_2-4k-{name}-000", s.id)
        assert s.meta["distance"] == distance and "depths" not in s.meta
        assert s.length == sources.count(tok, [s.context])[0] <= 4096 - reserve(s)
        assert s.context.count(s.golds[0]) == 1
        # The tokens of the needle and of the text after it.
        start = s.context.index("One of the special magic number")
        assert sources.count(tok, [s.context[start:]])[0] == s.meta["measured"]
    for distance in (1024, 2048):
        assert distance - 9 < found[distance].meta["measured"] <= distance
    # The largest distance puts the needle first.
    largest = found[8192]
    assert largest.context.startswith("One of the special magic number")
    assert largest.meta["measured"] == largest.length
    # The samples of one index have the same needle at every distance.
    assert len({s.question for s in found.values()}) == 1
    assert len({s.golds[0] for s in found.values()}) == 1
    user = benchmarks.prompt(largest, largest.context)[1]["content"]
    assert user.startswith("A special magic number is hidden within the following text.")
    assert benchmarks.score(largest, f"It is {largest.golds[0]}.") == {"score": 1.0}
    with pytest.raises(ValueError, match="more than one needle"):
        ruler.generate("niah_multikey_1", 4096, 1, 0, tok, essay, reserve, distance=1024)


def test_ruler_distance_prepare_and_load(harness, monkeypatch):
    monkeypatch.setattr(sources, "pg19", lambda words: essay_text(800))
    want = {("niah_single_2", 4096, 1024): 2, ("niah_single_2", 4096, 2048): 1}
    monkeypatch.setattr(benchmarks, "wanted", lambda name: want)
    samples = benchmarks.prepare("ruler_distance", harness)
    ids = ["niah_single_2-4k-1k-000", "niah_single_2-4k-1k-001", "niah_single_2-4k-2k-000"]
    assert [s.id for s in samples] == ids
    assert [s.meta["distance"] for s in samples] == [1024, 1024, 2048]
    write_samples(harness.data / "ruler_distance.jsonl", samples)
    picked = benchmarks.load(Bench("ruler_distance", distances=(2048,)), harness)
    assert [s.id for s in picked] == ids[2:]
    # The limit holds for each distance.
    picked = benchmarks.load(Bench("ruler_distance", limit=1), harness)
    assert [s.id for s in picked] == [ids[0], ids[2]]


def longmemeval_rows():
    late = [
        {"role": "user", "content": "I bought a red car.", "has_answer": True},
        {"role": "assistant", "content": "Nice!"},
    ]
    early = [{"role": "user", "content": "Hello café."}, {"role": "assistant", "content": "Hi."}]
    base = {
        "question_date": "2023/05/30 (Tue) 10:00",
        "haystack_dates": ["2023/05/20 (Sat) 02:21", "2023/05/01 (Mon) 09:00"],
        "haystack_session_ids": ["s2", "s1"],
        "haystack_sessions": [late, early],
        "answer_session_ids": ["s2"],
    }
    return [
        {
            **base,
            "question_id": "q1",
            "question_type": "temporal-reasoning",
            "question": "What color is my car?",
            "answer": "red",
        },
        {
            **base,
            "question_id": "q2_abs",
            "question_type": "multi-session",
            "question": "How many bikes?",
            "answer": 3,
        },
    ]


def test_longmemeval(harness):
    write_json(
        harness.data.parent / "hub" / sources.LONGMEMEVAL / "longmemeval_s_cleaned.json",
        longmemeval_rows(),
    )
    samples = benchmarks.prepare("longmemeval_s", harness)
    first, second = samples
    assert first.bench == "longmemeval_s" and first.doc == "q1"
    assert first.meta == {
        "type": "temporal-reasoning",
        "abstention": False,
        "date": "2023/05/30 (Tue) 10:00",
    }
    assert second.golds == ["3"] and second.meta["abstention"]
    early = json.dumps(
        [{"role": "user", "content": "Hello café."}, {"role": "assistant", "content": "Hi."}]
    )
    assert first.context.startswith(
        f"\n### Session 1:\nSession Date: 2023/05/01 (Mon) 09:00\nSession Content:\n\n{early}\n"
    )
    assert "### Session 2:\nSession Date: 2023/05/20 (Sat) 02:21" in first.context
    assert "has_answer" not in first.context and "\\u00e9" in first.context

    user = benchmarks.prompt(first, first.context)[1]["content"]
    assert user.startswith("I will give you several history chats between you and a user.")
    assert user.endswith(
        "\n\nCurrent Date: 2023/05/30 (Tue) 10:00\nQuestion: What color is my car?\nAnswer:"
    )
    assert benchmarks.judged(first) and benchmarks.score(first, "red") == {}

    judge = benchmarks.judge_prompt(first, "It is red.")
    assert [m["role"] for m in judge] == ["user"]
    assert "off-by-one" in judge[0]["content"]
    assert judge[0]["content"].endswith(
        "Correct Answer: red\n\nModel Response: It is red.\n\n"
        "Is the model response correct? Answer yes or no only."
    )
    abstain = benchmarks.judge_prompt(second, "I do not know.")[0]["content"]
    assert (
        abstain.startswith("I will give you an unanswerable question")
        and "Explanation: 3" in abstain
    )
    assert benchmarks.judge_score("Yes.") == 1.0
    assert benchmarks.judge_score("**yes**") == 1.0
    assert benchmarks.judge_score("<think>yes or no?</think>\nNo") == 0.0
    assert benchmarks.judge_score("<think>\n\n</think>\n\nyes") == 1.0


def test_judge_score_reads_first_verdict():
    # The first "yes" or "no" decides: a later "yes" in an explanation does not count.
    assert benchmarks.judge_score("No. The response does not say yes to the question.") == 0.0
    assert benchmarks.judge_score("Answer: yes") == 1.0
    # A thought that the budget of the judge cuts: no verdict.
    assert benchmarks.judge_score("<think>The question asks me to answer yes or no") == 0.0
    assert benchmarks.judge_score("<think>Is it yes?</think>") == 0.0
    assert benchmarks.judge_score("yesterday") == 0.0
    assert benchmarks.judge_score("") == 0.0


def compaction_data(root: Path) -> None:
    article = {"article_id": "1", "article": " Text one. ", "title": "T"}
    rows = [
        {
            **article,
            "questions": [
                {
                    "question": "Q1?",
                    "options": ["a", "b", "c", "d"],
                    "gold_label": 2,
                    "question_unique_id": "1_A_1",
                }
            ],
        },
        {
            **article,
            "questions": [
                {
                    "question": "Q2?",
                    "options": ["a", "b", "c", "d"],
                    "gold_label": 4,
                    "question_unique_id": "1_B_1",
                }
            ],
        },
        {
            "article_id": "2",
            "article": "Text two.",
            "questions": [
                {
                    "question": "Q3?",
                    "options": ["w", "x", "y", "z"],
                    "gold_label": 1,
                    "question_unique_id": "2_A_1",
                }
            ],
        },
    ]
    (root / "data").mkdir(parents=True)
    (root / "data" / sources.QUALITY).write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    patients = {}
    for p in range(6):
        pid = f"patient_{p + 1:02d}"
        question = {f"answer_{c}": f"{c}{p}" for c in "abcde"}
        question.update(
            {
                "No": 0,
                "question": f"What does {pid} have?",
                "correct": "c" + str(p) if p else "none",
            }
        )
        patients[pid] = {
            "texts": {"text_0": f"Note of {pid}.", "text_1": "More."},
            "name": f"Name{p}",
            "birthday": "1970-01-01",
            "diagnosis": "flu",
            "questions": [question],
        }
    write_json(root / "data" / sources.LONGHEALTH, patients)

    def answer(**kw):
        base = {
            "unanswerable": False,
            "yes_no": None,
            "extractive_spans": [],
            "free_form_answer": "",
            "evidence": [],
        }
        return {"answer": {**base, **kw}, "annotation_id": "a", "worker_id": "w"}

    paper = {
        "title": "P",
        "abstract": "Abstract.",
        "full_text": [
            {"section_name": "Intro", "paragraphs": ["Para one.", "Para two."]},
            {"section_name": None, "paragraphs": ["Para three."]},
        ],
        "qas": [
            {
                "question": "What is it?",
                "question_id": "x1",
                "answers": [
                    answer(unanswerable=True),
                    answer(yes_no=True),
                    answer(extractive_spans=["span a", "span b"]),
                    answer(free_form_answer=" free "),
                ],
            },
            {"question": "Empty?", "question_id": "x2", "answers": [answer()]},
        ],
    }
    write_json(root / "data" / sources.QASPER, {"2001.00001": paper})


def test_quality(harness, monkeypatch):
    compaction_data(harness.repos / "compaction")
    samples = benchmarks.prepare("quality", harness)
    assert [s.id for s in samples] == ["1_A_1", "1_B_1", "2_A_1"]
    assert [s.doc for s in samples] == ["quality_1", "quality_1", "quality_2"]
    assert (
        samples[0].context == "Text one."
        and samples[0].golds == ["B"]
        and samples[1].golds == ["D"]
    )
    assert samples[0].length == samples[1].length == 3
    monkeypatch.setattr(sources, "QUALITY_ARTICLES", 1)
    assert len(sources.quality(harness.repos / "compaction")) == 2

    s = samples[0]
    # As in compaction: the document and the question are two user turns.
    system, document, question = benchmarks.prompt(s, s.context)
    assert (
        system["content"]
        == "You are a helpful assistant. Answer a question based on the provided context."
    )
    assert document == {"role": "user", "content": "Text one."}
    options = "Q1?\n\nA. a\nB. b\nC. c\nD. d\n\n"
    direct = (
        "Please think step by step very briefly and then, on a new line, respond with the letter "
        "(A, B, C, or D) of the correct option. If you are not sure, still make a guess."
    )
    assert question == {"role": "user", "content": options + direct}
    thinking = (
        "Please think very briefly and then respond with **only** the letter (A, B, C, or D) "
        "of the correct option. If you are not sure, still make a guess."
    )
    assert benchmarks.prompt(s, s.context, thinking=True)[2]["content"] == options + thinking
    # No document: the turn of the document is empty, as in no_context of compaction.
    assert benchmarks.prompt(s, "")[1:] == [{"role": "user", "content": ""}, question]

    assert benchmarks.score(s, "B") == {"score": 1.0, "parsed": 1.0}
    assert benchmarks.score(s, "Thinking briefly.\nThe answer is: **B**.")["score"] == 1.0
    assert benchmarks.score(s, "The text says so.\n\nB") == {"score": 1.0, "parsed": 1.0}
    assert benchmarks.score(s, "<think>\nA or B?\n</think>\n\nB")["score"] == 1.0
    # A thought that the budget cuts gives no letter.
    assert benchmarks.score(s, "<think>\nIt is B") == {"score": 0.0, "parsed": 0.0}
    assert benchmarks.score(s, "C") == {"score": 0.0, "parsed": 1.0}
    assert benchmarks.score(s, "I am not sure") == {"score": 0.0, "parsed": 0.0}


def test_parse_choice():
    assert metrics.parse_choice("<think>A or B", 4) is None
    assert metrics.parse_choice("<think>maybe A</think>\nC", 4) == 3
    assert metrics.parse_choice("so the correct option is d.", 4) == 4
    assert metrics.parse_choice("Option (B) fits.", 4) == 2
    assert metrics.parse_choice("E", 4) is None


def test_longhealth(harness, capsys):
    compaction_data(harness.repos / "compaction")
    samples = benchmarks.prepare("longhealth", harness)
    assert len(samples) == 5 and {s.doc for s in samples} == {"longhealth_group_00_patients_01-05"}
    s = samples[1]
    assert (
        s.id == "patient_02_q0" and s.golds == ["C"] and s.options == ["a1", "b1", "c1", "d1", "e1"]
    )
    assert s.question == (
        "Please answer the question below about the following patient: ID patient_02, "
        "Name: Name1, Birthday: 1970-01-01, Diagnosis: flu\n\nWhat does patient_02 have?"
    )
    assert s.context.startswith(
        "<text_0>\nNote of patient_01.\n</text_0>\n\n<text_1>\nMore.\n</text_1>\n\n<text_0>"
    )
    assert "patient_06" not in s.context
    assert samples[0].golds == ["A"] and "no option is the answer" in capsys.readouterr().out
    system, document, question = benchmarks.prompt(s, s.context)
    assert document["content"] == s.context
    assert question["content"].startswith(s.question + "\n\nA. a1\nB. b1")
    assert "(A, B, C, D, or E)" in question["content"]


def test_qasper(harness):
    compaction_data(harness.repos / "compaction")
    (s,) = benchmarks.prepare("qasper", harness)
    assert s.id == "qasper_2001.00001_x1" and s.doc == "qasper_2001.00001"
    assert s.golds == ["Unanswerable", "Yes", "span a, span b", "free"]
    assert s.context == "Abstract.\n\n## Intro\n\nPara one.\n\nPara two.\n\nPara three."
    system, document, question = benchmarks.prompt(s, s.context)
    assert document["content"] == s.context
    assert question["content"] == (
        "What is it?\n\nAnswer as briefly as possible. Give only the answer, no explanation."
    )
    assert benchmarks.prompt(s, s.context, thinking=True)[2] == question
    assert benchmarks.score(s, "yes") == {"score": 1.0}
    # "the span b" has the words "span b"; "span a, span b" has "span span b".
    assert benchmarks.score(s, "<think>hmm</think>The span b.")["score"] == pytest.approx(0.8)


def test_narrativeqa(harness):
    path = harness.data.parent / "hub" / sources.LONGBENCH[0] / "data.zip"
    path.parent.mkdir(parents=True)
    rows = [
        {
            "input": "Who is Tom?",
            "context": "Tom is a boy.",
            "answers": ["A boy", "a child"],
            "length": 4,
            "dataset": "narrativeqa",
            "language": "en",
            "all_classes": None,
            "_id": "n1",
        },
        {
            "input": "What is Tom?",
            "context": "Tom is a boy.",
            "answers": ["boy"],
            "length": 4,
            "dataset": "narrativeqa",
            "language": "en",
            "all_classes": None,
            "_id": "n2",
        },
    ]
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("data/narrativeqa.jsonl", "\n".join(json.dumps(r) for r in rows) + "\n")
    first, second = benchmarks.prepare("narrativeqa", harness)
    assert first.doc == second.doc and first.doc.startswith("narrativeqa_")
    user = benchmarks.prompt(first, first.context)[1]["content"]
    assert "\n\nStory: Tom is a boy.\n\nNow, answer the question" in user
    assert user.endswith("\n\nQuestion: Who is Tom?\n\nAnswer:")
    assert benchmarks.score(first, "The boy.") == {"score": 1.0}
    assert benchmarks.score(first, "a small child")["score"] == pytest.approx(2 / 3)


def test_prepare_refuses_repeated_ids(harness, monkeypatch):
    twin = Sample("narrativeqa", "same", "d", "text", "q", ["a"])
    monkeypatch.setattr(sources, "narrativeqa", lambda: [twin, twin])
    with pytest.raises(ValueError, match="repeat"):
        benchmarks.prepare("narrativeqa", harness)


def test_prepare_main_skips_existing(harness, monkeypatch):
    monkeypatch.setattr(benchmarks, "BENCHMARKS", ("quality", "qasper"))
    made = []

    def build(name, config):
        made.append(name)
        return [Sample(name, "a", "d", "text", "q", ["x"], length=1)]

    monkeypatch.setattr(benchmarks, "prepare", build)
    write_samples(harness.data / "quality.jsonl", [])
    # The plan "scan" has neither benchmark: no file.
    prepare.main(replace(harness, plan="scan"))
    assert made == []
    prepare.main(replace(harness, plan="table"))
    assert made == ["qasper"]
    assert [s.id for s in read_samples(harness.data / "qasper.jsonl")] == ["a"]
    assert sorted(p.name for p in harness.data.iterdir()) == ["qasper.jsonl", "quality.jsonl"]


def test_strip_thinking_keeps_the_text_of_a_thought_that_does_not_end():
    # As in compaction: a cut thought keeps the whole text, so a score reads it.
    assert metrics.strip_thinking("<think>\nthe value is 42 because") == (
        "<think>\nthe value is 42 because"
    )
    assert metrics.strip_thinking("<think>\nwhy\n</think>\n\nB") == "B"
    assert metrics.strip_thinking("B") == "B"
    s = Sample("ruler", "r", "r", "", "q", ["1234567"], task="niah_single_2")
    assert benchmarks.score(s, "<think>\nIt is 1234567, I think") == {"score": 1.0}
    # A choice and the verdict of the judge keep their own rule: no answer.
    assert metrics.parse_choice("<think>\nIt is B", 4) is None
    assert benchmarks.judge_score("<think>yes, it is right") == 0.0


@pytest.mark.parametrize("reader", [sources.quality, sources.longhealth, sources.qasper])
def test_compaction_sources_missing_clone_error(reader, tmp_path):
    missing = tmp_path / "compaction"
    with pytest.raises(FileNotFoundError) as exc:
        reader(missing)
    msg = str(exc.value)
    assert sources.COMPACTION_REPO in msg
    assert "HarnessConfig.repos" in msg
    assert "FWEM_REPOS" in msg
