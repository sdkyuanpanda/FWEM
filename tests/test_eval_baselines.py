"""The baselines that are prompts (fwem/eval/baselines.py), BM25, and the judge.

No vLLM and no network: a tokenizer with one token per character, a stand-in engine, and
stand-ins for the functions of fwem/eval/benchmarks.py.
"""

import json
import math
import re
import sys
import types

import pytest

from fwem.eval import baselines, benchmarks, config, judge
from fwem.eval.baselines import GREEDY, NATIVE, THINK, YARN, Output, Pass
from fwem.eval.bm25 import rank, scores, words
from fwem.eval.config import Bench, HarnessConfig
from fwem.eval.sample import Sample, append_rows, read_rows

# Notes of the tests: a step gives back its fields, so a stand-in engine can read them.
NOTES = {
    "write": "W[{notes}][{part}]",
    "ask": "A[{question}][{notes}][{part}]",
    "empty": "-",
    "context": "N[{notes}]R[{recent}]",
}
BACKBONE = Pass(HarnessConfig.model, HarnessConfig.revision, NATIVE)
OTHER = "org/other-lm"


class Chars:
    """Stand-in tokenizer: one token per character. A thinking prompt opens a thought."""

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(map(chr, ids))

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt
        start = THINK if enable_thinking else ""
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<a>" + start


TOK = Chars()


class Engine:
    """Stand-in engine. It keeps the text of the prompts, the limit, and the sampling.

    An output has one token per character. It stops at the limit: a reply of `limit`
    characters or more is cut there, and it is capped.
    """

    def __init__(self):
        self.calls = []
        self.samplings = []

    def __call__(self, prompts, limit, sampling):
        texts = [TOK.decode(ids) for ids in prompts]
        self.calls.append((texts, limit))
        self.samplings.append(sampling)
        replies = [self.reply(text) for text in texts]
        return [Output(r[:limit], min(len(r), limit), len(r) >= limit) for r in replies]

    def reply(self, text):
        if not text.startswith(("<user>W[", "<user>A[")):
            return "ans"
        # A step of the notes: the old notes and then the part, in the last two brackets.
        *_, notes, part = re.findall(r"\[(.*?)\]", text, re.DOTALL)
        return ("" if notes == "-" else notes) + f"<{part}>"

    def prompts(self):
        return [text for texts, _ in self.calls for text in texts]


def sample(name, context, doc=None, question="q", **more):
    return Sample("toy", name, doc or name, context, question, ["ans"], length=len(context), **more)


def prompt(sample, context, *, thinking=False):
    mark = "T" if thinking else ""
    return [{"role": "user", "content": f"{context}|{sample.question}{mark}"}]


@pytest.fixture
def harness(monkeypatch, tmp_path):
    """Returns a function that makes a plan of benchmarks with the given samples.

    `benches` are the fields of more benchmarks of the plan, each with the same samples.
    """
    monkeypatch.setattr(benchmarks, "prompt", prompt)
    monkeypatch.setattr(benchmarks, "score", lambda s, answer: {"score": float(answer in s.golds)})
    monkeypatch.setattr(baselines, "NOTES", NOTES)

    def make(samples, methods, bench=None, benches=(), **fields):
        plan = (Bench("toy", methods=methods, **(bench or {})),)
        plan += tuple(Bench(**more) for more in benches)
        monkeypatch.setitem(config.PLANS, "toy", lambda: plan)
        monkeypatch.setattr(benchmarks, "load", lambda bench, cfg: list(samples))
        return HarnessConfig(plan="toy", out=tmp_path, **fields)

    return make


def rows(cfg, method, bench="toy"):
    return read_rows(cfg.out / "toy" / bench / f"{method}.jsonl")


def test_window_keeps_the_last_tokens(harness):
    cfg = harness([sample("a", "0123456789abcdefghij")], ("window",), window=10)
    assert baselines.window(cfg, TOK, sample("b", "abc")) == "abc"
    engine = Engine()
    baselines.run(cfg, BACKBONE, TOK, engine)
    assert engine.calls == [(["<user>abcdefghij|q<a>"], cfg.max_answer)]


def test_nodoc_gives_no_context(harness):
    cfg = harness([sample("a", "0123456789")], ("nodoc",))
    engine = Engine()
    baselines.run(cfg, BACKBONE, TOK, engine)
    assert engine.prompts() == ["<user>|q<a>"]


def test_rag_takes_the_best_passages_in_text_order_within_the_budget(harness):
    # Six passages of 10 tokens, then 20 tokens of recent text.
    old = "".join(f"the {word}".ljust(10) for word in ("fox", "cat", "owl", "dog", "elk", "bee"))
    recent = "and then night came."
    one = sample("a", old + recent, question="Where are the owl and the bee?")
    cfg = harness([one], ("rag",), window=40, retrieved=0.5, passage=10, overlap=0)
    # 20 tokens of passages: the owl and the bee. The bee touches the recent text.
    assert baselines.rag(cfg, TOK, one) == "the owl   " + baselines.GAP + "the bee   " + recent
    # A budget of one passage takes the first of the two that tie.
    cfg = harness([one], ("rag",), window=30, retrieved=1 / 3, passage=10, overlap=0)
    assert baselines.rag(cfg, TOK, one) == "the owl   " + baselines.GAP + recent
    # An input that fits in the window is the whole input, also with overlaps.
    short = sample("b", "the owl sat on the bee. then night came.")
    for overlap in (0, 3):
        cfg = harness([short], ("rag",), window=40, retrieved=0.5, passage=8, overlap=overlap)
        assert baselines.rag(cfg, TOK, short) == short.context


def test_rag_query_has_the_options(harness):
    old = "".join(f"the {word}".ljust(10) for word in ("fox", "cat", "owl"))
    one = sample("a", old + "x" * 10, question="Which one?", options=["A. cat", "B. elk"])
    cfg = harness([one], ("rag",), window=20, retrieved=0.5, passage=10, overlap=0)
    assert baselines.rag(cfg, TOK, one) == "the cat   " + baselines.GAP + "x" * 10


def test_rag_passages_overlap_so_a_needle_at_a_boundary_is_whole(harness):
    # 24 old tokens, then 10 recent ones. The needle "owl is 42" is at tokens 6 to 14: the
    # boundary at token 10 of passages with no overlap cuts it.
    recent = "x" * 10
    one = sample("a", "zz zz " + "owl is 42" + " yy yy yy" + recent, question="What is owl?")
    cfg = harness([one], ("rag",), window=20, retrieved=0.5, passage=10, overlap=4)
    # Passages of 10 tokens every 6 tokens: the one at token 6 has the needle whole.
    assert baselines.passages(cfg, 24) == [(0, 10), (6, 16), (12, 22), (18, 24)]
    assert baselines.rag(cfg, TOK, one) == "owl is 42 " + baselines.GAP + recent
    # No overlap: the passage with the key has no value.
    cfg = harness([one], ("rag",), window=20, retrieved=0.5, passage=10, overlap=0)
    assert baselines.rag(cfg, TOK, one) == "zz zz owl " + baselines.GAP + recent
    assert baselines.passages(cfg, 0) == []
    with pytest.raises(ValueError, match="overlap"):
        baselines.passages(harness([one], ("rag",), passage=10, overlap=10), 24)


def test_rag_budget_counts_the_tokens_of_the_merged_passages(harness):
    # The first two passages have "owl" (tokens 6 to 9): together they hold 16 tokens.
    old = "ab cd " + "owl " + "ef gh " + "ij kl mn"
    recent = "x" * 16
    one = sample("a", old + recent, question="owl")
    cfg = harness([one], ("rag",), window=32, retrieved=0.5, passage=10, overlap=4)
    assert baselines.passages(cfg, 24) == [(0, 10), (6, 16), (12, 22), (18, 24)]
    # A budget of 16 holds both, as one text. Their lengths add up to 20.
    assert baselines.rag(cfg, TOK, one) == old[:16] + baselines.GAP + recent
    # A budget of 15 holds the first only.
    cfg = harness([one], ("rag",), window=30, retrieved=0.5, passage=10, overlap=4)
    assert baselines.rag(cfg, TOK, one) == old[:10] + baselines.GAP + "x" * 15


def test_merge_joins_spans_that_overlap_or_touch():
    assert baselines.merge([(5, 8), (0, 3), (3, 5), (9, 9), (10, 12)]) == [(0, 8), (10, 12)]
    assert baselines.merge([(6, 16), (0, 10), (24, 30), (20, 25), (2, 4)]) == [(0, 16), (20, 30)]


def test_bm25_ranks_rare_words_counts_and_short_passages_first():
    assert words("The Owl, the owl_2!") == ["the", "owl", "the", "owl_2"]
    # One passage of two has the word: idf log 2, and the length is the mean.
    assert scores(["owl", "cat"], "owl") == pytest.approx([math.log(2), 0.0])
    # The rare word first. A tie keeps the order of the text.
    assert rank(["a owl", "a cat", "a dog", "a cat"], "a cat owl") == [0, 1, 3, 2]
    # The same length: more of the word first. The same count: the short passage first.
    assert rank(["owl cat dog", "owl owl cat"], "owl") == [1, 0]
    assert rank(["owl " + "x " * 10, "owl"], "owl") == [1, 0]
    # A word of the query two times counts one time.
    assert scores(["owl", "cat"], "owl owl") == scores(["owl", "cat"], "owl")
    assert scores([], "owl") == [] and scores(["", ""], "owl") == [0.0, 0.0]


def test_notes_read_the_old_text_in_parts_oldest_first(harness):
    one = sample("a", "abcdefghijklmnopqrstuvwxyz0123")
    cfg = harness([one], ("notes",), window=10, write=8, notes=40)
    engine = Engine()
    baselines.run(cfg, BACKBONE, TOK, engine)
    # Parts of 8 tokens of the 20 before the window, each step with the notes so far.
    steps = ["W[-][abcdefgh]", "W[<abcdefgh>][ijklmnop]", "W[<abcdefgh><ijklmnop>][qrst]"]
    answer = "N[<abcdefgh><ijklmnop><qrst>]R[uvwxyz0123]|q"
    assert engine.calls == [
        *[([f"<user>{text}<a>"], 40) for text in steps],
        ([f"<user>{answer}<a>"], cfg.max_answer),
    ]
    (row,) = rows(cfg, "notes")
    assert row["prompt_tokens"] == len(f"<user>{answer}<a>")
    assert (row["notes_tokens"], row["notes_capped"]) == (len("<abcdefgh><ijklmnop><qrst>"), 0)
    assert (row["answer_tokens"], row["capped"]) == (3, False)
    # The state of the batch goes when its rows are written.
    assert not (cfg.out / "toy" / "toy" / "notes.state").exists()


def test_rows_count_the_answers_and_the_notes_that_stop_at_their_budget(harness):
    one = sample("a", "abcdefghijklmnopqrstuvwxyz0123")
    cfg = harness([one], ("notes",), {"max_answer": 2}, window=10, write=8, notes=12)
    engine = Engine()
    baselines.run(cfg, BACKBONE, TOK, engine)
    # Steps 2 and 3 write 20 and 18 tokens of notes: both stop at 12.
    assert engine.calls[2][0] == ["<user>W[<abcdefgh><i][qrst]<a>"]
    (row,) = rows(cfg, "notes")
    assert (row["notes_tokens"], row["notes_capped"]) == (12, 2)
    assert (row["answer"], row["answer_tokens"], row["capped"]) == ("an", 2, True)


def test_notes_of_a_short_input_are_the_input(harness):
    cfg = harness([sample("a", "abcdefgh")], ("notes",), window=10, write=4)
    engine = Engine()
    baselines.run(cfg, BACKBONE, TOK, engine)
    assert engine.calls == [(["<user>abcdefgh|q<a>"], cfg.max_answer)]


def test_notes_are_made_once_per_doc_and_in_one_call_per_step(harness):
    long, short = "abcdefghijklmnopqrstuvwxyz0123", "abcdefghijklmnopqrstuv"
    samples = [
        sample("a1", long, "A", "qa1"),
        sample("a2", long, "A", "qa2"),
        sample("b", short, "B", "qb"),
    ]
    cfg = harness(samples, ("notes",), window=10, write=8, notes=7)
    engine = Engine()
    baselines.run(cfg, BACKBONE, TOK, engine)
    # Doc A has three parts, doc B two: step n of both in one call, and then the answers.
    assert [len(texts) for texts, _ in engine.calls] == [2, 2, 1, 3]
    assert not any("qa" in text for texts, _ in engine.calls[:3] for text in texts)
    assert {row["id"] for row in rows(cfg, "notes")} == {"a1", "a2", "b"}


def test_notes_with_the_question_are_made_for_each_sample(harness):
    long = "abcdefghijklmnopqrstuvwxyz0123"
    samples = [sample("a1", long, "A", "qa1"), sample("a2", long, "A", "qa2", options=["x"])]
    cfg = harness(samples, ("notes",), window=10, write=8, notes=7, notes_question=True)
    engine = Engine()
    baselines.run(cfg, BACKBONE, TOK, engine)
    assert [len(texts) for texts, _ in engine.calls] == [2, 2, 2, 2]
    first = sorted(engine.calls[0][0])
    assert first == ["<user>A[qa1][-][abcdefgh]<a>", "<user>A[qa2\nx][-][abcdefgh]<a>"]


def test_notes_go_on_after_the_last_step_of_a_stop(harness):
    long, short = "abcdefghijklmnopqrstuvwxyz0123", "abcdefghijklmnopqrstuv"
    samples = [sample("a", long, "A"), sample("b", short, "B")]
    cfg = harness(samples, ("notes",), window=10, write=8, notes=40)
    whole = Engine()
    baselines.run(cfg, BACKBONE, TOK, whole)
    expected = rows(cfg, "notes")
    (cfg.out / "toy" / "toy" / "notes.jsonl").unlink()

    class StopError(Exception):
        pass

    class Stopping(Engine):
        def __call__(self, prompts, limit, sampling):
            if len(self.calls) == 2:
                raise StopError
            return super().__call__(prompts, limit, sampling)

    with pytest.raises(StopError):
        baselines.run(cfg, BACKBONE, TOK, Stopping())
    state = cfg.out / "toy" / "toy" / "notes.state"
    saved = json.loads(state.read_text())["readers"]
    assert saved == {
        "A": {"steps": 2, "notes": "<abcdefgh><ijklmnop>", "tokens": 20, "capped": 0},
        "B": {"steps": 2, "notes": "<abcdefgh><ijkl>", "tokens": 16, "capped": 0},
    }
    engine = Engine()
    baselines.run(cfg, BACKBONE, TOK, engine)
    # Only the third step of doc A, and then the answers.
    assert [len(texts) for texts, _ in engine.calls] == [1, 2]
    assert engine.calls[0][0] == ["<user>W[<abcdefgh><ijklmnop>][qrst]<a>"]
    assert [row["answer"] for row in rows(cfg, "notes")] == [row["answer"] for row in expected]
    assert {row["id"]: row["notes_tokens"] for row in rows(cfg, "notes")} == {"a": 26, "b": 16}
    assert not state.exists()
    # A state of other settings is not read.
    cfg.notes = 9
    state.write_text(json.dumps({"sign": baselines.sign(cfg) | {"notes": 7}, "readers": saved}))
    assert baselines.load_state(cfg, state) == {}


def test_notes_prompts_have_their_fields():
    real = baselines.NOTES
    fields = {"notes": "N1", "part": "P1", "words": 512, "question": "Q1"}
    write = real["write"].format(**fields)
    assert "N1" in write and "P1" in write and "512" in write and "Q1" not in write
    ask = real["ask"].format(**fields)
    assert all(text in ask for text in ("N1", "P1", "512", "Q1"))
    context = real["context"].format(notes="N1", recent="R1")
    assert context.index("N1") < context.index("R1")
    assert real["empty"]


def yarn(factor):
    return BACKBONE._replace(kind=YARN, factor=factor)


def test_yarn_factor_is_the_smallest_that_holds_the_prompt_and_its_answer():
    cfg = HarnessConfig()
    assert cfg.yarn == (2.0, 4.0) and cfg.full_limit == cfg.longest == 1010000
    assert [cfg.yarn_limit(f) for f in (1.0, 2.0, 4.0)] == [262144, 524288, 1010000]
    tokens = (262144, 262145, 524288, 524289, 1010000, 2000000)
    assert [cfg.factor_of(n) for n in tokens] == [1.0, 2.0, 2.0, 4.0, 4.0, 4.0]
    # No YaRN: full context is cut to the native window.
    cfg = HarnessConfig(yarn=())
    assert cfg.factor_of(300000) == 1.0 and cfg.full_limit == 262144


def test_full_runs_each_prompt_in_the_smallest_engine_that_holds_it(harness):
    # The prompt of a context of n tokens has n + 11 tokens: "<user>", "|q", and "<a>". With
    # the answer: 46 tokens (native), 66 (factor 1.5), 86 and 116 (factor 2, cut to 95).
    tail = "".join(chr(ord("A") + n % 26) for n in range(100))
    names = ("short", "mid", "long", "cut")
    contexts = ("s" * 30, "m" * 50, "l" * 70, tail)
    samples = [sample(name, text) for name, text in zip(names, contexts, strict=True)]
    # Limits of the engines: 50 tokens, 75 with factor 1.5, and 95 (not 100) with factor 2.
    fields = {"native": 50, "yarn": (2.0, 1.5), "longest": 95, "max_answer": 5, "window": 10}
    cfg = harness(samples, ("full", "window"), **fields)
    jobs = baselines.passes(cfg)
    assert jobs == [BACKBONE, yarn(1.5), yarn(2.0)]
    assert [baselines.limit_of(cfg, job) for job in jobs] == [50, 75, 95]
    factors = [baselines.factor_of(cfg, BACKBONE, [0] * n, 5) for n in (45, 46, 70, 71)]
    assert factors == [1.0, 1.5, 1.5, 2.0]
    engines = {job: Engine() for job in jobs}
    for job in jobs:
        baselines.run(cfg, job, TOK, engines[job])
        assert all(limit == 5 for _, limit in engines[job].calls)
    # Each YaRN engine answers only the prompts of full context of its factor.
    assert engines[yarn(1.5)].prompts() == ["<user>" + "m" * 50 + "|q<a>"]
    assert sorted(engines[yarn(2.0)].prompts()) == sorted(
        ["<user>" + "l" * 70 + "|q<a>", "<user>" + tail[21:] + "|q<a>"]
    )
    found = {row["id"]: row for row in rows(cfg, "full")}
    assert [found[name]["engine"] for name in names] == [NATIVE, YARN, YARN, YARN]
    assert [found[name]["factor"] for name in names] == [1.0, 1.5, 2.0, 2.0]
    assert [found[name]["cut"] for name in names] == [0, 0, 0, 21]
    assert found["cut"]["prompt_tokens"] + cfg.max_answer == cfg.longest
    window = rows(cfg, "window")
    assert len(window) == 4
    assert {(row["engine"], row["factor"]) for row in window} == {(NATIVE, 1.0)}


def test_a_pass_builds_no_prompt_for_an_input_longer_than_its_engine(harness, monkeypatch):
    samples = [sample("mid", "m" * 44), sample("long", "l" * 46), sample("huge", "h" * 80)]
    cfg = harness(samples, ("full",), native=50, yarn=(1.5, 2.0), longest=95, max_answer=5)
    built = []

    def spy(sample, context, *, thinking=False):
        built.append(sample.id)
        return prompt(sample, context, thinking=thinking)

    monkeypatch.setattr(benchmarks, "prompt", spy)
    baselines.run(cfg, BACKBONE, TOK, Engine())
    # "mid" is near the limit: its prompt is built, and it goes to YaRN.
    assert built == ["mid"] and rows(cfg, "full") == []
    built.clear()
    baselines.run(cfg, yarn(1.5), TOK, Engine())
    # The input of "huge" alone does not fit in 75 tokens with its answer.
    assert built == ["mid", "long"]
    assert {row["id"]: row["factor"] for row in rows(cfg, "full")} == {"mid": 1.5, "long": 1.5}
    built.clear()
    # The last engine builds every prompt that is left, and cuts it to fit.
    baselines.run(cfg, yarn(2.0), TOK, Engine())
    assert built[0] == "huge" and rows(cfg, "full")[-1]["factor"] == 2.0


def test_the_answer_has_the_mode_budget_and_sampling_of_its_bench(harness):
    long = "abcdefghijklmnopqrstuvwxyz0123"
    bench = {"thinking": True, "max_answer": 9, "temperature": 0.6, "top_p": 0.9, "top_k": 20}
    cfg = harness([sample("a", long)], ("notes",), bench, window=10, write=8, notes=7)
    engine = Engine()
    baselines.run(cfg, BACKBONE, TOK, engine)
    # The steps of the notes are greedy and in non-thinking mode.
    assert all(not text.endswith(THINK) for texts, _ in engine.calls[:-1] for text in texts)
    assert engine.samplings[:-1] == [GREEDY] * 3
    # The answer: the thinking prompt of the bench, its budget, and its sampling.
    (answer,), limit = engine.calls[-1]
    assert answer.endswith(f"|qT<a>{THINK}") and limit == 9
    assert engine.samplings[-1] == (0.6, 0.9, 20)
    # The template opened the thought: the answer is the whole turn.
    assert rows(cfg, "notes")[0]["answer"] == THINK + "ans"


def test_passes_give_each_lm_its_engines(harness):
    other = {"name": "other", "methods": ("full", "nodoc"), "model": OTHER}
    cfg = harness([], ("full", "window", "stream"), benches=[other, other | {"name": "o2"}])
    assert baselines.passes(cfg) == [BACKBONE, yarn(2.0), yarn(4.0), Pass(OTHER, None, NATIVE)]
    # No full context on the backbone: no YaRN pass. No method of this script: no pass.
    cfg = harness([], ("window",), benches=[{"name": "s", "methods": ("stream",), "model": OTHER}])
    assert baselines.passes(cfg) == [BACKBONE]


def test_another_lm_answers_its_benches_only_and_cuts_full_context_to_its_window(
    harness, monkeypatch
):
    monkeypatch.setattr(baselines, "context", lambda model, revision: 40)
    other = {"name": "other", "methods": ("full",), "model": OTHER, "max_answer": 4}
    tail = "".join(chr(ord("a") + n % 26) for n in range(60))
    cfg = harness([sample("long", tail)], ("full",), benches=[other], native=50)
    job = Pass(OTHER, None, NATIVE)
    assert baselines.limit_of(cfg, job) == 40 and baselines.longest_of(cfg, job) == 40
    engine = Engine()
    baselines.run(cfg, job, TOK, engine)
    # Only its own bench: no rows of the bench of the backbone.
    assert not (cfg.out / "toy" / "toy").exists()
    (row,) = rows(cfg, "full", "other")
    assert row["engine"] == NATIVE and row["factor"] == 1.0
    assert row["prompt_tokens"] + 4 == 40 and row["cut"] > 0
    # Its limit is the native window if that is shorter.
    monkeypatch.setattr(baselines, "context", lambda model, revision: 400)
    assert baselines.limit_of(cfg, job) == 50


def test_a_pass_loads_its_engine_at_its_first_call_only(harness, monkeypatch):
    built = []

    def engine(cfg, job, stop):
        built.append(job)
        return Engine()

    monkeypatch.setattr(baselines, "engine", engine)
    monkeypatch.setattr(baselines.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: TOK)
    samples = [sample("short", "s" * 30), sample("long", "l" * 60)]
    cfg = harness(samples, ("full",), native=50, longest=80, max_answer=5)
    # The engine of factor 4 has no prompt: "long" fits in the 80 tokens of factor 2.
    for job in (BACKBONE, yarn(2.0), yarn(4.0), BACKBONE, yarn(2.0)):
        baselines.work(cfg, job, 0, 1)
    assert built == [BACKBONE, yarn(2.0)] and len(rows(cfg, "full")) == 2


def test_rows_have_the_fields_of_the_sample_and_the_score(harness):
    meta = {"bin": "32K", "distance": 4096, "depth": 0.5}
    one = sample("a", "abc", task="qa1", meta=meta)
    cfg = harness([one, sample("b", "abcd")], ("nodoc",))
    baselines.run(cfg, BACKBONE, TOK, Engine())
    found = {row["id"]: row for row in rows(cfg, "nodoc")}
    row = found["a"]
    assert set(row) == {
        "id",
        "doc",
        "task",
        "length",
        "bin",
        "distance",
        "question",
        "golds",
        "method",
        "engine",
        "factor",
        "answer",
        "answer_tokens",
        "capped",
        "prompt_tokens",
        "cut",
        "seconds",
        "score",
    }
    assert (row["doc"], row["task"], row["length"], row["bin"]) == ("a", "qa1", 3, "32K")
    assert (row["distance"], row["question"], row["golds"]) == (4096, "q", ["ans"])
    assert (row["method"], row["engine"], row["factor"]) == ("nodoc", NATIVE, 1.0)
    assert (row["answer"], row["answer_tokens"], row["capped"]) == ("ans", 3, False)
    assert row["score"] == 1
    assert row["prompt_tokens"] == len("<user>|q<a>") and row["cut"] == 0 and row["seconds"] >= 0
    assert "bin" not in found["b"] and "distance" not in found["b"]


def test_a_job_skips_the_samples_that_are_done(harness):
    samples = [sample(name, "abc" * n) for n, name in enumerate("xyz", 1)]
    cfg = harness(samples, ("window",), window=4)
    baselines.run(cfg, BACKBONE, TOK, Engine())
    engine = Engine()
    baselines.run(cfg, BACKBONE, TOK, engine)
    assert engine.calls == [] and len(rows(cfg, "window")) == 3
    # A stop in the middle of a line: the job removes the line and answers its sample again.
    path = cfg.out / "toy" / "toy" / "window.jsonl"
    text = path.read_text()
    path.write_text(text[:-10])
    engine = Engine()
    baselines.run(cfg, BACKBONE, TOK, engine)
    assert len(engine.prompts()) == 1
    assert sorted(row["id"] for row in rows(cfg, "window")) == ["x", "y", "z"]


def test_batches_keep_docs_together_and_go_shortest_first():
    samples = [
        sample("a1", "a" * 30, "A"),
        sample("a2", "a" * 30, "A"),
        sample("b", "b" * 10, "B"),
        sample("c1", "c" * 20, "C"),
        sample("c2", "c" * 20, "C"),
    ]
    found = baselines.batches(samples, 3)
    assert [[s.id for s in batch] for batch in found] == [["b", "c1", "c2"], ["a1", "a2"]]
    big = [sample(f"d{n}", "d", "D") for n in range(4)]
    assert [len(batch) for batch in baselines.batches(big, 3)] == [4]


def test_call_goes_shortest_first_in_calls_of_the_batch_size():
    engine = Engine()
    prompts = [TOK.encode(text) for text in ("ccc", "a", "bb")]
    assert baselines.call(engine, prompts, 9, 2) == [Output("ans", 3, False)] * 3
    assert engine.calls == [(["a", "bb"], 9), (["ccc"], 9)]


def test_shards_take_every_nth_doc_and_write_their_own_files(harness, monkeypatch):
    monkeypatch.delenv("FWEM_SHARD", raising=False)
    monkeypatch.delenv("FWEM_SHARDS", raising=False)
    assert baselines.shard_of() == (0, 1)
    monkeypatch.setenv("FWEM_SHARD", "1")
    monkeypatch.setenv("FWEM_SHARDS", "2")
    assert baselines.shard_of() == (1, 2)
    monkeypatch.setenv("FWEM_SHARD", "2")
    with pytest.raises(ValueError, match="FWEM_SHARD"):
        baselines.shard_of()

    docs = ["A", "A", "B", "C", "D"]
    samples = [sample(f"s{n}", "abc", doc) for n, doc in enumerate(docs)]
    cfg = harness(samples, ("window",))
    for shard in (0, 1):
        baselines.run(cfg, BACKBONE, TOK, Engine(), shard, 2)
    folder = cfg.out / "toy" / "toy"
    assert not (folder / "window.jsonl").exists()
    assert sorted(row["id"] for row in read_rows(folder / "window.0.jsonl")) == ["s0", "s1", "s3"]
    assert sorted(row["id"] for row in read_rows(folder / "window.1.jsonl")) == ["s2", "s4"]


@pytest.fixture
def vllm(monkeypatch):
    # Stand-in for the vLLM package: it keeps the arguments of each call.
    calls = types.SimpleNamespace()

    class LLM:
        def __init__(self, **kwargs):
            calls.llm = kwargs

        def generate(self, prompts, sampling, **kwargs):
            calls.prompts, calls.sampling = prompts, sampling
            # The first output ends with the stop token 7, the second stops at its budget.
            done = types.SimpleNamespace(text=" out ", token_ids=[5, 6, 7], finish_reason="stop")
            cut = types.SimpleNamespace(text="o", token_ids=[5], finish_reason="length")
            outs = [done, cut]
            return [types.SimpleNamespace(outputs=[out]) for out in outs[: len(prompts)]]

        def chat(self, chats, sampling, **kwargs):
            calls.chats, calls.sampling, calls.more = chats, sampling, kwargs
            return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text="yes")])]

    module = types.ModuleType("vllm")
    module.LLM = LLM
    module.SamplingParams = lambda **kwargs: kwargs
    monkeypatch.setitem(sys.modules, "vllm", module)
    # The test of YaRN sets it. The value here comes back at the end of each test.
    monkeypatch.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "0")
    return calls


def test_native_engine_is_the_model_as_it_is(vllm):
    cfg = HarnessConfig(engine={"gpu_memory_utilization": 0.9}, seed=3)
    generate = baselines.engine(cfg, BACKBONE, (7, 8))
    # The tokens of an answer have no stop token. An answer at its budget is capped.
    found = generate([[1, 2], [3]], 5, (0.6, 0.95, 20))
    assert found == [Output("out", 2, False), Output("o", 1, True)]
    assert vllm.llm["max_model_len"] == cfg.native and "hf_overrides" not in vllm.llm
    assert vllm.llm["model"] == cfg.model and vllm.llm["revision"] == cfg.revision
    assert vllm.llm["gpu_memory_utilization"] == 0.9 and vllm.llm["language_model_only"]
    assert vllm.prompts == [{"prompt_token_ids": [1, 2]}, {"prompt_token_ids": [3]}]
    assert vllm.sampling == {
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "seed": 3,
        "max_tokens": 5,
        "stop_token_ids": [7, 8],
    }
    assert baselines.os.environ["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] == "0"


def test_yarn_engines_have_the_rope_of_the_model_card(vllm):
    cfg = HarnessConfig()
    baselines.engine(cfg, yarn(4.0), (7,))
    rope = vllm.llm["hf_overrides"]["text_config"]["rope_parameters"]
    assert rope == {
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
        "rope_type": "yarn",
        "rope_theta": 10000000,
        "partial_rotary_factor": 0.25,
        "factor": 4.0,
        "original_max_position_embeddings": 262144,
    }
    assert vllm.llm["max_model_len"] == cfg.longest == 1010000
    assert baselines.os.environ["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] == "1"
    # Factor 2: about 524K tokens, the length of the headline.
    baselines.engine(cfg, yarn(2.0), (7,))
    rope = vllm.llm["hf_overrides"]["text_config"]["rope_parameters"]
    assert rope["factor"] == 2.0 and rope["original_max_position_embeddings"] == 262144
    assert vllm.llm["max_model_len"] == 2 * 262144


def test_engine_of_another_lm_has_its_own_context_and_no_yarn(vllm, monkeypatch):
    monkeypatch.setattr(baselines, "context", lambda model, revision: 40960)
    cfg = HarnessConfig()
    baselines.engine(cfg, Pass(OTHER, None, NATIVE), (7,))
    assert vllm.llm["model"] == OTHER and vllm.llm["revision"] is None
    assert vllm.llm["max_model_len"] == 40960 and "hf_overrides" not in vllm.llm
    with pytest.raises(ValueError, match="only the backbone"):
        baselines.engine(cfg, Pass(OTHER, None, YARN), (7,))


@pytest.fixture
def judged(harness, monkeypatch):
    monkeypatch.setattr(benchmarks, "judged", lambda s: s.id.startswith("j"))
    monkeypatch.setattr(benchmarks, "judge_prompt", lambda s, a: [{"role": "user", "content": a}])
    monkeypatch.setattr(benchmarks, "judge_score", lambda text: float(text == "yes"))
    samples = [sample(name, "abc") for name in ("j1", "j2", "n1")]
    cfg = harness(samples, ("full",), batch=1)
    folder = cfg.out / "toy" / "toy"
    for name in ("full.jsonl", "nodoc.0.jsonl"):
        old = [
            {"id": "j1", "answer": "<think>\nthe text says A1</think>\n\nA1"},
            {"id": "j2", "answer": "A2", "score": 0.0},
            {"id": "n1", "answer": "A3"},
        ]
        append_rows(folder / name, old)
    return cfg


def test_judge_scores_the_rows_with_no_score(judged):
    chats = []

    def ask(batch):
        chats.extend(batch)
        return ["yes"] * len(batch)

    assert judge.judge(judged, ask) == 2
    # The judge reads the answer after its thought.
    assert chats == [[{"role": "user", "content": "A1"}]] * 2
    folder = judged.out / "toy" / "toy"
    for name in ("full.jsonl", "nodoc.0.jsonl"):
        found = {row["id"]: row for row in read_rows(folder / name)}
        assert found["j1"]["score"] == 1.0 and found["j1"]["judge"] == "yes"
        assert found["j2"]["score"] == 0.0 and "judge" not in found["j2"]
        assert "score" not in found["n1"]
    assert sorted(path.name for path in folder.iterdir()) == ["full.jsonl", "nodoc.0.jsonl"]
    # Every row that the judge scores has a score now.
    assert judge.judge(judged, ask) == 0 and len(chats) == 2


def test_judge_engine_answers_greedy_in_non_thinking_mode(vllm):
    cfg = HarnessConfig(tp=2)
    ask = judge.engine(cfg)
    assert ask([[{"role": "user", "content": "x"}]]) == ["yes"]
    assert vllm.llm["model"] == cfg.judge and vllm.llm["tensor_parallel_size"] == 2
    assert vllm.llm["max_model_len"] == cfg.judge_len and vllm.llm["language_model_only"]
    assert vllm.sampling["temperature"] == 0.0
    assert vllm.more["chat_template_kwargs"] == {"enable_thinking": False}


def test_check_rope_stops_an_engine_without_the_yarn_rope():
    def engine(rope):
        config = types.SimpleNamespace(rope_parameters=rope)
        model = types.SimpleNamespace(hf_text_config=config)
        return types.SimpleNamespace(llm_engine=types.SimpleNamespace(model_config=model))

    baselines.check_rope(engine({"rope_type": "yarn", "factor": 2.0}), 2.0)
    # A config that vLLM does not show: the check prints and lets the pass go on.
    baselines.check_rope(types.SimpleNamespace(), 2.0)
    with pytest.raises(RuntimeError, match="not YaRN"):
        baselines.check_rope(engine({"rope_type": "default"}), 2.0)
    with pytest.raises(RuntimeError, match="not YaRN"):
        baselines.check_rope(engine({"rope_type": "yarn", "factor": 4.0}), 2.0)
