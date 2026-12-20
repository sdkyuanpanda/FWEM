"""CPU unit tests for retention eval, AnalyzeConfig, RetentionConfig, and stage_ablate."""

import csv
import json
import re
import string
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from fwem.config import ATTN_LORA_TARGETS, ModelConfig
from fwem.eval import fwem, report, retention
from fwem.eval.config import (
    FWEM_FILE,
    FWEM_REPO,
    PLANS,
    AnalyzeConfig,
    HarnessConfig,
    K,
    RetentionConfig,
)
from fwem.eval.retention import (
    FWEMRetentionRunner,
    RetentionItem,
    check_ifeval_instruction,
    detect_language,
    extract_gsm8k_answer,
    extract_gsm8k_gold,
    gsm8k_match,
    gsm8k_messages,
    ifeval_messages,
    mmlu_messages,
    score_gsm8k,
    score_ifeval,
    score_mmlu,
)
from fwem.models import FWEM, Backbone
from tests.conftest import tiny_lm


class Tok:
    """Stand-in tokenizer with a Qwen3.5-like chat template: one token per sign."""

    SPECIAL = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>")
    SIGNS = SPECIAL + tuple(string.ascii_letters + string.digits + " \n.,:?|/#$-+()\"'*[]{}")
    PARTS = re.compile("|".join(map(re.escape, SPECIAL)) + "|.", re.S)

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [
            self.SIGNS.index(part) if part in self.SIGNS else 5 for part in self.PARTS.findall(text)
        ]

    def decode(self, ids, skip_special_tokens=False):
        start = len(self.SPECIAL) if skip_special_tokens else 0
        return "".join(self.SIGNS[i] if i < len(self.SIGNS) else "#" for i in ids if i >= start)

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking=False):
        assert not tokenize and add_generation_prompt
        turns = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
        tail = "<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"
        return "".join(turns) + "<|im_start|>assistant\n" + tail


TOK = Tok()
ENDS = (TOK.encode("<|im_end|>")[0], TOK.encode("<|endoftext|>")[0])


def tiny_fwem(lora: int = 0) -> FWEM:
    mcfg = ModelConfig(
        lm="tiny/qwen3.5",
        revision="rev0",
        emb_hidden=32,
        head_hidden=48,
        layer_heads=4,
        layer_hidden=96,
        max_reads=2,
        answer_reads=4,
        lora=lora,
        lora_alpha=32,
        lora_targets=ATTN_LORA_TARGETS if lora else ModelConfig.lora_targets,
    )
    torch.manual_seed(7)
    backbone = Backbone(tiny_lm(), cfg=mcfg)
    torch.manual_seed(11)
    model = FWEM(mcfg, backbone)
    if lora:
        with torch.no_grad():
            for param in backbone.adapter.values():
                param.normal_(0.0, 0.2)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Configs, zero-torch import, and stage_ablate isolation
# ---------------------------------------------------------------------------


def test_config_imports_no_torch_or_datasets():
    code = (
        "import sys, fwem.eval.config; "
        "print([m for m in ('torch', 'datasets') if m in sys.modules])"
    )
    root = Path(__file__).parents[1]
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=root
    )
    assert out.stdout.strip() == "[]"


def test_analyze_and_retention_configs(monkeypatch):
    for var in ("FWEM_REPO", "FWEM_FILE", "FWEM_REVISION", "FWEM_PATH"):
        monkeypatch.delenv(var, raising=False)
    acfg = AnalyzeConfig()
    assert (acfg.fwem_repo, acfg.fwem_file, acfg.fwem_revision, acfg.fwem_path) == (
        FWEM_REPO,
        FWEM_FILE,
        None,
        None,
    )
    assert (acfg.window, acfg.write, acfg.attribution_per_distance) == (8192, 4096, 8)
    assert (acfg.gate_docs, acfg.gate_questions, acfg.cluster_docs) == (12, 4, 16)
    assert (acfg.cluster_writes_per_doc, acfg.memory_reads, acfg.vocab_top) == (8, 200, 50)
    assert (acfg.max_answer, acfg.seed) == (128, 0)
    assert acfg.harness().fwem_repo == FWEM_REPO

    rcfg = RetentionConfig()
    assert rcfg.benchmarks == ("mmlu", "gsm8k", "ifeval")
    assert rcfg.methods == ("base", "fwem_empty")
    assert rcfg.limit == 0
    assert (rcfg.mmlu_repo, rcfg.mmlu_config, rcfg.mmlu_split) == ("cais/mmlu", "all", "test")
    assert (rcfg.gsm8k_repo, rcfg.gsm8k_config, rcfg.gsm8k_split) == (
        "openai/gsm8k",
        "main",
        "test",
    )
    assert (rcfg.ifeval_repo, rcfg.ifeval_split) == ("google/IFEval", "train")
    assert rcfg.max_answer_of("mmlu") == 32
    assert rcfg.max_answer_of("gsm8k") == 512
    assert rcfg.max_answer_of("ifeval") == 1024
    assert rcfg.harness().plan == "retention"
    with pytest.raises(ValueError, match="Unknown retention benchmark"):
        rcfg.max_answer_of("unknown")

    monkeypatch.setenv("FWEM_REPO", "org/custom")
    monkeypatch.setenv("FWEM_FILE", "ckpt/last.pt")
    monkeypatch.setenv("FWEM_REVISION", "rev9")
    monkeypatch.setenv("FWEM_PATH", "/tmp/fwem.pt")
    acfg2 = AnalyzeConfig()
    rcfg2 = RetentionConfig()
    for cfg_obj in (acfg2, rcfg2):
        assert (cfg_obj.fwem_repo, cfg_obj.fwem_file, cfg_obj.fwem_revision, cfg_obj.fwem_path) == (
            "org/custom",
            "ckpt/last.pt",
            "rev9",
            Path("/tmp/fwem.pt"),
        )


def test_stage_ablate_plan_and_isolation(monkeypatch):
    for var in (
        "FWEM_EVAL_PLAN",
        "FWEM_EVAL_STAGE",
        "FWEM_EVAL_TAG",
        "FWEM_REPO",
        "FWEM_FILE",
    ):
        monkeypatch.delenv(var, raising=False)

    benches = PLANS["stage_ablate"]()
    assert [b.name for b in benches] == ["longhealth", "babilong"]
    assert benches[0].methods == ("fwem",) and benches[0].max_answer == 2048
    assert benches[1].methods == ("fwem",) and benches[1].tasks == ("qa1",)
    assert benches[1].lengths == (512 * K,) and benches[1].limit == 100
    assert benches[1].max_answer == 20

    cfg = HarnessConfig(plan="stage_ablate-stage3-1")
    assert cfg.plan == "stage_ablate-stage3-1"
    assert cfg.stage_name == "stage3-1"
    assert cfg.is_stage_ablate
    assert (cfg.fwem_repo, cfg.fwem_file) == (FWEM_REPO, FWEM_FILE)
    assert cfg.benches == benches

    monkeypatch.setenv("FWEM_EVAL_PLAN", "stage_ablate")
    monkeypatch.setenv("FWEM_EVAL_STAGE", "stage3-1")
    cfg_env = HarnessConfig()
    assert cfg_env.plan == "stage_ablate-stage3-1"
    assert (cfg_env.fwem_repo, cfg_env.fwem_file) == (FWEM_REPO, FWEM_FILE)

    monkeypatch.setenv("FWEM_REPO", "custom/override")
    cfg_ov = HarnessConfig()
    assert cfg_ov.plan == "stage_ablate-stage3-1"
    assert (cfg_ov.fwem_repo, cfg_ov.fwem_file) == ("custom/override", FWEM_FILE)
    monkeypatch.delenv("FWEM_REPO")

    base_cfg = HarnessConfig(plan="baselines")
    assert base_cfg.plan == "baselines" and not base_cfg.is_stage_ablate
    assert (base_cfg.fwem_repo, base_cfg.fwem_file) == (FWEM_REPO, FWEM_FILE)

    monkeypatch.delenv("FWEM_EVAL_STAGE")
    monkeypatch.setenv("FWEM_EVAL_TAG", "stage2-4")
    cfg_tag = HarnessConfig()
    assert cfg_tag.plan == "stage_ablate-stage2-4"
    assert (cfg_tag.fwem_repo, cfg_tag.fwem_file) == (FWEM_REPO, FWEM_FILE)

    # Path traversal in FWEM_EVAL_STAGE is rejected; empty suffix fails fast on `.benches`.
    monkeypatch.setenv("FWEM_EVAL_STAGE", "../escape")
    with pytest.raises(ValueError, match="Invalid FWEM_EVAL_STAGE"):
        HarnessConfig()
    monkeypatch.delenv("FWEM_EVAL_STAGE")
    monkeypatch.delenv("FWEM_EVAL_TAG")
    with pytest.raises(KeyError):
        _ = HarnessConfig(plan="stage_ablate-").benches


# ---------------------------------------------------------------------------
# Base LM (`backbone.base()`) vs FWEM empty-memory parity & LoRA isolation
# ---------------------------------------------------------------------------


def test_fwem_retention_runner_disables_lora_for_base_and_uses_zero_reads():
    lora_model = tiny_fwem(lora=4)
    bare_model = tiny_fwem(lora=0)
    # Same base weights (seed=7 in tiny_fwem).
    prompt = TOK.encode("Question: 2+2?")

    runner = FWEMRetentionRunner(fwem.FWEMRunner(lora_model, TOK))
    bare_runner = FWEMRetentionRunner(fwem.FWEMRunner(bare_model, TOK))

    base_out, base_reads, base_r0, _, _ = runner.generate(prompt, ENDS, 4, "base")
    bare_out, bare_reads, bare_r0, _, _ = bare_runner.generate(prompt, ENDS, 4, "base")
    fwem_out, fwem_reads, fwem_r0, _, _ = runner.generate(prompt, ENDS, 4, "fwem_empty")

    assert (base_reads, base_r0, fwem_reads, fwem_r0) == (0, 0, 0, 0)
    assert (bare_reads, bare_r0) == (0, 0)
    # `base` with LoRA model matches bare model bit-for-bit.
    assert base_out == bare_out
    # Non-zero LoRA weights actually change logits when adapter is active vs disabled.
    ids = torch.tensor(prompt, dtype=torch.long)
    with torch.no_grad():
        with lora_model.backbone.base():
            base_logits = lora_model.backbone.logits(lora_model.backbone(ids)[-1])
        lora_logits = lora_model.backbone.logits(lora_model.backbone(ids)[-1])
        bare_logits = bare_model.backbone.logits(bare_model.backbone(ids)[-1])
    assert torch.allclose(base_logits, bare_logits, atol=1e-5)
    assert not torch.allclose(base_logits, lora_logits, atol=1e-3)
    # Adapters remain enabled after `base` context exits.
    assert len(fwem_out) <= 4
    with pytest.raises(ValueError, match="Unknown retention method"):
        runner.generate(prompt, ENDS, 4, "bad_method")


# ---------------------------------------------------------------------------
# Prompt builders & MMLU / GSM8K / IFEval scorers
# ---------------------------------------------------------------------------


def test_mmlu_prompt_and_scorer():
    msgs = mmlu_messages("Capital of France?", ["Berlin", "Paris", "Rome", "Madrid"])
    assert msgs[0]["role"] == "system"
    assert "B. Paris" in msgs[1]["content"]
    item = RetentionItem(
        "mmlu",
        "mmlu-00000",
        "Capital of France?",
        msgs,
        ["B"],
        {"subject": "geography", "options": 4},
    )
    assert score_mmlu(item, "B") == {"score": 1.0, "parsed": True, "subject": "geography"}
    assert score_mmlu(item, "The answer is B.")["score"] == 1.0
    assert score_mmlu(item, "(B)")["score"] == 1.0
    assert score_mmlu(item, "Answer: C")["score"] == 0.0
    assert score_mmlu(item, "") == {"score": 0.0, "parsed": False, "subject": "geography"}


def test_gsm8k_prompt_extraction_and_matching():
    msgs = gsm8k_messages("What is 6 * 7?")
    assert "####" in msgs[1]["content"]
    assert extract_gsm8k_gold("6 * 7 = 42.\n#### 42") == "42"
    assert extract_gsm8k_gold("Total is $1,200.\n#### 1,200") == "1200"

    assert extract_gsm8k_answer("Step 1... #### 42") == "42"
    assert extract_gsm8k_answer("Step 1... #### $1,250.50") == "1250.50"
    assert extract_gsm8k_answer("Loss is #### -$50.") == "-50"
    assert extract_gsm8k_answer("Step 1...\n####\n42") == "42"
    # Trailing #### with nothing after it must not crash and should fall back cleanly.
    assert extract_gsm8k_answer("The answer is 42 ####") == "42"
    assert extract_gsm8k_answer(r"So we get \boxed{42}.") == "42"
    assert extract_gsm8k_answer(r"So we get \boxed{\frac{1}{2}}.") == r"\frac{1}{2}"
    assert extract_gsm8k_answer("The final answer is 18.") == "18"
    assert extract_gsm8k_answer(r"The final answer is \frac{1}{2}.") == r"\frac{1}{2}"
    assert extract_gsm8k_answer("The final answer is 12 + 3 = 15.") == "15"
    assert extract_gsm8k_answer("Answer: $20 - $5 = $15") == "15"
    assert extract_gsm8k_answer(r"The final answer is \frac{1}{2} * 4 = 2.") == "2"
    assert extract_gsm8k_answer("<think>wrong 99</think>\n#### 18") == "18"
    assert extract_gsm8k_answer("No digits here.") is None

    assert gsm8k_match("#### 42.00", "42")
    assert gsm8k_match(r"\boxed{\frac{1}{2}}", "0.5")
    assert gsm8k_match(r"The final answer is \frac{1}{2}.", "0.5")
    assert gsm8k_match("The final answer is 12 + 3 = 15.", "15")
    assert gsm8k_match("Answer: $20 - $5 = $15", "15")
    assert gsm8k_match("#### 20%", "20")
    assert gsm8k_match("Total is -$50", "-50.0")
    assert not gsm8k_match("#### 41", "42")
    assert not gsm8k_match("I do not know.", "42")

    item = RetentionItem("gsm8k", "gsm8k-0000", "What is 6*7?", msgs, ["42"])
    assert score_gsm8k(item, "6*7=42\n#### 42") == {"score": 1.0, "extracted": "42"}
    assert score_gsm8k(item, "6*7=41\n#### 41") == {"score": 0.0, "extracted": "41"}


def test_ifeval_all_25_verifiers_and_language_detection():
    # Language detection across scripts & Latin languages.
    assert detect_language("The quick brown fox jumps over the lazy dog.") == "en"
    assert detect_language("El gato está sobre la mesa y no quiere bajar.") == "es"
    assert detect_language("Le chat est sur la table avec les fleurs dans la maison.") == "fr"
    assert detect_language("Der Hund läuft schnell durch den großen Garten mit einem Ball.") == "de"
    assert detect_language("これは日本語のテスト文章です。") == "ja"
    assert detect_language("这是一个中文测试句子，用来验证语言检测。") == "zh"
    assert detect_language("이것은 한국어 테스트 문장입니다.") == "ko"
    assert detect_language("Это тестовое предложение на русском языке.") == "ru"
    assert detect_language("Це тестове речення українською мовою для перевірки.") == "uk"
    assert detect_language("Това е тестово изречение и ще проверим дали е също вярно.") == "bg"
    assert detect_language("هذه جملة اختبار باللغة العربية.") == "ar"
    assert detect_language("این یک جمله آزمایشی به زبان فارسی است و پژوهش.") == "fa"
    assert detect_language("यह हिंदी में एक परीक्षण वाक्य है।") == "hi"
    assert (
        detect_language("Esta é uma resposta em português com informações que não são falsas.")
        == "pt"
    )
    assert detect_language("Đây là một câu kiểm tra bằng tiếng Việt để xác nhận.") == "vi"

    # Verify all 25 official IFEval instruction types (with None-padded HF Parquet kwargs).
    pad = {"unused_key": None, "language": None}
    cases = [
        (
            "keywords:existence",
            pad | {"keywords": ["alpha", "beta"]},
            "Alpha and BETA appear here.",
            "Only alpha appears here.",
        ),
        (
            "keywords:frequency",
            pad | {"keyword": "cat", "frequency": 2, "relation": "at least"},
            "A cat met another cat.",
            "Just one cat here.",
        ),
        (
            "keywords:forbidden_words",
            pad | {"forbidden_words": ["bad", "evil"]},
            "A badge is good and kind.",
            "This is a bad choice.",
        ),
        (
            "keywords:letter_frequency",
            pad | {"letter": "e", "let_frequency": 3, "let_relation": "less than"},
            "Only two e in it.",
            "Three e are here.",
        ),
        (
            "language:response_language",
            pad | {"language": "es"},
            "Esta es una respuesta completa en español para la prueba.",
            "This is an English response for the test.",
        ),
        (
            "length_constraints:number_sentences",
            pad | {"num_sentences": 2, "relation": "at least"},
            "Dr. Smith paid 3.50 dollars. That was cheap!",
            "Dr. Smith paid 3.50 dollars.",
        ),
        (
            "length_constraints:number_paragraphs",
            pad | {"num_paragraphs": 2},
            "First paragraph.\n***\nSecond paragraph.",
            "First.\n***\n\n***\nSecond.",
        ),
        (
            "length_constraints:number_words",
            pad | {"num_words": 4, "relation": "at least"},
            "One two three four five.",
            "One two.",
        ),
        (
            "length_constraints:nth_paragraph_first_word",
            pad | {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "second"},
            "First para here.\n\nSecond, para starts right.",
            "First para here.\n\nWrong start here.",
        ),
        (
            "detectable_content:number_placeholders",
            pad | {"num_placeholders": 2},
            "Dear [name], welcome to [city].",
            "Dear [name], welcome.",
        ),
        (
            "detectable_content:postscript",
            pad | {"postscript_marker": "P.S."},
            "Main letter text.\n\nP.S. Bring snacks.",
            "Main letter text with no postscript.",
        ),
        (
            "detectable_format:number_bullet_lists",
            pad | {"num_bullets": 2},
            "**Header**\n* First item\n- Second item",
            "* Only one item",
        ),
        (
            "detectable_format:constrained_response",
            pad,
            "My answer is yes.",
            "Sure, I agree!",
        ),
        (
            "detectable_format:number_highlighted_sections",
            pad | {"num_highlights": 2},
            "We need **focus** and *clarity*.",
            "We need **focus** only.",
        ),
        (
            "detectable_format:multiple_sections",
            pad | {"section_spliter": "SECTION", "num_sections": 2},
            "SECTION 1\nIntro.\nSECTION 2\nBody.",
            "SECTION 1\nOnly one.",
        ),
        (
            "detectable_format:json_format",
            pad,
            '```json\n{"ok": true, "n": 3}\n```',
            "not valid json {",
        ),
        (
            "detectable_format:title",
            pad,
            "<<A Great Title>>\nBody text.",
            "No angle-bracket title here.",
        ),
        (
            "combination:two_responses",
            pad,
            "First draft.\n******\nSecond draft.",
            "Same draft.\n******\nSame draft.",
        ),
        (
            "combination:repeat_prompt",
            pad | {"prompt_to_repeat": "Write a poem."},
            "Write a poem. Roses are red.",
            "Roses are red.",
        ),
        (
            "startend:end_checker",
            pad | {"end_phrase": "Have a great day!"},
            "Thanks for asking. Have a great day!",
            "Thanks for asking. Goodbye.",
        ),
        (
            "change_case:capital_word_frequency",
            pad | {"capital_frequency": 2, "capital_relation": "at least"},
            "THIS IS a test.",
            "THIS is a test.",
        ),
        (
            "change_case:english_capital",
            pad,
            "THE ANSWER IS CLEAR AND SIMPLE.",
            "The answer is clear and simple.",
        ),
        (
            "change_case:english_lowercase",
            pad,
            "the answer is clear and simple.",
            "The answer is clear and simple.",
        ),
        (
            "punctuation:no_comma",
            pad,
            "No punctuation marks of that kind appear here.",
            "Wait, there is a comma here.",
        ),
        (
            "startend:quotation",
            pad,
            '"Wrapped entirely in double quotes."',
            "Not wrapped in double quotes.",
        ),
    ]
    assert len(cases) == 25
    assert len({inst_id for inst_id, *_ in cases}) == 25
    for inst_id, kw, good, bad in cases:
        assert check_ifeval_instruction(inst_id, kw, good), f"Expected pass for {inst_id}"
        assert not check_ifeval_instruction(inst_id, kw, bad), f"Expected fail for {inst_id}"

    with pytest.raises(ValueError, match="Unknown IFEval instruction id"):
        check_ifeval_instruction("nonexistent:rule", {}, "text")

    # Prompt-level strict vs instruction-level strict scoring.
    item = RetentionItem(
        "ifeval",
        "ifeval-101",
        "Prompt text",
        ifeval_messages("Prompt text"),
        [],
        {
            "instruction_id_list": ["punctuation:no_comma", "startend:quotation"],
            "kwargs": [{}, {}],
        },
    )
    assert score_ifeval(item, '"clean response"') == {"score": 1.0, "instruction_score": 1.0}
    assert score_ifeval(item, '"has, comma"') == {"score": 0.0, "instruction_score": 0.5}


# ---------------------------------------------------------------------------
# Runner: identical prompts, resume, truncation repair, sharding, CSV
# ---------------------------------------------------------------------------


class FakeRetentionModel:
    """Stand-in `RetentionModel` recording prompts and returning per-method answers."""

    def __init__(self, answers: dict[str, str]):
        self.answers = answers
        self.calls: list[tuple[str, list[int], int]] = []

    def generate(self, prompt, ends, limit, method):
        assert ends == ENDS
        self.calls.append((method, list(prompt), limit))
        out = TOK.encode(self.answers[method])[:limit]
        return out, 0, 0, 0.25, True


def fake_dataset(bench: str, cfg: RetentionConfig) -> list[RetentionItem]:
    if bench == "mmlu":
        items = [
            RetentionItem(
                "mmlu",
                f"mmlu-{i:05d}",
                f"Q{i}",
                mmlu_messages(f"Q{i}", ["a", "b", "c", "d"]),
                ["A" if i % 2 == 0 else "B"],
                {"subject": "math", "options": 4},
            )
            for i in range(4)
        ]
    elif bench == "gsm8k":
        items = [
            RetentionItem(
                "gsm8k", f"gsm8k-{i:04d}", f"Math {i}", gsm8k_messages(f"Math {i}"), ["42"]
            )
            for i in range(2)
        ]
    else:
        items = [
            RetentionItem(
                "ifeval",
                f"ifeval-{i}",
                f"Follow {i}",
                ifeval_messages(f"Follow {i}"),
                [],
                {"instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
            )
            for i in range(2)
        ]
    return items[: cfg.limit] if cfg.limit else items


def test_run_identical_prompts_resume_and_truncation_repair(tmp_path):
    cfg = RetentionConfig(out=tmp_path, benchmarks=("mmlu",), methods=("base", "fwem_empty"))
    fake = FakeRetentionModel({"base": "A", "fwem_empty": "B"})
    loads = 0

    def load():
        nonlocal loads
        loads += 1
        return TOK, fake

    # Seed one completed row + a truncated trailing line on `base.jsonl`.
    base_path = retention.result_file(cfg, "mmlu", "base", 0, 1)
    base_path.parent.mkdir(parents=True, exist_ok=True)
    base_path.write_text(
        json.dumps({"id": "mmlu-00000", "method": "base", "score": 1.0}) + '\n{"id": "cut'
    )

    counts = retention.run(cfg, load, loader=fake_dataset, shard=0, shards=1)
    assert loads == 1
    assert counts == {("mmlu", "base"): 3, ("mmlu", "fwem_empty"): 4}

    # For samples run on both methods, exact identical prompt token IDs were passed.
    base_prompts = [p for m, p, _ in fake.calls if m == "base"]
    fwem_prompts = [p for m, p, _ in fake.calls if m == "fwem_empty"]
    assert base_prompts == fwem_prompts[1:]

    # Second run skips everything and does not load the model at all.
    counts2 = retention.run(cfg, load, loader=fake_dataset, shard=0, shards=1)
    assert loads == 1
    assert counts2 == {("mmlu", "base"): 0, ("mmlu", "fwem_empty"): 0}


def test_sharding_and_csv_summary(tmp_path):
    cfg = RetentionConfig(out=tmp_path, benchmarks=("mmlu", "gsm8k", "ifeval"))
    fake_base = FakeRetentionModel({"base": "#### 42\nA", "fwem_empty": "#### 42\nA"})
    c0 = retention.run(cfg, lambda: (TOK, fake_base), loader=fake_dataset, shard=0, shards=2)
    c1 = retention.run(cfg, lambda: (TOK, fake_base), loader=fake_dataset, shard=1, shards=2)
    assert c0[("mmlu", "base")] == 2 and c1[("mmlu", "base")] == 2
    assert c0[("gsm8k", "base")] == 1 and c1[("gsm8k", "base")] == 1
    assert c0[("ifeval", "fwem_empty")] == 1 and c1[("ifeval", "fwem_empty")] == 1

    rows = retention.summarize_and_track(cfg)
    assert len(rows) == 6
    by_key = {(r["bench"], r["method"]): r for r in rows}
    assert by_key[("mmlu", "base")]["n"] == 4
    assert by_key[("gsm8k", "base")]["n"] == 2 and by_key[("gsm8k", "base")]["score"] == 1.0
    assert by_key[("ifeval", "fwem_empty")]["n"] == 2
    assert by_key[("ifeval", "fwem_empty")]["score"] == 1.0

    for fname in ("summary.csv", "retention.csv"):
        csv_path = tmp_path / "retention" / fname
        assert csv_path.is_file()
        with csv_path.open(newline="") as f:
            reader = csv.DictReader(f)
            assert tuple(reader.fieldnames or ()) == tuple(report.FIELDS)
            assert len(list(reader)) == 6


def test_retention_done_all_cross_shard_resume_and_prefix_isolation(tmp_path):
    cfg = RetentionConfig(out=tmp_path, benchmarks=("mmlu",), methods=("base", "fwem_empty"))
    folder = tmp_path / "retention" / "mmlu"
    folder.mkdir(parents=True, exist_ok=True)

    # Unsharded + sharded files for `base`, including a truncated trailing line and invalid JSON.
    (folder / "base.jsonl").write_text(json.dumps({"id": "mmlu-00000", "score": 1.0}) + "\n")
    sibling_bytes = (
        json.dumps({"id": "mmlu-00001", "score": 0.0})
        + "\n{broken json\n"
        + '{"id": "mmlu-00002", "trunc'
    ).encode("utf-8") + b"\xc3"
    (folder / "base.5.jsonl").write_bytes(sibling_bytes)
    # Must NOT match other methods or non-digit shard suffixes.
    (folder / "base_extra.0.jsonl").write_text(
        json.dumps({"id": "mmlu-00002", "score": 1.0}) + "\n"
    )
    (folder / "base.abc.jsonl").write_text(json.dumps({"id": "mmlu-00003", "score": 1.0}) + "\n")
    (folder / "fwem_empty.0.jsonl").write_text(
        json.dumps({"id": "mmlu-00003", "score": 1.0}) + "\n"
    )

    assert retention.done_all(cfg, "mmlu", "base") == {"mmlu-00000", "mmlu-00001"}
    assert retention.done_all(cfg, "mmlu", "fwem_empty") == {"mmlu-00003"}
    # Sibling file must never be mutated by done_all or run on another shard.
    assert (folder / "base.5.jsonl").read_bytes() == sibling_bytes

    fake = FakeRetentionModel({"base": "A", "fwem_empty": "B"})
    counts = retention.run(cfg, lambda: (TOK, fake), loader=fake_dataset, shard=0, shards=2)
    # Shard 0 owns mmlu-00000 and mmlu-00002: mmlu-00000 is already done for `base`.
    assert counts == {("mmlu", "base"): 1, ("mmlu", "fwem_empty"): 2}
    assert (folder / "base.5.jsonl").read_bytes() == sibling_bytes


def test_retention_should_stop_and_sigterm_clean_exit(tmp_path, monkeypatch):
    import os
    import signal

    cfg = RetentionConfig(out=tmp_path, benchmarks=("mmlu",), methods=("base", "fwem_empty"))
    called = {"n": 0}

    class StoppingRetentionModel(FakeRetentionModel):
        def generate(self, prompt, ends, limit, method):
            called["n"] += 1
            return super().generate(prompt, ends, limit, method)

    fake = StoppingRetentionModel({"base": "A", "fwem_empty": "B"})
    counts = retention.run(
        cfg,
        lambda: (TOK, fake),
        loader=fake_dataset,
        shard=0,
        shards=1,
        should_stop=lambda: called["n"] >= 1,
    )
    assert counts == {("mmlu", "base"): 1, ("mmlu", "fwem_empty"): 0}
    rows = [json.loads(line) for line in (tmp_path / "retention" / "mmlu" / "base.jsonl").open()]
    assert [r["id"] for r in rows] == ["mmlu-00000"]

    # Real SIGTERM inside retention.main(): finishes active item, restores handler, skips summary.
    out2 = tmp_path / "sig"
    cfg2 = RetentionConfig(out=out2, benchmarks=("mmlu",), methods=("base",))
    summarized = []

    class SigTermRetentionModel(FakeRetentionModel):
        def generate(self, prompt, ends, limit, method):
            os.kill(os.getpid(), signal.SIGTERM)
            return super().generate(prompt, ends, limit, method)

    monkeypatch.delenv("FWEM_SHARD", raising=False)
    monkeypatch.delenv("FWEM_SHARDS", raising=False)
    monkeypatch.setattr(
        retention, "load_model", lambda c: (TOK, SigTermRetentionModel({"base": "A"}))
    )
    monkeypatch.setattr(retention, "load_benchmark", fake_dataset)
    monkeypatch.setattr(retention, "summarize_and_track", summarized.append)

    prev_handler = signal.getsignal(signal.SIGTERM)
    retention.main(cfg2)
    assert signal.getsignal(signal.SIGTERM) == prev_handler
    assert summarized == []
    sig_rows = [json.loads(line) for line in (out2 / "retention" / "mmlu" / "base.jsonl").open()]
    assert [r["id"] for r in sig_rows] == ["mmlu-00000"]

    # Non-main thread must not crash trying to register signal.SIGTERM.
    import threading

    out3 = tmp_path / "thread"
    cfg3 = RetentionConfig(out=out3, benchmarks=("mmlu",), methods=("base",))
    monkeypatch.setattr(retention, "load_model", lambda c: (TOK, FakeRetentionModel({"base": "A"})))
    errors: list[Exception] = []

    def worker():
        try:
            retention.main(cfg3)
        except Exception as err:  # noqa: BLE001
            errors.append(err)

    t = threading.Thread(target=worker)
    t.start()
    t.join(timeout=10)
    assert errors == []
    assert len((out3 / "retention" / "mmlu" / "base.jsonl").read_text().splitlines()) == 4
