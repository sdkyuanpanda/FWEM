"""Evaluation harness, analysis, and retention configurations."""

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

from fwem.config import ModelConfig, env_path

FWEM_REPO = "sdkyuan/FWEM-Qwen3.5-4B-v1"
FWEM_FILE = "model.safetensors"
JUDGE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4"
STAGE_PREFIX = "stage_ablate-"
RETENTION_BENCHMARKS: tuple[str, ...] = ("mmlu", "gsm8k", "ifeval")
RETENTION_METHODS: tuple[str, ...] = ("base", "fwem_empty")

K = 1024
SCAN_LENGTHS = (32 * K, 128 * K, 256 * K, 512 * K)
FRONT_LENGTHS = (8 * K, 16 * K, 32 * K, 64 * K, 128 * K, 256 * K, 512 * K)
COST_LENGTHS = (*FRONT_LENGTHS, 1024 * K)
DISTANCE_TASK = "niah_single_2"
DISTANCE_LENGTH = 512 * K
DISTANCES = (4 * K, 8 * K, 16 * K, 32 * K, 64 * K, 128 * K, 256 * K, 512 * K)

BABILONG_TASKS = ("qa1", "qa2", "qa3", "qa4", "qa5")
RULER_TASKS = (
    "niah_single_1",
    "niah_single_2",
    "niah_single_3",
    "niah_multikey_1",
    "niah_multikey_2",
    "niah_multikey_3",
    "niah_multivalue",
    "niah_multiquery",
)

RIVAL_LM = "Qwen/Qwen3-4B-Instruct-2507"
RIVAL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


@dataclass(frozen=True)
class Bench:
    """Benchmark specification within an evaluation plan."""

    name: str
    tasks: tuple[str, ...] = ()
    lengths: tuple[int, ...] = ()
    limit: int = 0
    methods: tuple[str, ...] = ()
    distances: tuple[int, ...] = ()
    model: str = ""
    revision: str | None = None
    thinking: bool = False
    max_answer: int = 0
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1


def scan() -> tuple[Bench, ...]:
    """Full-context vs window scan on BABILong and RULER."""
    methods = ("full", "window")
    return (
        Bench("babilong", BABILONG_TASKS, SCAN_LENGTHS, 50, methods, max_answer=20),
        Bench("ruler", RULER_TASKS, SCAN_LENGTHS, 50, methods, max_answer=128),
    )


def table() -> tuple[Bench, ...]:
    """Main paper table benchmark suite."""
    paired = ("full", "nodoc")
    multikey = ("niah_multikey_1", "niah_multikey_2", "niah_multikey_3")
    return (
        Bench("babilong", ("qa1",), (512 * K,), 100, max_answer=20),
        Bench("ruler", multikey, (512 * K,), 100, max_answer=128),
        Bench("longmemeval_m", max_answer=500),
        Bench("longhealth", max_answer=2048),
        Bench("longmemeval_s", max_answer=500),
        Bench("narrativeqa", max_answer=128),
        Bench("quality", methods=paired, max_answer=2048),
        Bench("qasper", methods=paired, max_answer=2048),
    )


def front() -> tuple[Bench, ...]:
    """Accuracy vs context length from 8K to 512K on BABILong QA1."""
    return (Bench("babilong", ("qa1",), FRONT_LENGTHS, 100, ("full", "window"), max_answer=20),)


def baselines() -> tuple[Bench, ...]:
    """Full evaluation plan covering all benchmarks and same-backbone baselines."""
    document = ("full", "nodoc", "fwem_doc")
    return (
        Bench("longhealth", methods=(*HarnessConfig.methods, "fwem_doc"), max_answer=2048),
        Bench("narrativeqa", max_answer=128),
        Bench("quality", methods=document, max_answer=2048),
        Bench("qasper", methods=document, max_answer=2048),
        Bench("longmemeval_s", max_answer=500),
        Bench("babilong", BABILONG_TASKS, FRONT_LENGTHS, 100, max_answer=20),
        Bench("ruler", RULER_TASKS, FRONT_LENGTHS, 100, max_answer=128),
        Bench("longmemeval_m", max_answer=500),
    )


def distance() -> tuple[Bench, ...]:
    """Fixed-512K needle-distance evaluation on RULER `niah_single_2`."""
    bench = Bench("ruler_distance", (DISTANCE_TASK,), (DISTANCE_LENGTH,), 50, max_answer=128)
    return (replace(bench, distances=DISTANCES),)


def smoke() -> tuple[Bench, ...]:
    """Two-sample smoke test across all benchmarks and endpoints."""

    def ends(values: tuple[int, ...]) -> tuple[int, ...]:
        return values and (values[0], values[-1])

    out = []
    for bench in baselines() + distance():
        item = replace(bench, lengths=ends(bench.lengths), limit=2)
        item = replace(item, distances=ends(bench.distances))
        if bench.name in ("longmemeval_m", "ruler_distance"):
            methods = HarnessConfig.methods
            item = replace(item, methods=tuple(m for m in methods if m != "notes"))
        out.append(item)
    return tuple(out)


def repro() -> tuple[Bench, ...]:
    """Reference protocol verification on Qwen3-4B / Qwen3-4B-Instruct-2507."""
    paired = ("full", "nodoc")
    qwen3 = Bench(
        "quality",
        methods=paired,
        model="Qwen/Qwen3-4B",
        revision="1cfa9a7208912126459214e8b04321603b3df60c",
        thinking=True,
        max_answer=2048,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
    )
    instruct = replace(
        qwen3,
        name="longhealth",
        model=RIVAL_LM,
        revision=RIVAL_REVISION,
    )
    instruct = replace(instruct, thinking=False, temperature=0.7, top_p=0.8)
    return (qwen3, replace(qwen3, name="qasper"), instruct)


def rivals() -> tuple[Bench, ...]:
    """External memory and compression baselines on Qwen3-4B-Instruct-2507."""
    lm = {"model": RIVAL_LM, "revision": RIVAL_REVISION}
    document = ("full", "nodoc", "deltamem", "d2l", "lclm", "am")
    long_am = ("full", "nodoc", "window", "deltamem", "d2l", "lclm", "am")
    long = ("full", "nodoc", "window", "deltamem", "d2l", "lclm")
    multikey = ("niah_multikey_1", "niah_multikey_2", "niah_multikey_3")
    return (
        Bench("longhealth", methods=document, max_answer=2048, **lm),
        Bench("narrativeqa", methods=document, max_answer=128, **lm),
        Bench("quality", methods=document, max_answer=2048, **lm),
        Bench("qasper", methods=document, max_answer=2048, **lm),
        Bench("longmemeval_s", methods=long_am, max_answer=500, **lm),
        Bench("babilong", BABILONG_TASKS, (128 * K, 512 * K), 100, long_am, max_answer=20, **lm),
        Bench("ruler", multikey, (512 * K,), 100, long, max_answer=128, **lm),
        Bench("longmemeval_m", methods=long, max_answer=500, **lm),
    )


def fwem_ablate() -> tuple[Bench, ...]:
    """Read-policy ablations and gate threshold sweep."""
    doc_ablate = (
        "fwem_doc_tau_m05",
        "fwem_doc_tau_m03",
        "fwem_doc_tau_p03",
        "fwem_doc_tau_p05",
        "fwem_doc_noread",
        "fwem_doc_fixed",
        "fwem_doc_always",
    )
    win_ablate = (
        "fwem_tau_m05",
        "fwem_tau_m03",
        "fwem_tau_p03",
        "fwem_tau_p05",
        "fwem_noread",
        "fwem_fixed",
        "fwem_always",
    )
    return (
        Bench("quality", methods=doc_ablate, max_answer=2048),
        Bench("longhealth", methods=(*win_ablate, *doc_ablate), max_answer=2048),
        Bench("qasper", methods=doc_ablate, max_answer=2048),
        Bench("narrativeqa", methods=win_ablate, max_answer=128),
        Bench("babilong", ("qa1",), (128 * K, 512 * K), 100, win_ablate, max_answer=20),
    )


def stage_ablate() -> tuple[Bench, ...]:
    """Training-stage checkpoint ablation plan."""
    return (
        Bench("longhealth", methods=("fwem",), max_answer=2048),
        Bench("babilong", ("qa1",), (512 * K,), 100, ("fwem",), max_answer=20),
    )


PLANS = {
    "scan": scan,
    "table": table,
    "front": front,
    "baselines": baselines,
    "distance": distance,
    "smoke": smoke,
    "repro": repro,
    "rivals": rivals,
    "fwem_ablate": fwem_ablate,
    "stage_ablate": stage_ablate,
}


@dataclass
class HarnessConfig:
    """Evaluation harness configuration."""

    plan: str = field(default_factory=lambda: os.environ.get("FWEM_EVAL_PLAN", "baselines"))
    data: Path = field(default_factory=lambda: env_path("FWEM_DATA", "data") / "eval")
    repos: Path = field(default_factory=lambda: env_path("FWEM_REPOS", "repos"))
    out: Path = field(default_factory=lambda: env_path("FWEM_CKPT", "checkpoints") / "eval")
    model: str = ModelConfig.lm
    revision: str | None = ModelConfig.revision
    fwem_repo: str = field(default_factory=lambda: os.environ.get("FWEM_REPO", ""))
    fwem_file: str = field(default_factory=lambda: os.environ.get("FWEM_FILE", ""))
    fwem_revision: str | None = field(
        default_factory=lambda: os.environ.get("FWEM_REVISION") or None
    )
    fwem_path: Path | None = field(
        default_factory=lambda: Path(p) if (p := os.environ.get("FWEM_PATH")) else None
    )
    methods: tuple[str, ...] = ("full", "nodoc", "window", "rag", "notes", "stream", "fwem")
    window: int = 8192
    write: int = 4096
    native: int = 262144
    yarn: tuple[float, ...] = (2.0, 4.0)
    longest: int = 1010000
    max_answer: int = 128
    passage: int = 512
    overlap: int = 64
    retrieved: float = 0.5
    notes: int = 1024
    notes_question: bool = False
    batch: int = 64
    notes_batch: int = 256
    yarn_batch: int = 8
    tp: int = 1
    engine: dict = field(default_factory=dict)
    judge: str = JUDGE_MODEL
    judge_len: int = 8192
    judge_tokens: int = 1024
    judge_engine: dict = field(default_factory=dict)
    seed: int = 0
    report_interval: float = field(
        default_factory=lambda: float(
            (os.environ.get("FWEM_EVAL_REPORT_INTERVAL") or "").strip() or "1800"
        )
    )

    def __post_init__(self) -> None:
        stage = (os.environ.get("FWEM_EVAL_STAGE") or os.environ.get("FWEM_EVAL_TAG") or "").strip()
        if self.plan == "stage_ablate" and stage:
            if "/" in stage or ".." in stage:
                raise ValueError(f"Invalid FWEM_EVAL_STAGE: {stage!r}.")
            self.plan = f"{STAGE_PREFIX}{stage}"
        if not self.fwem_repo:
            self.fwem_repo = FWEM_REPO
        if not self.fwem_file:
            self.fwem_file = FWEM_FILE

    @property
    def stage_name(self) -> str | None:
        """Training stage suffix of a `stage_ablate-<stage>` plan, or None."""
        if self.plan.startswith(STAGE_PREFIX):
            return self.plan.removeprefix(STAGE_PREFIX) or None
        return None

    @property
    def is_stage_ablate(self) -> bool:
        """True if `plan` is `stage_ablate` or `stage_ablate-<stage>`."""
        return self.plan == "stage_ablate" or self.plan.startswith(STAGE_PREFIX)

    @property
    def benches(self) -> tuple[Bench, ...]:
        """Benchmarks in `plan`."""
        if self.stage_name is not None:
            return stage_ablate()
        return PLANS[self.plan]()

    def methods_of(self, bench: Bench) -> tuple[str, ...]:
        """Methods to evaluate for `bench`."""
        return bench.methods or self.methods

    def model_of(self, bench: Bench) -> tuple[str, str | None]:
        """Backbone repo and revision for `bench`."""
        return (bench.model, bench.revision) if bench.model else (self.model, self.revision)

    def answer_of(self, bench: Bench) -> int:
        """Max generated answer tokens for `bench`."""
        return bench.max_answer or self.max_answer

    def yarn_limit(self, factor: float) -> int:
        """Context limit for YaRN scaling `factor`."""
        return min(int(factor * self.native), self.longest)

    def factor_of(self, tokens: int) -> float:
        """Smallest YaRN factor covering `tokens`."""
        if tokens <= self.native:
            return 1.0
        for factor in sorted(self.yarn):
            if tokens <= self.yarn_limit(factor):
                return factor
        return max(self.yarn, default=1.0)

    @property
    def full_limit(self) -> int:
        """Largest supported full-context token budget."""
        return max(self.yarn_limit(factor) for factor in (1.0, *self.yarn))


@dataclass
class AnalyzeConfig:
    """Mechanistic and interpretability analysis configuration."""

    data: Path = field(default_factory=lambda: env_path("FWEM_DATA", "data") / "eval")
    pretrain: Path = field(default_factory=lambda: env_path("FWEM_DATA", "data") / "pretrain")
    out: Path = field(default_factory=lambda: env_path("FWEM_CKPT", "checkpoints") / "eval")
    model: str = ModelConfig.lm
    revision: str | None = ModelConfig.revision
    fwem_repo: str = field(default_factory=lambda: os.environ.get("FWEM_REPO", FWEM_REPO))
    fwem_file: str = field(default_factory=lambda: os.environ.get("FWEM_FILE", FWEM_FILE))
    fwem_revision: str | None = field(
        default_factory=lambda: os.environ.get("FWEM_REVISION") or None
    )
    fwem_path: Path | None = field(
        default_factory=lambda: Path(p) if (p := os.environ.get("FWEM_PATH")) else None
    )
    window: int = 8192
    write: int = 4096
    attribution_per_distance: int = 8
    gate_docs: int = 12
    gate_questions: int = 4
    cluster_docs: int = 16
    cluster_writes_per_doc: int = 8
    memory_reads: int = 200
    vocab_top: int = 50
    max_answer: int = 128
    seed: int = 0

    def harness(self) -> HarnessConfig:
        """Builds a `HarnessConfig` sharing checkpoint and path settings."""
        return HarnessConfig(
            data=self.data,
            out=self.out,
            model=self.model,
            revision=self.revision,
            fwem_repo=self.fwem_repo,
            fwem_file=self.fwem_file,
            fwem_revision=self.fwem_revision,
            fwem_path=self.fwem_path,
            window=self.window,
            write=self.write,
            max_answer=self.max_answer,
            seed=self.seed,
        )


@dataclass
class RetentionConfig:
    """Base-model capability retention evaluation configuration."""

    out: Path = field(default_factory=lambda: env_path("FWEM_CKPT", "checkpoints") / "eval")
    model: str = ModelConfig.lm
    revision: str | None = ModelConfig.revision
    fwem_repo: str = field(default_factory=lambda: os.environ.get("FWEM_REPO", FWEM_REPO))
    fwem_file: str = field(default_factory=lambda: os.environ.get("FWEM_FILE", FWEM_FILE))
    fwem_revision: str | None = field(
        default_factory=lambda: os.environ.get("FWEM_REVISION") or None
    )
    fwem_path: Path | None = field(
        default_factory=lambda: Path(p) if (p := os.environ.get("FWEM_PATH")) else None
    )
    benchmarks: tuple[str, ...] = RETENTION_BENCHMARKS
    methods: tuple[str, ...] = RETENTION_METHODS
    limit: int = 0
    mmlu_repo: str = "cais/mmlu"
    mmlu_config: str = "all"
    mmlu_split: str = "test"
    gsm8k_repo: str = "openai/gsm8k"
    gsm8k_config: str = "main"
    gsm8k_split: str = "test"
    ifeval_repo: str = "google/IFEval"
    ifeval_split: str = "train"
    mmlu_max_answer: int = 32
    gsm8k_max_answer: int = 512
    ifeval_max_answer: int = 1024
    seed: int = 0

    def max_answer_of(self, bench: str) -> int:
        """Returns the greedy answer budget for `bench`."""
        budgets = {
            "mmlu": self.mmlu_max_answer,
            "gsm8k": self.gsm8k_max_answer,
            "ifeval": self.ifeval_max_answer,
        }
        if bench not in budgets:
            raise ValueError(f"Unknown retention benchmark: {bench}.")
        return budgets[bench]

    def harness(self) -> HarnessConfig:
        """Builds a `HarnessConfig` sharing checkpoint and path settings."""
        return HarnessConfig(
            plan="retention",
            out=self.out,
            model=self.model,
            revision=self.revision,
            fwem_repo=self.fwem_repo,
            fwem_file=self.fwem_file,
            fwem_revision=self.fwem_revision,
            fwem_path=self.fwem_path,
            seed=self.seed,
        )
