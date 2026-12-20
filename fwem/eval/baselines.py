"""Prompt-based long-context baselines (vLLM)."""

import dataclasses
import functools
import json
import multiprocessing
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import yaml
from transformers import AutoConfig, AutoTokenizer, PreTrainedTokenizerBase

from fwem.eval import benchmarks
from fwem.eval.bm25 import rank
from fwem.eval.config import Bench, HarnessConfig
from fwem.eval.sample import Sample, append_rows, done, row_fields
from fwem.format import ENDS

PROMPTS = Path(__file__).parent / "prompts"

METHODS = ("full", "nodoc", "window", "rag", "notes")
NATIVE, YARN = "native", "yarn"
PASSES = {NATIVE: METHODS, YARN: ("full",)}
ROPE = {
    "mrope_interleaved": True,
    "mrope_section": [11, 11, 10],
    "rope_theta": 10000000,
    "partial_rotary_factor": 0.25,
}
GAP = "\n\n"
NOTE_WORDS = 0.5
NOTES = yaml.safe_load((PROMPTS / "notes.yaml").read_text())
THINK = "<think>\n"

Sampling = tuple[float, float, int]
GREEDY: Sampling = (0.0, 1.0, -1)


class Output(NamedTuple):
    """One output of the engine."""

    text: str
    tokens: int
    capped: bool


Generate = Callable[[list[list[int]], int, Sampling], list[Output]]


class Pass(NamedTuple):
    """One pass of the job, in a process of its own: one LM in one engine."""

    model: str
    revision: str | None
    kind: str
    factor: float = 1.0


def is_backbone(cfg: HarnessConfig, job: Pass) -> bool:
    """True if the LM of a pass is the backbone (`HarnessConfig.model` at its revision)."""
    return (job.model, job.revision) == (cfg.model, cfg.revision)


def passes(cfg: HarnessConfig) -> list[Pass]:
    """Returns the passes of the plan, in their order."""
    found = []
    for bench in cfg.benches:
        methods = set(cfg.methods_of(bench)) & set(METHODS)
        if not methods:
            continue
        native = Pass(*cfg.model_of(bench), NATIVE)
        found.append(native)
        if is_backbone(cfg, native) and "full" in methods:
            found += [native._replace(kind=YARN, factor=f) for f in sorted(cfg.yarn)]
    return list(dict.fromkeys(found))


@functools.cache
def context(model: str, revision: str | None) -> int:
    """Returns the context of an LM in tokens: `max_position_embeddings` of its text config."""
    config = AutoConfig.from_pretrained(model, revision=revision)
    return config.get_text_config().max_position_embeddings


def limit_of(cfg: HarnessConfig, job: Pass) -> int:
    """Returns the most tokens of a prompt and its answer in the engine of a pass."""
    if job.kind == YARN:
        return cfg.yarn_limit(job.factor)
    if is_backbone(cfg, job):
        return cfg.native
    return min(cfg.native, context(job.model, job.revision))


def longest_of(cfg: HarnessConfig, job: Pass) -> int:
    """Returns the most tokens of a prompt and its answer in any engine of the LM of a pass."""
    return cfg.full_limit if is_backbone(cfg, job) else limit_of(cfg, job)


def encode(tok: PreTrainedTokenizerBase, text: str) -> list[int]:
    """Returns the token ids of a text, with no special token added."""
    return tok.encode(text, add_special_tokens=False)


def tail(ids: list[int], n: int) -> list[int]:
    """Returns the last `n` ids. With `n` 0 or less: no id."""
    return ids[max(len(ids) - n, 0) :]


def chat(tok: PreTrainedTokenizerBase, messages: list[dict], thinking: bool = False) -> list[int]:
    """Returns the token ids of a chat up to the open assistant turn."""
    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
    )
    return encode(tok, text)


def ask(tok: PreTrainedTokenizerBase, bench: Bench, sample: Sample, text: str) -> list[int]:
    """Returns the prompt of the answer to a sample with a context, in the mode of its bench."""
    messages = benchmarks.prompt(sample, text, thinking=bench.thinking)
    return chat(tok, messages, bench.thinking)


def sampling_of(bench: Bench) -> Sampling:
    """Returns the sampling of the answers of a benchmark."""
    return bench.temperature, bench.top_p, bench.top_k


def opened(tok: PreTrainedTokenizerBase, ids: list[int]) -> bool:
    """True if a prompt ends with the start of a thought: the answer is the rest of it."""
    return tok.decode(ids[-len(THINK) :]).endswith(THINK)


def asked(sample: Sample) -> str:
    """Returns the question of a sample and its options, one per line."""
    return "\n".join([sample.question, *sample.options])


def factor_of(cfg: HarnessConfig, job: Pass, ids: list[int], answer: int) -> float:
    """Returns the YaRN factor of the engine of a prompt of the LM of a pass. 1: native."""
    return cfg.factor_of(len(ids) + answer) if is_backbone(cfg, job) else 1.0


def later(cfg: HarnessConfig, job: Pass, method: str, sample: Sample, answer: int) -> bool:
    """True if the prompt of a sample surely goes to a later pass of the backbone."""
    if method != "full" or not is_backbone(cfg, job):
        return False
    limit = limit_of(cfg, job)
    return limit < longest_of(cfg, job) and sample.length + answer > limit


def full(
    cfg: HarnessConfig,
    bench: Bench,
    tok: PreTrainedTokenizerBase,
    sample: Sample,
    longest: int,
) -> tuple[list, int]:
    """Returns the prompt of full context, and the tokens that it cut off the input."""
    room = longest - cfg.answer_of(bench)
    ids = ask(tok, bench, sample, sample.context)
    if len(ids) <= room:
        return ids, 0
    context, cut = encode(tok, sample.context), 0
    while len(ids) > room and cut < len(context):
        cut += len(ids) - room
        ids = ask(tok, bench, sample, tok.decode(context[cut:]))
    return ids, cut


def window(cfg: HarnessConfig, tok: PreTrainedTokenizerBase, sample: Sample) -> str:
    """Returns the context of the recent window: the last `cfg.window` tokens of the input."""
    return tok.decode(tail(encode(tok, sample.context), cfg.window))


def merge(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Returns the spans (first, end) in order, with the spans that overlap or touch joined."""
    found = []
    for first, end in sorted(spans):
        if found and first <= found[-1][1]:
            found[-1] = (found[-1][0], max(found[-1][1], end))
        elif end > first:
            found.append((first, end))
    return found


def passages(cfg: HarnessConfig, start: int) -> list[tuple[int, int]]:
    """Returns the spans (first, end) of the passages of the first `start` tokens."""
    step = cfg.passage - cfg.overlap
    if step <= 0:
        raise ValueError(f"overlap {cfg.overlap} is not shorter than a passage ({cfg.passage}).")
    bounds = []
    for first in range(0, start, step):
        bounds.append((first, min(first + cfg.passage, start)))
        if bounds[-1][1] == start:
            break
    return bounds


def rag(cfg: HarnessConfig, tok: PreTrainedTokenizerBase, sample: Sample) -> str:
    """Returns the context of BM25 RAG: retrieved passages of the old text, then the recent text."""
    ids = encode(tok, sample.context)
    recent = round(cfg.window * (1 - cfg.retrieved))
    start = max(len(ids) - recent, 0)
    bounds = passages(cfg, start)
    texts = [tok.decode(ids[first:end]) for first, end in bounds]
    room = cfg.window - recent
    kept = []
    for n in rank(texts, asked(sample)):
        spans = merge([*kept, bounds[n]])
        if sum(end - first for first, end in spans) <= room:
            kept.append(bounds[n])
    spans = merge([*kept, (start, len(ids))])
    return GAP.join(tok.decode(ids[first:end]) for first, end in spans)


def call(
    generate: Generate,
    prompts: list[list[int]],
    limit: int,
    size: int,
    sampling: Sampling = GREEDY,
) -> list[Output]:
    """Generates the outputs of prompts in engine calls of at most `size` prompts."""
    order = sorted(range(len(prompts)), key=lambda n: len(prompts[n]))
    found = {}
    for first in range(0, len(order), size):
        part = order[first : first + size]
        outs = generate([prompts[n] for n in part], limit, sampling)
        found.update(zip(part, outs, strict=True))
    return [found[n] for n in range(len(prompts))]


def split(cfg: HarnessConfig, tok: PreTrainedTokenizerBase, text: str) -> tuple[list, str]:
    """Cuts an input for the notes: the parts that the notes read, and the recent text."""
    ids = encode(tok, text)
    start = max(len(ids) - cfg.window, 0)
    parts = [ids[first : min(first + cfg.write, start)] for first in range(0, start, cfg.write)]
    return parts, tok.decode(ids[start:])


def step(
    cfg: HarnessConfig, tok: PreTrainedTokenizerBase, notes: str, part: list[int], question: str
) -> list[int]:
    """Returns the prompt of one step of the notes."""
    template = NOTES["ask"] if question else NOTES["write"]
    words = round(cfg.notes * NOTE_WORDS)
    fields = {"notes": notes or NOTES["empty"], "part": tok.decode(part), "words": words}
    text = template.format(question=question, **fields)
    return chat(tok, [{"role": "user", "content": text}])


def replace_file(path: Path, text: str) -> None:
    """Writes a text to a new file, which then takes the place of `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_name(path.name + ".tmp")
    new.write_text(text)
    os.replace(new, path)


def sign(cfg: HarnessConfig) -> dict:
    """Returns the settings that the notes of a step depend on, as they go in a state file."""
    return {
        "window": cfg.window,
        "write": cfg.write,
        "notes": cfg.notes,
        "question": cfg.notes_question,
        "prompts": NOTES,
    }


def load_state(cfg: HarnessConfig, state: Path | None) -> dict:
    """Returns the notes of a state file: key -> the notes of `write_notes`."""
    if state is None or not state.exists():
        return {}
    saved = json.loads(state.read_text())
    return saved["readers"] if saved["sign"] == sign(cfg) else {}


def write_notes(
    cfg: HarnessConfig,
    tok: PreTrainedTokenizerBase,
    generate: Generate,
    readers: list[tuple[str, list, str]],
    state: Path | None = None,
) -> list[dict]:
    """Runs the loop of the notes for many readers at once: step n of each in one call."""
    saved = load_state(cfg, state)
    first = {"steps": 0, "notes": "", "tokens": 0, "capped": 0}
    found = [saved.get(key, first) for key, _, _ in readers]
    for n in range(max((len(parts) for _, parts, _ in readers), default=0)):
        active, prompts = [], []
        for r, (_, parts, question) in enumerate(readers):
            if found[r]["steps"] == n < len(parts):
                active.append(r)
                prompts.append(step(cfg, tok, found[r]["notes"], parts[n], question))
        if not active:
            continue
        made = call(generate, prompts, cfg.notes, cfg.notes_batch)
        for r, out in zip(active, made, strict=True):
            capped = found[r]["capped"] + out.capped
            found[r] = {"steps": n + 1, "notes": out.text, "tokens": out.tokens, "capped": capped}
        if state is not None:
            current = {key: found[r] for r, (key, _, _) in enumerate(readers)}
            replace_file(state, json.dumps({"sign": sign(cfg), "readers": current}))
    return found


def noted(
    cfg: HarnessConfig,
    bench: Bench,
    tok: PreTrainedTokenizerBase,
    generate: Generate,
    batch: list[Sample],
    state: Path | None = None,
) -> list[tuple[list[int], dict]]:
    """Returns the prompts of the running notes for a batch of samples."""

    def key(sample: Sample) -> str:
        return sample.id if cfg.notes_question else sample.doc

    firsts = {}
    for sample in batch:
        firsts.setdefault(key(sample), sample)
    cuts = {name: split(cfg, tok, sample.context) for name, sample in firsts.items()}
    readers = []
    for name, sample in firsts.items():
        readers.append((name, cuts[name][0], asked(sample) if cfg.notes_question else ""))
    notes = dict(zip(firsts, write_notes(cfg, tok, generate, readers, state), strict=True))
    found = []
    for sample in batch:
        parts, recent = cuts[key(sample)]
        made = notes[key(sample)]
        context = NOTES["context"].format(notes=made["notes"], recent=recent)
        ids = ask(tok, bench, sample, context if parts else recent)
        fields = {"cut": 0, "notes_tokens": made["tokens"], "notes_capped": made["capped"]}
        found.append((ids, fields))
    return found


def prompts_of(
    cfg: HarnessConfig,
    bench: Bench,
    job: Pass,
    tok: PreTrainedTokenizerBase,
    generate: Generate,
    method: str,
    batch: list[Sample],
    state: Path | None = None,
) -> list[tuple[list[int], dict]]:
    """Returns the prompt of each sample of a batch for one method, and its fields in the row."""
    if method == "full":
        made = [full(cfg, bench, tok, sample, longest_of(cfg, job)) for sample in batch]
        return [(ids, {"cut": cut}) for ids, cut in made]
    if method == "notes":
        return noted(cfg, bench, tok, generate, batch, state)

    def context(sample: Sample) -> str:
        if method == "window":
            return window(cfg, tok, sample)
        if method == "rag":
            return rag(cfg, tok, sample)
        return ""

    return [(ask(tok, bench, sample, context(sample)), {"cut": 0}) for sample in batch]


def row_of(
    sample: Sample, method: str, job: Pass, out: Output, made: tuple, seconds: float
) -> dict:
    """Returns the result row of one sample."""
    ids, fields = made
    row = row_fields(sample) | {"method": method, "engine": job.kind, "factor": job.factor}
    row |= {"answer": out.text, "answer_tokens": out.tokens, "capped": out.capped}
    row |= {"prompt_tokens": len(ids), **fields, "seconds": seconds}
    return row | benchmarks.score(sample, out.text)


def answer_batch(
    cfg: HarnessConfig,
    bench: Bench,
    job: Pass,
    tok: PreTrainedTokenizerBase,
    generate: Generate,
    method: str,
    batch: list[Sample],
    state: Path | None = None,
) -> list[dict]:
    """Answers the samples of a batch whose prompts are for the engine of this pass."""
    begin = time.perf_counter()
    answer = cfg.answer_of(bench)
    made = prompts_of(cfg, bench, job, tok, generate, method, batch, state)
    keep = []
    for n, (ids, _) in enumerate(made):
        if factor_of(cfg, job, ids, answer) == job.factor:
            keep.append(n)
    if not keep:
        return []
    prompts = [made[n][0] for n in keep]
    answers = call(generate, prompts, answer, cfg.batch, sampling_of(bench))
    seconds = (time.perf_counter() - begin) / len(keep)
    rows = []
    for n, ids, out in zip(keep, prompts, answers, strict=True):
        whole = out._replace(text=THINK + out.text) if opened(tok, ids) else out
        rows.append(row_of(batch[n], method, job, whole, made[n], seconds))
    return rows


def batches(samples: list[Sample], size: int) -> list[list[Sample]]:
    """Cuts samples into batches of at most `size` samples, shortest inputs first."""
    docs = {}
    for sample in samples:
        docs.setdefault(sample.doc, []).append(sample)
    found = []
    for group in sorted(docs.values(), key=lambda group: group[0].length):
        if found and len(found[-1]) + len(group) <= size:
            found[-1] += group
        else:
            found.append(list(group))
    return found


def shard_of() -> tuple[int, int]:
    """Returns the shard of this process and the number of shards."""
    shard, shards = int(os.environ.get("FWEM_SHARD", "0")), int(os.environ.get("FWEM_SHARDS", "1"))
    if not 0 <= shard < shards:
        raise ValueError(f"FWEM_SHARD={shard} is not in [0, FWEM_SHARDS={shards}).")
    return shard, shards


def mine(samples: list[Sample], shard: int, shards: int) -> list[Sample]:
    """Returns the samples of one shard: every n-th input (`doc`), with all its samples."""
    docs = list(dict.fromkeys(sample.doc for sample in samples))
    kept = set(docs[shard::shards])
    return [sample for sample in samples if sample.doc in kept]


def result_file(cfg: HarnessConfig, bench: Bench, method: str, shard: int, shards: int) -> Path:
    """Returns the result file of a method on a benchmark, for one shard."""
    name = f"{method}.{shard}.jsonl" if shards > 1 else f"{method}.jsonl"
    return cfg.out / cfg.plan / bench.name / name


def repair(path: Path) -> None:
    """Removes a last line that a stop cut off. The other lines of `append_rows` are whole."""
    if not path.exists():
        return
    end = path.read_bytes().rfind(b"\n") + 1
    if end < path.stat().st_size:
        with path.open("r+b") as f:
            f.truncate(end)


def run(
    cfg: HarnessConfig,
    job: Pass,
    tok: PreTrainedTokenizerBase,
    generate: Generate,
    shard: int = 0,
    shards: int = 1,
) -> None:
    """Runs one pass: the methods of the pass on each benchmark of its LM in the plan."""
    for bench in cfg.benches:
        if cfg.model_of(bench) != (job.model, job.revision):
            continue
        methods = [method for method in cfg.methods_of(bench) if method in PASSES[job.kind]]
        if not methods:
            continue
        samples = mine(benchmarks.load(bench, cfg), shard, shards)
        answer = cfg.answer_of(bench)
        for method in methods:
            path = result_file(cfg, bench, method, shard, shards)
            repair(path)
            finished = done(path)
            todo = [sample for sample in samples if sample.id not in finished]
            todo = [sample for sample in todo if not later(cfg, job, method, sample, answer)]
            state = path.with_suffix(".state") if method == "notes" else None
            size = cfg.notes_batch if method == "notes" else cfg.batch
            size = cfg.yarn_batch if job.kind == YARN else size
            for batch in batches(todo, size):
                rows = answer_batch(cfg, bench, job, tok, generate, method, batch, state)
                append_rows(path, rows)
                if state is not None:
                    state.unlink(missing_ok=True)
                finished.update(row["id"] for row in rows)
                line = {"bench": bench.name, "method": method, "engine": job.kind}
                line |= {"factor": job.factor, "rows": len(finished), "samples": len(samples)}
                print(json.dumps(line), flush=True)


def check_rope(llm: object, factor: float) -> None:
    """Stops a YaRN pass whose engine does not have the YaRN rope."""
    try:
        config = llm.llm_engine.model_config.hf_text_config
    except AttributeError:
        print(json.dumps({"rope": "not found in the engine"}), flush=True)
        return
    rope = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None)
    print(json.dumps({"rope": rope}, default=str), flush=True)
    if not isinstance(rope, dict):
        return
    kind = rope.get("rope_type", rope.get("type"))
    if kind != "yarn" or float(rope.get("factor", 0)) != factor:
        raise RuntimeError(f"The YaRN engine has the rope {rope}, not YaRN of factor {factor}.")


def text_only() -> dict:
    """Returns the engine argument that loads no vision tower, if this vLLM has it."""
    try:
        from vllm.engine.arg_utils import EngineArgs
    except ImportError:
        return {"language_model_only": True}
    known = {field.name for field in dataclasses.fields(EngineArgs)}
    return {"language_model_only": True} if "language_model_only" in known else {}


def engine(cfg: HarnessConfig, job: Pass, stop: tuple[int, ...]) -> Generate:
    """Loads the LM of a pass in vLLM. Only this function calls the model."""
    from vllm import LLM, SamplingParams

    more = {"max_model_len": limit_of(cfg, job)}
    if job.kind == YARN:
        if not is_backbone(cfg, job):
            raise ValueError(f"{job.model}: only the backbone has a YaRN engine.")
        os.environ["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"
        rope = ROPE | {"rope_type": "yarn", "factor": job.factor}
        rope["original_max_position_embeddings"] = cfg.native
        more["hf_overrides"] = {"text_config": {"rope_parameters": rope}}
    llm = LLM(
        model=job.model,
        revision=job.revision,
        tokenizer_revision=job.revision,
        tensor_parallel_size=cfg.tp,
        **text_only(),
        **more,
        **cfg.engine,
    )
    if job.kind == YARN:
        check_rope(llm, job.factor)

    def generate(prompts: list[list[int]], limit: int, sampling: Sampling) -> list[Output]:
        temperature, top_p, top_k = sampling
        params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=cfg.seed,
            max_tokens=limit,
            stop_token_ids=list(stop),
        )
        outs = llm.generate([{"prompt_token_ids": ids} for ids in prompts], params, use_tqdm=False)
        found = []
        for out in outs:
            first = out.outputs[0]
            ids = list(first.token_ids)
            if ids and ids[-1] in stop:
                ids.pop()
            capped = first.finish_reason == "length"
            found.append(Output(first.text.strip(), len(ids), capped))
        return found

    return generate


def work(cfg: HarnessConfig, job: Pass, shard: int, shards: int) -> None:
    """Runs one pass with its LM. The engine loads at its first call."""
    tok = AutoTokenizer.from_pretrained(job.model, revision=job.revision)
    stop = tuple(encode(tok, end)[0] for end in ENDS)
    load = functools.cache(functools.partial(engine, cfg, job, stop))

    def generate(prompts: list[list[int]], limit: int, sampling: Sampling) -> list[Output]:
        return load()(prompts, limit, sampling)

    run(cfg, job, tok, generate, shard, shards)


def main(cfg: HarnessConfig | None = None) -> None:
    """Runs the passes of the plan, each in a process of its own, one after the other."""
    cfg = cfg or HarnessConfig()
    shard, shards = shard_of()
    spawn = multiprocessing.get_context("spawn")
    for job in passes(cfg):
        line = {"pass": job.kind, "factor": job.factor, "model": job.model, "shard": shard}
        print(json.dumps(line), flush=True)
        process = spawn.Process(target=work, args=(cfg, job, shard, shards))
        process.start()
        process.join()
        if process.exitcode:
            name = f"The {job.kind} pass (factor {job.factor:g}) of {job.model}"
            raise RuntimeError(f"{name} stopped with exit code {process.exitcode}.")


if __name__ == "__main__":
    main()
