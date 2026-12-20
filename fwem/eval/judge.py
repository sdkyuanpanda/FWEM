"""Scores of the answers that an LM judges (LongMemEval), with `HarnessConfig.judge` in vLLM."""

import functools
import json
import os
from collections.abc import Callable
from pathlib import Path

from fwem.eval import benchmarks, metrics
from fwem.eval.baselines import repair, text_only
from fwem.eval.config import HarnessConfig
from fwem.eval.sample import read_rows

Ask = Callable[[list[list[dict]]], list[str]]


def rewrite(path: Path, rows: list[dict]) -> None:
    """Writes result rows to a new file, which then takes the place of `path`."""
    new = path.with_name(path.name + ".tmp")
    with new.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    os.replace(new, path)


def judge(cfg: HarnessConfig, ask: Ask) -> int:
    """Scores the rows of the plan that the judge scores and that have no score."""
    count = 0
    for bench in cfg.benches:
        files = sorted((cfg.out / cfg.plan / bench.name).glob("*.jsonl"))
        if not files:
            continue
        samples = {sample.id: sample for sample in benchmarks.load(bench, cfg)}
        for path in files:
            repair(path)
            rows = read_rows(path)
            todo = []
            for row in rows:
                sample = samples.get(row["id"])
                if "score" not in row and sample and benchmarks.judged(sample):
                    todo.append((row, sample))
            for first in range(0, len(todo), cfg.batch):
                part = todo[first : first + cfg.batch]
                chats = []
                for row, sample in part:
                    answer = metrics.strip_thinking(row["answer"])
                    chats.append(benchmarks.judge_prompt(sample, answer))
                for (row, _), text in zip(part, ask(chats), strict=True):
                    row.update(score=benchmarks.judge_score(text), judge=text)
                rewrite(path, rows)
                count += len(part)
                print(json.dumps({"file": str(path), "judged": count}), flush=True)
    return count


def engine(cfg: HarnessConfig) -> Ask:
    """Loads the judge in vLLM."""
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=cfg.judge,
        tensor_parallel_size=cfg.tp,
        max_model_len=cfg.judge_len,
        trust_remote_code=True,
        **text_only(),
        **cfg.judge_engine,
    )
    greedy = SamplingParams(temperature=0.0, max_tokens=cfg.judge_tokens)

    def ask(chats: list[list[dict]]) -> list[str]:
        think = {"enable_thinking": False}
        outs = llm.chat(chats, greedy, chat_template_kwargs=think, use_tqdm=False)
        return [out.outputs[0].text for out in outs]

    return ask


def main(cfg: HarnessConfig | None = None) -> None:
    """Scores the rows of the plan that the judge scores. The judge loads at its first call."""
    cfg = cfg or HarnessConfig()
    load = functools.cache(functools.partial(engine, cfg))

    def ask(chats: list[list[dict]]) -> list[str]:
        return load()(chats)

    count = judge(cfg, ask)
    print(json.dumps({"plan": cfg.plan, "judged": count}), flush=True)


if __name__ == "__main__":
    main()
