"""FWEM evaluation in the paper harness: sliding-window, pure-document, and read ablations."""

import functools
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

import torch
from einops import rearrange

from fwem.models import FWEM, Store
from fwem.models.cache import fork

# isort: split
from transformers import AutoTokenizer, PreTrainedTokenizerBase
from transformers.cache_utils import Cache

from fwem.checkpoint import (
    TRAINING_ONLY_PARTS,
    load_weights,
    model_config_from_dict,
    resolve_files,
)
from fwem.config import ModelConfig
from fwem.eval import benchmarks
from fwem.eval.baselines import THINK, ask, encode, mine, opened, repair, result_file, shard_of
from fwem.eval.config import Bench, HarnessConfig
from fwem.eval.sample import Sample, append_rows, done_in_dir, row_fields
from fwem.format import ENDS, write_start

CHUNK = 4096
PREFIX_MIN = 64
MODES = ("gate", "none", "fixed", "always")
SETTINGS = ("window", "document")


@dataclass(frozen=True)
class Policy:
    """Context setting and read policy of one FWEM evaluation method."""

    setting: str
    mode: str = "gate"
    threshold: float = 0.0
    fixed_reads: int = 16


POLICIES: dict[str, Policy] = {
    "fwem": Policy("window"),
    "fwem_tau_m05": Policy("window", "gate", -0.5),
    "fwem_tau_m03": Policy("window", "gate", -0.3),
    "fwem_tau_p03": Policy("window", "gate", 0.3),
    "fwem_tau_p05": Policy("window", "gate", 0.5),
    "fwem_noread": Policy("window", "none"),
    "fwem_fixed": Policy("window", "fixed", fixed_reads=16),
    "fwem_always": Policy("window", "always"),
    "fwem_doc": Policy("document"),
    "fwem_doc_tau_m05": Policy("document", "gate", -0.5),
    "fwem_doc_tau_m03": Policy("document", "gate", -0.3),
    "fwem_doc_tau_p03": Policy("document", "gate", 0.3),
    "fwem_doc_tau_p05": Policy("document", "gate", 0.5),
    "fwem_doc_noread": Policy("document", "none"),
    "fwem_doc_fixed": Policy("document", "fixed", fixed_reads=16),
    "fwem_doc_always": Policy("document", "always"),
}
METHODS: tuple[str, ...] = tuple(POLICIES)


class Memory(Protocol):
    """FWEM interface used by `answers` and `run`. A test gives a stand-in."""

    def write(self, ids: list[int], chunk: int) -> tuple[Store | None, int]:
        """Writes token ids to a blank store in chunks of `chunk`."""

    def prefill_prefix(self, ids: list[int]) -> Cache:
        """Prefills a shared prompt prefix into a new cache."""

    def answer(
        self,
        prompt: list[int],
        ends: tuple[int, ...],
        limit: int,
        store: Store | None,
        policy: Policy,
        base_cache: Cache | None = None,
    ) -> tuple[list[int], int, int, float, bool]:
        """Generates one greedy answer using `store` and `policy`."""


class FWEMRunner:
    """Loaded FWEM model with write, prefill, and greedy policy-controlled decoding."""

    def __init__(self, model: FWEM, tokenizer: PreTrainedTokenizerBase):
        """Wraps a loaded `FWEM` model and its tokenizer."""
        self.model = model
        self.device = model.backbone.lm.device
        given = encode(tokenizer, write_start())
        self.given = torch.tensor(given, dtype=torch.long, device=self.device)

    @torch.no_grad()
    def write(self, ids: list[int], chunk: int) -> tuple[Store | None, int]:
        """Writes token ids to a blank store in sequential chunks of `chunk` tokens."""
        if chunk <= 0:
            raise ValueError(f"Write chunk size must be positive, got {chunk}.")
        if not ids:
            return None, 0
        store = self.model.blank()
        writes = 0
        for first in range(0, len(ids), chunk):
            part = torch.tensor(ids[first : first + chunk], dtype=torch.long, device=self.device)
            states = self.model.text_states(torch.cat([self.given, part]), store)
            store = store.add(*self.model.writer(states))
            writes += 1
        return store, writes

    @torch.no_grad()
    def prefill(self, ids: list[int], cache: Cache) -> torch.Tensor:
        """Runs the backbone over `ids` in chunks of `CHUNK` tokens and appends to `cache`."""
        if not ids:
            raise ValueError("Cannot prefill empty token ids.")
        tokens = torch.tensor(ids, dtype=torch.long, device=self.device)
        for part in tokens.split(CHUNK):
            hidden = self.model.backbone(part, cache)
        return hidden[-1]

    @torch.no_grad()
    def prefill_prefix(self, ids: list[int]) -> Cache:
        """Prefills a shared prompt prefix into a new pre-allocated cache."""
        cache = self.model.backbone.cache(size=len(ids))
        self.prefill(ids, cache)
        return cache

    def _should_read(
        self,
        state: torch.Tensor,
        store: Store | None,
        policy: Policy,
        emitted: int,
        row: int,
        reads: int,
        most: int,
        total: int,
    ) -> bool:
        if store is None or row >= most or reads >= total:
            return False
        if policy.mode == "gate":
            return self.model.reader.logit(state).item() >= policy.threshold
        if policy.mode == "none":
            return False
        if policy.mode == "fixed":
            return emitted == 0 and row < min(policy.fixed_reads, most)
        return row == 0

    @torch.no_grad()
    def decode(
        self,
        state: torch.Tensor,
        cache: Cache,
        ends: tuple[int, ...],
        limit: int,
        store: Store | None,
        policy: Policy,
    ) -> tuple[list[int], int, int, float, bool]:
        """Generates one greedy answer from a prefilled prompt state and cache."""
        if policy.mode not in MODES:
            raise ValueError(f"Unknown read policy mode: {policy.mode}.")
        gate_start = float(self.model.reader.logit(state).sigmoid().item())
        most, total = self.model.cfg.max_reads, self.model.cfg.answer_reads
        out: list[int] = []
        reads, reads_start, row = 0, 0, 0
        while len(out) < limit:
            if self._should_read(state, store, policy, len(out), row, reads, most, total):
                token = self.model.reader(state, store)
                state = self.model.backbone(rearrange(token, "d -> 1 d"), cache)[0]
                reads, row = reads + 1, row + 1
                if not out:
                    reads_start += 1
                continue
            token = self.model.backbone.logits(state).argmax(-1)
            if token.item() in ends:
                return out, reads, reads_start, gate_start, True
            out.append(token.item())
            state = self.model.backbone(rearrange(token, "-> 1"), cache)[0]
            row = 0
        return out, reads, reads_start, gate_start, False

    @torch.no_grad()
    def answer(
        self,
        prompt: list[int],
        ends: tuple[int, ...],
        limit: int,
        store: Store | None,
        policy: Policy,
        base_cache: Cache | None = None,
    ) -> tuple[list[int], int, int, float, bool]:
        """Prefills `prompt` (optionally after `base_cache`) and decodes one greedy answer."""
        read_room = 0 if store is None or policy.mode == "none" else self.model.cfg.answer_reads
        extra = len(prompt) + limit + read_room
        cache = (
            self.model.backbone.cache(size=extra)
            if base_cache is None
            else fork(base_cache, size=extra)
        )
        state = self.prefill(prompt, cache)
        return self.decode(state, cache, ends, limit, store, policy)


def fetch(cfg: HarnessConfig) -> Path:
    """Returns the local path of the FWEM weights file, downloading from the Hub if needed."""
    source: Path | str = cfg.fwem_path if cfg.fwem_path is not None else cfg.fwem_repo
    weights_path, _ = resolve_files(source, filename=cfg.fwem_file, revision=cfg.fwem_revision)
    return weights_path


def model_config(ckpt: dict) -> ModelConfig:
    """Reconstructs `ModelConfig` from a legacy `.pt` checkpoint dict."""
    return model_config_from_dict(ckpt["cfg"]["model"])


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load(
    cfg: HarnessConfig, model: str, revision: str | None
) -> tuple[PreTrainedTokenizerBase, FWEMRunner]:
    """Loads FWEM weights (safetensors or `.pt`), verifies backbone/modules, and logs provenance."""
    source: Path | str = cfg.fwem_path if cfg.fwem_path is not None else cfg.fwem_repo
    mcfg, saved_model, step, path = load_weights(
        source, filename=cfg.fwem_file, revision=cfg.fwem_revision
    )
    if mcfg.lm != model:
        raise ValueError(f"Checkpoint LM {mcfg.lm!r} does not match benchmark LM {model!r}.")
    if mcfg.revision is None:
        mcfg = replace(mcfg, revision=revision)
    elif revision is not None and mcfg.revision != revision:
        raise ValueError(
            f"Checkpoint revision {mcfg.revision!r} does not match benchmark revision {revision!r}."
        )
    device = _device()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    fwem_model = FWEM.from_pretrained(mcfg, device)
    parts = fwem_model.modules_to_save()
    if set(saved_model) - TRAINING_ONLY_PARTS != set(parts):
        raise ValueError(f"{path} has model parts {sorted(saved_model)}, expected {sorted(parts)}.")
    for name, module in parts.items():
        module.load_state_dict(saved_model[name], strict=True)
    fwem_model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    info = {
        "method": "fwem",
        "checkpoint": str(path),
        "repo": cfg.fwem_repo,
        "file": cfg.fwem_file,
        "step": step,
        "lora": mcfg.lora,
        "max_reads": mcfg.max_reads,
        "answer_reads": mcfg.answer_reads,
    }
    print(json.dumps(info), flush=True)
    return tokenizer, FWEMRunner(fwem_model, tokenizer)


def inputs(
    cfg: HarnessConfig, tokenizer: PreTrainedTokenizerBase, policy: Policy, sample: Sample
) -> tuple[list[int], str]:
    """Splits a sample context into tokens to write to memory and text kept in the prompt."""
    if policy.setting not in SETTINGS:
        raise ValueError(f"Unknown FWEM setting: {policy.setting}.")
    if policy.setting == "document":
        return encode(tokenizer, sample.context.strip()), ""
    ids = encode(tokenizer, sample.context)
    if len(ids) <= cfg.window:
        return [], sample.context
    cut = len(ids) - cfg.window
    return ids[:cut], tokenizer.decode(ids[cut:])


def common_prefix(seqs: list[list[int]]) -> int:
    """Returns the longest common token-ID prefix length across `seqs`."""
    if len(seqs) < 2:
        return 0
    bound = min(len(seq) for seq in seqs) - 1
    if bound <= 0:
        return 0
    first = seqs[0]
    for index in range(bound):
        token = first[index]
        if any(seq[index] != token for seq in seqs[1:]):
            return index
    return bound


def answers(
    memory: Memory,
    tokenizer: PreTrainedTokenizerBase,
    bench: Bench,
    cfg: HarnessConfig,
    samples: list[Sample],
    ends: tuple[int, ...],
    method: str,
    written_doc: tuple[Store | None, int, int, str, float] | None = None,
    prompts: list[list[int]] | None = None,
    prefix_cache: tuple[int, Cache, float] | None = None,
) -> Iterator[dict]:
    """Answers all samples of one document for one FWEM method."""
    policy = POLICIES[method]
    if written_doc is None:
        begin = time.perf_counter()
        ids, context = inputs(cfg, tokenizer, policy, samples[0])
        store, writes = memory.write(ids, cfg.write)
        write_seconds = time.perf_counter() - begin
        written = len(ids)
    else:
        store, written, writes, context, write_seconds = written_doc

    rendered = (
        prompts if prompts is not None else [ask(tokenizer, bench, s, context) for s in samples]
    )
    if prefix_cache is not None:
        lcp, base_cache, prefix_share = prefix_cache
    else:
        lcp = common_prefix(rendered)
        base_cache, prefix_share = None, 0.0
        if lcp >= PREFIX_MIN:
            t0 = time.perf_counter()
            base_cache = memory.prefill_prefix(rendered[0][:lcp])
            prefix_share = (time.perf_counter() - t0) / len(samples)

    write_share = write_seconds / len(samples)
    limit = cfg.answer_of(bench)
    for sample, prompt in zip(samples, rendered, strict=True):
        start = time.perf_counter()
        suffix = prompt[lcp:] if base_cache is not None else prompt
        out, reads, reads_start, gate_start, ended = memory.answer(
            suffix, ends, limit, store, policy, base_cache=base_cache
        )
        text = tokenizer.decode(out, skip_special_tokens=True)
        if opened(tokenizer, prompt):
            text = THINK + text
        row = row_fields(sample) | {"method": method, "setting": policy.setting}
        row |= {"answer": text, "answer_tokens": len(out), "capped": not ended}
        row |= {"reads": reads, "reads_start": reads_start, "gate_start": gate_start}
        row |= {"prompt_tokens": len(prompt), "written": written, "writes": writes}
        row |= {
            "write_seconds": write_seconds,
            "seconds": write_share + prefix_share + (time.perf_counter() - start),
        }
        yield row | benchmarks.score(sample, text)


_REPORT_CODE = (
    "import sys; from pathlib import Path; "
    "from fwem.eval.config import HarnessConfig; from fwem.eval import report; "
    "report.main(HarnessConfig(plan=sys.argv[1], out=Path(sys.argv[2]), seed=int(sys.argv[3])))"
)


def done_all(cfg: HarnessConfig, bench: Bench, method: str) -> set[str]:
    """Returns finished sample ids for `method` across all shard files of `bench`."""
    return done_in_dir(cfg.out / cfg.plan / bench.name, method)


class LiveReporter:
    """Non-blocking CPU subprocess publisher for periodic and benchmark-end eval reports."""

    def __init__(
        self,
        cfg: HarnessConfig,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.cfg = cfg
        self.interval = cfg.report_interval
        self._clock = clock
        self._last = clock()
        self._proc: subprocess.Popen[bytes] | None = None

    def _cmd(self) -> list[str]:
        return [
            sys.executable,
            "-c",
            _REPORT_CODE,
            self.cfg.plan,
            str(self.cfg.out),
            str(self.cfg.seed),
        ]

    def _env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        return env

    def trigger(
        self,
        wait_prev: float = 0.0,
        should_stop: Callable[[], bool] | None = None,
    ) -> bool:
        """Spawns a report subprocess if no earlier report is still running."""
        if should_stop is not None and should_stop():
            return False
        if self._proc is not None:
            try:
                code = self._proc.poll()
            except Exception as err:  # noqa: BLE001
                print(
                    f"fwem live report: poll failed ({err!r})",
                    file=sys.stderr,
                    flush=True,
                )
                self._proc = None
                code = 0
            if code is None and wait_prev > 0.0:
                try:
                    code = self._proc.wait(timeout=wait_prev)
                except subprocess.TimeoutExpired:
                    return False
                except Exception as err:  # noqa: BLE001
                    print(
                        f"fwem live report: previous wait failed ({err!r})",
                        file=sys.stderr,
                        flush=True,
                    )
                    self._proc = None
                    code = 0
            if code is None:
                return False
            if code != 0:
                print(
                    f"fwem live report: exited with code {code}",
                    file=sys.stderr,
                    flush=True,
                )
            self._proc = None
        if should_stop is not None and should_stop():
            return False
        try:
            self._proc = subprocess.Popen(
                self._cmd(),
                env=self._env(),
                stdin=subprocess.DEVNULL,
            )
            self._last = self._clock()
            return True
        except Exception as err:  # noqa: BLE001
            print(
                f"fwem live report: failed to start ({err!r})",
                file=sys.stderr,
                flush=True,
            )
            self._proc = None
            return False

    def maybe_publish(self, should_stop: Callable[[], bool] | None = None) -> bool:
        """Triggers a periodic report when `interval > 0` and enough time has elapsed."""
        if self.interval <= 0.0:
            return False
        if self._clock() - self._last < self.interval:
            return False
        return self.trigger(wait_prev=0.0, should_stop=should_stop)

    def close(self, timeout: float = 60.0, terminate_now: bool = False) -> None:
        """Waits cleanly for any in-flight report subprocess, terminating on timeout."""
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if terminate_now:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
            except Exception as err:  # noqa: BLE001
                print(
                    f"fwem live report: shutdown cleanup error ({err!r})",
                    file=sys.stderr,
                    flush=True,
                )
            return
        try:
            code = proc.wait(timeout=timeout)
            if code != 0:
                print(
                    f"fwem live report: exited with code {code}",
                    file=sys.stderr,
                    flush=True,
                )
        except subprocess.TimeoutExpired:
            print(
                f"fwem live report: timed out after {timeout:.1f}s; terminating",
                file=sys.stderr,
                flush=True,
            )
            grace = min(5.0, max(0.2, timeout))
            try:
                proc.terminate()
                proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait()
                except Exception as err:  # noqa: BLE001
                    print(
                        f"fwem live report: kill failed ({err!r})",
                        file=sys.stderr,
                        flush=True,
                    )
            except Exception as err:  # noqa: BLE001
                print(
                    f"fwem live report: cleanup error ({err!r})",
                    file=sys.stderr,
                    flush=True,
                )
        except Exception as err:  # noqa: BLE001
            print(
                f"fwem live report: wait failed ({err!r})",
                file=sys.stderr,
                flush=True,
            )


def run(
    bench: Bench,
    methods: Sequence[str],
    cfg: HarnessConfig,
    loaded: Callable[[], tuple[PreTrainedTokenizerBase, Memory]],
    shard: int = 0,
    shards: int = 1,
    should_stop: Callable[[], bool] | None = None,
    on_progress: Callable[[int], None] | None = None,
) -> dict[str, int]:
    """Runs one or more FWEM methods on unfinished shard samples of a benchmark."""
    unknown = [m for m in methods if m not in POLICIES]
    if unknown:
        raise ValueError(f"Unknown FWEM methods: {unknown}.")
    paths: dict[str, Path] = {}
    finished: dict[str, set[str]] = {}
    counts: dict[str, int] = {}
    by_setting: dict[str, list[str]] = {}
    for method in methods:
        path = result_file(cfg, bench, method, shard, shards)
        repair(path)
        paths[method] = path
        finished[method] = done_all(cfg, bench, method)
        counts[method] = 0
        by_setting.setdefault(POLICIES[method].setting, []).append(method)

    sharded = mine(benchmarks.load(bench, cfg), shard, shards)
    pending: dict[str, dict[str, dict[str, list[Sample]]]] = {}
    for setting, group_methods in by_setting.items():
        docs: dict[str, dict[str, list[Sample]]] = {}
        for sample in sharded:
            for method in group_methods:
                if str(sample.id) not in finished[method]:
                    docs.setdefault(sample.doc, {}).setdefault(method, []).append(sample)
        if docs:
            pending[setting] = docs
    if not pending or (should_stop is not None and should_stop()):
        return counts

    tokenizer, memory = loaded()
    ends = tuple(encode(tokenizer, end)[0] for end in ENDS)
    for setting, docs in pending.items():
        if should_stop is not None and should_stop():
            break
        write_policy = Policy(setting)
        for per_method in docs.values():
            if should_stop is not None and should_stop():
                break
            first_sample = next(iter(per_method.values()))[0]
            begin = time.perf_counter()
            ids, context = inputs(cfg, tokenizer, write_policy, first_sample)
            store, writes = memory.write(ids, cfg.write)
            write_seconds = time.perf_counter() - begin
            written_doc = (store, len(ids), writes, context, write_seconds)
            if should_stop is not None and should_stop():
                del store, written_doc
                break

            prompt_map: dict[str, list[int]] = {}
            for group in per_method.values():
                for s in group:
                    if s.id not in prompt_map:
                        prompt_map[s.id] = ask(tokenizer, bench, s, context)
            all_prompts = [prompt_map[s.id] for group in per_method.values() for s in group]
            lcp = common_prefix(all_prompts)
            prefix_cache: tuple[int, Cache, float] | None = None
            if lcp >= PREFIX_MIN:
                t0 = time.perf_counter()
                prefix_cache = (
                    lcp,
                    memory.prefill_prefix(all_prompts[0][:lcp]),
                    (time.perf_counter() - t0) / len(all_prompts),
                )

            for method, samples in per_method.items():
                if should_stop is not None and should_stop():
                    break
                prompts = [prompt_map[s.id] for s in samples]
                rows = answers(
                    memory,
                    tokenizer,
                    bench,
                    cfg,
                    samples,
                    ends,
                    method,
                    written_doc=written_doc,
                    prompts=prompts,
                    prefix_cache=prefix_cache,
                )
                for row in rows:
                    append_rows(paths[method], [row])
                    counts[method] += 1
                    if should_stop is not None and should_stop():
                        break
                    if on_progress is not None:
                        on_progress(1)
                if should_stop is not None and should_stop():
                    break
            del store, written_doc, prefix_cache
            if should_stop is not None and should_stop():
                break
    return counts


def benches_of(cfg: HarnessConfig) -> list[tuple[Bench, str]]:
    """Returns `(bench, method)` pairs of the plan that FWEM runs on."""
    found: list[tuple[Bench, str]] = []
    for bench in cfg.benches:
        model = cfg.model_of(bench)[0]
        for method in cfg.methods_of(bench):
            if method not in POLICIES:
                continue
            if model != cfg.model or bench.temperature > 0:
                skipped = {"bench": bench.name, "method": method, "skipped": model}
                print(json.dumps(skipped | {"temperature": bench.temperature}), flush=True)
                continue
            found.append((bench, method))
    return found


def main(cfg: HarnessConfig | None = None) -> None:
    """Runs FWEM on every benchmark and policy of the plan that selects it."""
    cfg = cfg or HarnessConfig()
    pairs = benches_of(cfg)
    if not pairs:
        print(json.dumps({"plan": cfg.plan, "method": "fwem", "benches": 0}), flush=True)
        return
    grouped: dict[Bench, list[str]] = {}
    for bench, method in pairs:
        grouped.setdefault(bench, []).append(method)
    shard, shards = shard_of()
    loaders: dict[tuple[str, str | None], Callable[[], tuple[PreTrainedTokenizerBase, FWEM]]] = {}

    stop = False

    def _on_term(_signum: int, _frame: object) -> None:
        nonlocal stop
        stop = True

    reporter = LiveReporter(cfg) if shard == 0 and cfg.report_interval >= 0 else None

    def _on_progress(_new_rows: int) -> None:
        if reporter is not None:
            reporter.maybe_publish(should_stop=lambda: stop)

    installed_term = False
    prev_term = None
    if threading.current_thread() is threading.main_thread():
        prev_term = signal.signal(signal.SIGTERM, _on_term)
        installed_term = True
    try:
        for bench, methods in grouped.items():
            if stop:
                break
            key = cfg.model_of(bench)
            if key not in loaders:
                loaders[key] = functools.cache(functools.partial(load, cfg, *key))
            counts = run(
                bench,
                methods,
                cfg,
                loaders[key],
                shard,
                shards,
                should_stop=lambda: stop,
                on_progress=_on_progress if reporter is not None else None,
            )
            for method, new in counts.items():
                print(
                    json.dumps({"bench": bench.name, "method": method, "new_rows": new}),
                    flush=True,
                )
            if stop:
                print(
                    json.dumps({"bench": bench.name, "shard": shard, "stopped": "SIGTERM"}),
                    flush=True,
                )
                break
            if reporter is not None and any(counts.values()):
                reporter.trigger(wait_prev=15.0, should_stop=lambda: stop)
    finally:
        if installed_term:
            signal.signal(signal.SIGTERM, prev_term)
        if reporter is not None:
            reporter.close(terminate_now=stop)


if __name__ == "__main__":
    main()
