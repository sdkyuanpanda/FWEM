"""Writes the samples of every benchmark of the harness, one JSONL file each."""

from fwem.eval import benchmarks
from fwem.eval.config import HarnessConfig
from fwem.eval.sample import write_samples


def main(cfg: HarnessConfig | None = None) -> None:
    """Writes the samples of each benchmark of the plan that has no file yet."""
    cfg = cfg or HarnessConfig()
    planned = {bench.name for bench in cfg.benches}
    for name in [name for name in benchmarks.BENCHMARKS if name in planned]:
        path = cfg.data / f"{name}.jsonl"
        if path.exists():
            print(f"{name}: {path} exists", flush=True)
            continue
        part = path.with_name(f"{name}.jsonl.part")
        count = write_samples(part, benchmarks.prepare(name, cfg))
        part.rename(path)
        print(f"{name}: {count} samples in {path}", flush=True)


if __name__ == "__main__":
    main()
