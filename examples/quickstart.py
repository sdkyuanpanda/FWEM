"""Minimal inference example for Fast Weight External Memory (FWEM).

Usage:
  python examples/quickstart.py
  FWEM_PATH=/path/to/local/export python examples/quickstart.py
"""

from fwem.eval.baselines import chat, encode
from fwem.eval.config import HarnessConfig
from fwem.eval.fwem import Policy, load
from fwem.format import ENDS, SYSTEM


def main() -> None:
    """Loads FWEM, writes an evicted document into a Store, and answers a question."""
    cfg = HarnessConfig()
    tokenizer, runner = load(cfg, cfg.model, cfg.revision)

    document = (
        "Project Atlas archive entry 14: The backup calibration key for Observatory Delta "
        "was moved to Vault 7B on October 12 by Dr. Elena Vance."
    )
    question = "Where was the backup calibration key for Observatory Delta moved?"

    doc_ids = encode(tokenizer, document)
    store, writes = runner.write(doc_ids, chunk=cfg.write)

    prompt_ids = chat(
        tokenizer,
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}],
        thinking=False,
    )
    ends = tuple(encode(tokenizer, end)[0] for end in ENDS)
    policy = Policy(setting="document", mode="gate")

    blind_ids, _, _, _, _ = runner.answer(prompt_ids, ends, limit=64, store=None, policy=policy)
    out_ids, reads, reads_start, gate_start, _ = runner.answer(
        prompt_ids,
        ends,
        limit=64,
        store=store,
        policy=policy,
    )
    blind = tokenizer.decode(blind_ids, skip_special_tokens=True).strip()
    answer = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
    print(f"Without memory: {blind}")
    print(f"Writes: {writes} | Reads: {reads} (start={reads_start}, p0={gate_start:.3f})")
    print(f"With FWEM: {answer}")


if __name__ == "__main__":
    main()
