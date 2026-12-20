# Fast Weight External Memory (FWEM)

**Samuel Yuan\*, Hongning Wang\*, Kaku Benti\***  
MIT  
*\*Equal contribution*

[![arXiv](https://img.shields.io/badge/arXiv-2612.27029-b31b1b.svg)](https://arxiv.org/abs/2612.27029)
[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-FWEM--Qwen3.5--4B--v1-yellow.svg)](https://huggingface.co/sdkyuan/FWEM-Qwen3.5-4B-v1)
[![Code License: AGPL v3](https://img.shields.io/badge/Code%20License-AGPL%20v3-blue.svg)](LICENSE)
[![Weights License: MIT](https://img.shields.io/badge/Weights%20License-MIT-green.svg)](#license)

![FWEM Architecture](assets/architecture.svg)

**Fast Weight External Memory (FWEM)** augments `Qwen/Qwen3.5-4B` with a simple external fast weight memory MLP. The MLP is written and read from via forward passes of the LM. We think of memory as just another modality, and introduce the idea of "memory tokens" as well.

This is a simplified implementation of the inference and eval code in PyTorch.

## Install

Requires Python 3.11+ and PyTorch 2.14+.

```bash
git clone https://github.com/sdkyuanpanda/FWEM.git
cd FWEM
pip install -e .
```

## Quickstart

Pretrained weights (`model.safetensors` + `config.json`) are hosted at [`sdkyuan/FWEM-Qwen3.5-4B-v1`](https://huggingface.co/sdkyuan/FWEM-Qwen3.5-4B-v1) under the MIT License.

```bash
python examples/quickstart.py
```

To load weights from a local directory instead of Hugging Face:

```bash
FWEM_PATH=/path/to/export python examples/quickstart.py
```

## Evaluation

LongHealth, QuALITY, and QASPER read benchmark data from `repos/compaction` (or `$FWEM_REPOS/compaction`):

```bash
git clone https://github.com/adamzweiger/compaction repos/compaction

# Prepare benchmark JSONL files
python -m fwem.eval.prepare

# Run FWEM evaluation
FWEM_EVAL_PLAN=baselines python -m fwem.eval.fwem

# Summarize scores with 95% bootstrap confidence intervals
FWEM_EVAL_PLAN=baselines python -m fwem.eval.report
```

## Citation

```bibtex
@misc{yuan2026fastweightexternalmemory,
      title={Fast Weight External Memory}, 
      author={Samuel Yuan and Hongning Wang and Kaku Benti},
      year={2026},
      eprint={2612.27029},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2612.27029}, 
}
```

## License

Copyright (C) 2026 Samuel Yuan, Hongning Wang, and Kaku Benti.

- **Codebase:** [GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE)
- **Model Weights:** MIT License
