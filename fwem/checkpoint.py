"""Checkpoint loading and safetensors export for FWEM."""

import json
from dataclasses import asdict, fields
from pathlib import Path, PosixPath, PurePosixPath

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file

from fwem.config import ModelConfig

SAFETENSORS_FILE = "model.safetensors"
CONFIG_FILE = "config.json"
FORMAT_VERSION = "fwem-safetensors-v1"
TRAINING_ONLY_PARTS = frozenset({"contrast", "parts"})

SAFE_GLOBALS = [
    Path,
    PosixPath,
    PurePosixPath,
    (PosixPath, "pathlib.PosixPath"),
    (PosixPath, "pathlib._local.PosixPath"),
    (PurePosixPath, "pathlib.PurePosixPath"),
    (PurePosixPath, "pathlib._local.PurePosixPath"),
]


def model_config_from_dict(saved: dict) -> ModelConfig:
    """Reconstructs `ModelConfig` from a serialized dict."""
    valid = {f.name for f in fields(ModelConfig)}
    kwargs = {k: v for k, v in saved.items() if k in valid}
    if "lora_targets" in kwargs and isinstance(kwargs["lora_targets"], list):
        kwargs["lora_targets"] = tuple(kwargs["lora_targets"])
    return ModelConfig(**kwargs)


def _load_pt(path: Path) -> tuple[ModelConfig, dict[str, dict[str, torch.Tensor]], int | None]:
    with torch.serialization.safe_globals(SAFE_GLOBALS):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    mcfg = model_config_from_dict(ckpt["cfg"]["model"])
    parts = {k: v for k, v in ckpt["model"].items() if k not in TRAINING_ONLY_PARTS}
    step = ckpt.get("step")
    return mcfg, parts, int(step) if step is not None else None


def _load_safetensors(
    weights_path: Path, config_path: Path
) -> tuple[ModelConfig, dict[str, dict[str, torch.Tensor]], int | None]:
    meta = json.loads(config_path.read_text())
    mcfg = model_config_from_dict(meta["model"])
    flat = load_file(str(weights_path), device="cpu")
    parts: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in flat.items():
        if "." not in key:
            raise ValueError(f"Expected '<part>.<param>' tensor key, got {key!r}.")
        part, name = key.split(".", 1)
        if part in TRAINING_ONLY_PARTS:
            continue
        parts.setdefault(part, {})[name] = tensor
    step = meta.get("step")
    return mcfg, parts, int(step) if step is not None else None


def resolve_files(
    source: Path | str,
    *,
    filename: str = SAFETENSORS_FILE,
    revision: str | None = None,
) -> tuple[Path, Path | None]:
    """Resolves local or Hugging Face Hub checkpoint file paths."""
    local = Path(source)
    if local.is_dir():
        target = local / filename
        if target.is_file():
            if target.suffix == ".safetensors":
                cfg_path = target.with_name(CONFIG_FILE)
                if not cfg_path.is_file():
                    raise FileNotFoundError(f"Missing sibling {CONFIG_FILE} next to {target}.")
                return target, cfg_path
            return target, None
        for candidate in ("best.pt", "last.pt"):
            pt_path = local / candidate
            if pt_path.is_file():
                return pt_path, None
        raise FileNotFoundError(f"No {filename}+{CONFIG_FILE} or best.pt/last.pt found in {local}.")
    if local.is_file():
        if local.suffix == ".safetensors":
            cfg_path = local.with_name(CONFIG_FILE)
            if not cfg_path.is_file():
                raise FileNotFoundError(f"Missing sibling {CONFIG_FILE} next to {local}.")
            return local, cfg_path
        return local, None
    if isinstance(source, Path):
        raise FileNotFoundError(f"FWEM checkpoint not found: {source}")

    weights_path = Path(hf_hub_download(repo_id=source, filename=filename, revision=revision))
    if filename.endswith(".safetensors"):
        cfg_name = str(Path(filename).with_name(CONFIG_FILE))
        config_path = Path(hf_hub_download(repo_id=source, filename=cfg_name, revision=revision))
        return weights_path, config_path
    return weights_path, None


def load_weights(
    source: Path | str,
    *,
    filename: str = SAFETENSORS_FILE,
    revision: str | None = None,
) -> tuple[ModelConfig, dict[str, dict[str, torch.Tensor]], int | None, Path]:
    """Loads `ModelConfig` and module state dicts from safetensors or `.pt`."""
    weights_path, config_path = resolve_files(source, filename=filename, revision=revision)
    if config_path is not None:
        mcfg, parts, step = _load_safetensors(weights_path, config_path)
    else:
        mcfg, parts, step = _load_pt(weights_path)
    return mcfg, parts, step, weights_path


def model_card(mcfg: ModelConfig, repo_id: str, params: int) -> str:
    """Returns a Hugging Face model card with Apache 2.0 license metadata."""
    params_m = params / 1e6
    return f"""---
license: apache-2.0
base_model: {mcfg.lm}
tags:
  - fast-weight-memory
  - neural-memory
  - long-context
  - qwen3.5
  - arxiv:2612.27029
---

# {repo_id.rsplit("/", maxsplit=1)[-1]}

Pretrained **Fast Weight External Memory (FWEM)** weights for `{mcfg.lm}`
({params_m:.1f}M parameters).

- **Paper:** https://arxiv.org/abs/2612.27029
- **Code:** https://github.com/sdkyuanpanda/FWEM
- **License:** Apache 2.0

## Usage

```python
from fwem.eval.config import HarnessConfig
from fwem.eval.fwem import load

cfg = HarnessConfig(fwem_repo="{repo_id}")
tokenizer, runner = load(cfg, cfg.model, cfg.revision)
```

## Citation

```bibtex
@misc{{yuan2026fastweightexternalmemory,
      title={{Fast Weight External Memory}},
      author={{Samuel Yuan and Hongning Wang and Kaku Benti}},
      year={{2026}},
      eprint={{2612.27029}},
      archivePrefix={{arXiv}},
      primaryClass={{cs.CL}},
      url={{https://arxiv.org/abs/2612.27029}},
}}
```
"""


def export_safetensors(
    src: Path,
    out_dir: Path,
    *,
    repo_id: str = "sdkyuan/FWEM-Qwen3.5-4B-v1",
    write_card: bool = True,
    verify: bool = True,
) -> dict:
    """Converts a `.pt` checkpoint to `model.safetensors` + `config.json`."""
    pt_path = src
    if pt_path.is_dir():
        for name in ("best.pt", "last.pt"):
            candidate = pt_path / name
            if candidate.is_file():
                pt_path = candidate
                break
    if not pt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {src}")

    mcfg, parts, step = _load_pt(pt_path)
    flat: dict[str, torch.Tensor] = {}
    dtypes: dict[str, int] = {}
    total_params = 0
    for part in sorted(parts):
        for name, tensor in parts[part].items():
            t = tensor.detach().cpu().contiguous()
            flat[f"{part}.{name}"] = t
            total_params += t.numel()
            dt = str(t.dtype)
            dtypes[dt] = dtypes.get(dt, 0) + t.numel()

    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / SAFETENSORS_FILE
    config_path = out_dir / CONFIG_FILE

    metadata = {
        "format": FORMAT_VERSION,
        "lm": mcfg.lm,
        "step": "" if step is None else str(step),
    }
    save_file(flat, str(weights_path), metadata=metadata)

    model_dict = asdict(mcfg)
    model_dict["lora_targets"] = list(mcfg.lora_targets)
    cfg_payload = {"format": FORMAT_VERSION, "step": step, "model": model_dict}
    config_path.write_text(json.dumps(cfg_payload, indent=2) + "\n")

    if write_card:
        (out_dir / "README.md").write_text(model_card(mcfg, repo_id, total_params))

    verified = False
    if verify:
        loaded_cfg, loaded_parts, loaded_step, _ = load_weights(out_dir)
        if loaded_cfg != mcfg:
            raise ValueError("Round-trip ModelConfig mismatch.")
        if loaded_step != step:
            raise ValueError(f"Round-trip step mismatch: {loaded_step} != {step}.")
        if set(loaded_parts) != set(parts):
            raise ValueError(f"Round-trip parts mismatch: {set(loaded_parts)} != {set(parts)}.")
        for part, state in parts.items():
            got = loaded_parts[part]
            if set(got) != set(state):
                raise ValueError(f"Round-trip key mismatch in part {part!r}.")
            for name, ref in state.items():
                if got[name].dtype != ref.dtype or not torch.equal(got[name], ref.cpu()):
                    raise ValueError(f"Round-trip tensor mismatch: {part}.{name}")
        verified = True

    return {
        "src": str(pt_path),
        "out_dir": str(out_dir),
        "weights": str(weights_path),
        "config": str(config_path),
        "parts": sorted(parts),
        "tensors": len(flat),
        "params": total_params,
        "dtypes": dtypes,
        "size_mb": round(weights_path.stat().st_size / (1024 * 1024), 2),
        "step": step,
        "verified": verified,
    }
