"""Tests for safetensors checkpoint export and loading."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from fwem.checkpoint import (
    CONFIG_FILE,
    SAFETENSORS_FILE,
    export_safetensors,
    load_weights,
    resolve_files,
)
from fwem.config import ATTN_LORA_TARGETS, ModelConfig
from fwem.models import FWEM, Backbone
from tests.conftest import tiny_lm


@pytest.mark.parametrize("lora", [0, 4])
def test_export_and_reload_safetensors_exact(tmp_path: Path, lora: int):
    torch.manual_seed(0)
    mcfg = ModelConfig(
        lm="tiny/lm",
        revision="rev0",
        expansion=2,
        emb_hidden=16,
        head_hidden=32,
        head_layers=1,
        layer_heads=2,
        layer_hidden=32,
        max_reads=4,
        answer_reads=8,
        lora=lora,
        lora_targets=ATTN_LORA_TARGETS,
    )
    model = FWEM(mcfg, Backbone(tiny_lm(), cfg=mcfg))
    for p in model.parameters():
        if p.requires_grad:
            with torch.no_grad():
                p.normal_(0.0, 0.05)

    saved_parts = {name: m.state_dict() for name, m in model.modules_to_save().items()}
    saved_parts["contrast"] = {"proj.weight": torch.randn(4, 4)}
    saved_parts["parts"] = {"proj.weight": torch.randn(4, 4)}

    pt_path = tmp_path / "run" / "best.pt"
    pt_path.parent.mkdir(parents=True)
    torch.save(
        {
            "step": 400,
            "model": saved_parts,
            "opt": [{"state": {"dummy": torch.ones(4)}}],
            "cfg": {"model": asdict(mcfg)},
        },
        pt_path,
    )

    export_dir = tmp_path / "export"
    summary = export_safetensors(pt_path.parent, export_dir, repo_id="sdkyuan/FWEM-Qwen3.5-4B-v1")
    assert summary["verified"] is True
    assert summary["step"] == 400
    assert (export_dir / SAFETENSORS_FILE).is_file()
    assert (export_dir / CONFIG_FILE).is_file()
    card = (export_dir / "README.md").read_text()
    assert "license: apache-2.0" in card
    assert "sdkyuan/FWEM-Qwen3.5-4B-v1" in card

    # Auxiliary heads and optimizer states are excluded.
    expected_parts = ["lora", "reader", "writer"] if lora else ["reader", "writer"]
    assert summary["parts"] == expected_parts

    # Reload from export directory and from explicit .safetensors path.
    for source in (export_dir, export_dir / SAFETENSORS_FILE):
        loaded_cfg, loaded_parts, loaded_step, _ = load_weights(source)
        assert loaded_cfg == mcfg
        assert loaded_step == 400
        assert sorted(loaded_parts) == expected_parts
        for part in expected_parts:
            for k, ref in saved_parts[part].items():
                assert torch.equal(loaded_parts[part][k], ref)

    # Legacy .pt loading still works and strips auxiliary heads.
    pt_cfg, pt_parts, pt_step, _ = load_weights(pt_path)
    assert pt_cfg == mcfg
    assert pt_step == 400
    assert sorted(pt_parts) == expected_parts

    # config.json is pure JSON with no pickle artifacts.
    raw_cfg = json.loads((export_dir / CONFIG_FILE).read_text())
    assert raw_cfg["model"]["lora_targets"] == list(ATTN_LORA_TARGETS)


def test_resolve_files_directory_cases(tmp_path: Path):
    # .pt filename in a directory without config.json takes precedence over best.pt.
    d_pt = tmp_path / "pt_dir"
    d_pt.mkdir()
    step_pt = d_pt / "step_100.pt"
    best_pt = d_pt / "best.pt"
    mcfg = ModelConfig(lm="tiny/lm", revision="rev0")
    torch.save({"step": 100, "model": {"writer": {}}, "cfg": {"model": asdict(mcfg)}}, step_pt)
    best_pt.write_bytes(b"unused")
    assert resolve_files(d_pt, filename="step_100.pt") == (step_pt, None)

    # .pt filename in a directory that also contains config.json must still resolve as .pt.
    (d_pt / CONFIG_FILE).write_text("{}")
    assert resolve_files(d_pt, filename="step_100.pt") == (step_pt, None)
    loaded_cfg, _, loaded_step, loaded_path = load_weights(d_pt, filename="step_100.pt")
    assert loaded_cfg == mcfg and loaded_step == 100 and loaded_path == step_pt

    # Default filename falls back to best.pt when model.safetensors does not exist.
    assert resolve_files(d_pt) == (best_pt, None)

    # Missing config.json next to model.safetensors raises instead of falling back to best.pt.
    d_bad_st = tmp_path / "bad_st"
    d_bad_st.mkdir()
    (d_bad_st / SAFETENSORS_FILE).write_bytes(b"st")
    (d_bad_st / "best.pt").write_bytes(b"pt")
    with pytest.raises(FileNotFoundError, match=f"Missing sibling {CONFIG_FILE}"):
        resolve_files(d_bad_st)

    # Nested safetensors path requires sibling config.json in its own subdirectory.
    d_nested = tmp_path / "nested"
    (d_nested / "sub").mkdir(parents=True)
    sub_st = d_nested / "sub" / SAFETENSORS_FILE
    sub_st.write_bytes(b"st")
    (d_nested / CONFIG_FILE).write_text("{}")
    with pytest.raises(FileNotFoundError, match=f"Missing sibling {CONFIG_FILE}"):
        resolve_files(d_nested, filename=f"sub/{SAFETENSORS_FILE}")

    sub_cfg = d_nested / "sub" / CONFIG_FILE
    sub_cfg.write_text("{}")
    assert resolve_files(d_nested, filename=f"sub/{SAFETENSORS_FILE}") == (sub_st, sub_cfg)
