import importlib.metadata
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from einops import pack
from torch import nn

from fwem.config import ATTN_LORA_TARGETS, ModelConfig
from fwem.models import FWEM, Backbone
from fwem.models.backbone import NO_PEFT
from fwem.models.cache import fork
from tests.conftest import difference, tiny_lm
from tests.test_models import close, ids, trained_head

REPO = Path(__file__).resolve().parents[1]
LORA = ModelConfig(
    emb_hidden=32, head_hidden=48, layer_heads=4, layer_hidden=96, max_reads=2, lora=16
)
MLP = ("gate_proj", "up_proj", "down_proj")


def adapted_model(cfg=LORA):
    backbone = Backbone(tiny_lm(), cfg=cfg)
    torch.manual_seed(1)
    return FWEM(cfg, backbone)


@pytest.fixture
def adapted():
    return adapted_model()


def kind(name):
    # "model/layers/0/mlp/gate_proj/lora_B/default/weight" -> "gate_proj"
    return name.split("/")[-4]


def randomize(backbone, kinds=None, std=0.1):
    generator = torch.Generator().manual_seed(7)
    for name, weight in backbone.adapter.items():
        if "lora_B" in name and (kinds is None or kind(name) in kinds):
            nn.init.normal_(weight, std=std, generator=generator)


def test_rank_0_matches_unadapted_backbone(model):
    assert ModelConfig().lora == 0
    plain, zero = Backbone(tiny_lm()), Backbone(tiny_lm(), cfg=ModelConfig())
    assert zero.adapter is None and model.backbone.adapter is None
    assert list(zero.state_dict()) == list(plain.state_dict())
    with torch.no_grad():
        assert torch.equal(zero(ids(30)), plain(ids(30)))
    same = adapted_model(replace(LORA, lora=0))
    assert list(same.state_dict()) == list(model.state_dict())
    pairs = zip(same.parameters(), model.parameters(), strict=True)
    assert all(torch.equal(a, b) for a, b in pairs)
    assert list(same.modules_to_save()) == list(model.modules_to_save()) == ["writer", "reader"]
    assert not any(p.requires_grad for p in same.backbone.parameters())


def test_new_adapter_changes_no_output(adapted, model):
    backbone, x = adapted.backbone, ids(40)
    weights = dict(backbone.adapter.items())
    # 3 Gated DeltaNet layers with 5 maps, 1 attention layer with 4, and 4 MLPs with 3.
    assert len(weights) == 2 * (3 * 5 + 4 + 4 * 3)
    assert {kind(name) for name in weights} == set(LORA.lora_targets)
    for name, weight in weights.items():
        assert weight.requires_grad and weight.dtype == torch.float32
        assert bool(weight.any()) == ("lora_A" in name)
    maps = [m.base_layer for m in backbone.lm.modules() if hasattr(m, "lora_A")]
    count = sum(LORA.lora * (m.in_features + m.out_features) for m in maps)
    assert sum(p.numel() for p in backbone.adapter.parameters()) == count
    assert all(type(m) is nn.Linear for m in maps)
    lm = backbone.lm
    trainable = {id(p) for p in lm.parameters() if p.requires_grad}
    assert trainable == {id(p) for p in backbone.adapter.values()}
    conv = lm.model.layers[0].linear_attn.conv1d
    assert type(lm.lm_head) is nn.Linear and type(conv) is nn.Conv1d
    names = {name.split(".")[0] for name, p in adapted.named_parameters() if p.requires_grad}
    assert names == {"writer", "reader", "backbone"}
    with torch.no_grad():
        want = model.backbone(x)
        assert torch.equal(backbone(x), want)
        cache = backbone.cache()
        blocks = [backbone(part, cache) for part in (x[:20], x[20:21], x[21:])]
        close(torch.cat(blocks), want)
        for one in (adapted, model):
            trained_head(one)
        stores = []
        for one in (adapted, model):
            cache = one.backbone.cache()
            one.backbone(x[:12], cache)
            stores.append(one.write(cache, one.blank()))
        assert torch.equal(stores[0].w2, stores[1].w2) and stores[0].w2.abs().sum() > 0


@pytest.mark.parametrize("target", ModelConfig().lora_targets)
@torch.no_grad()
def test_adapter_of_each_wrapped_map_changes_the_output(target):
    backbone, x = Backbone(tiny_lm(), cfg=LORA), ids(30)
    for module in backbone.lm.modules():
        if hasattr(module, "A_log"):
            module.A_log.fill_(-5.0)
    cache = backbone.cache()
    backbone(x[:20], cache)

    def outputs():
        after = fork(cache, frozen=True)
        return backbone(x), backbone(x[20:], after), backbone(x[20:21], after)

    want = outputs()
    names = [name for name in backbone.adapter if kind(name) == target and "lora_B" in name]
    assert len(names) in (1, 3, 4)
    for name in names:
        weight = backbone.adapter[name]
        nn.init.normal_(weight, std=0.1)
        changes = [(got - plain).abs().max() for got, plain in zip(outputs(), want, strict=True)]
        assert min(changes) > 1e-4, (name, changes)
        weight.zero_()
        assert all(torch.equal(got, plain) for got, plain in zip(outputs(), want, strict=True))
    assert cache.get_seq_length() == 20


def test_gradient_reaches_the_lora_weights_through_the_checkpoints(adapted):
    trained_head(adapted)
    backbone = adapted.backbone
    lora = list(backbone.adapter.values())
    cache = backbone.cache()
    with torch.no_grad():
        backbone(ids(12), cache)
    probe = torch.randn(64, 256)

    def loss():
        store = adapted.write(cache, adapted.blank())
        return (adapted.write(cache, store).w2 * probe).sum()

    for name, grad in zip(backbone.adapter, torch.autograd.grad(loss(), lora), strict=True):
        assert bool(grad.any()) == ("lora_B" in name), name
    randomize(backbone)
    assert all(layer.gradient_checkpointing for layer in backbone.lm.model.layers)
    with_checkpoints = torch.autograd.grad(loss(), lora)
    loss().backward()
    frozen = [p for p in backbone.lm.parameters() if not p.requires_grad]
    assert len(frozen) == 56 and all(p.grad is None for p in frozen)
    for weight, grad in zip(lora, with_checkpoints, strict=True):
        close(weight.grad, grad)
    for layer in backbone.lm.model.layers:
        layer.gradient_checkpointing = False
    for a, b in zip(with_checkpoints, torch.autograd.grad(loss(), lora), strict=True):
        close(a, b)
        assert a.abs().sum() > 0


def test_text_pass_with_gradients_reaches_the_lora_weights(adapted):
    backbone, x = adapted.backbone, ids(30)
    cache = backbone.cache()
    with torch.no_grad():
        backbone(x[:12], cache)
    fixed = backbone.embed(x[12:-1]).detach()
    assert not fixed.requires_grad
    for inputs in (fixed, x[12:-1]):
        hidden = backbone(inputs, fork(cache, frozen=True))
        F.cross_entropy(backbone.logits(hidden), x[13:]).backward()
        for name, weight in backbone.adapter.items():
            assert bool(weight.grad.any()) == ("lora_B" in name), name
        adapted.zero_grad()
    with torch.no_grad():
        assert not backbone(x).requires_grad


def test_bf16_lm_has_fp32_lora_weights_and_bf16_outputs():
    plain = Backbone(tiny_lm().to(torch.bfloat16))
    backbone = Backbone(tiny_lm().to(torch.bfloat16), cfg=LORA)
    exact, x = Backbone(tiny_lm(), cfg=LORA), ids(30)
    assert backbone.lm.dtype == torch.bfloat16
    assert all(p.dtype == torch.float32 for p in backbone.adapter.values())
    frozen = [p for p in backbone.lm.parameters() if not p.requires_grad]
    assert all(p.dtype == torch.bfloat16 for p in frozen)
    with torch.no_grad():
        out = backbone(x)
        assert out.dtype == torch.bfloat16 and torch.equal(out, plain(x))
        for one in (backbone, exact):
            randomize(one, std=0.02)
        out = backbone(x)
        assert out.dtype == torch.bfloat16
        assert difference(out.float(), plain(x).float()) > 0.05
        assert difference(out.float(), exact(x)) < 0.02
        cache = backbone.cache()
        backbone(x, cache)
        exact_cache = exact.cache()
        exact(x, exact_cache)
    torch.manual_seed(3)
    inputs, probe = (0.02 * torch.randn(8, 64)).requires_grad_(), torch.randn(8, 64)
    grads = []
    for one, state in ((backbone, cache), (exact, exact_cache)):
        hidden = one(inputs, fork(state, frozen=True))
        assert hidden.dtype == one.lm.dtype
        loss = (hidden.float() * probe).sum()
        grads.append(torch.autograd.grad(loss, list(one.adapter.values())))
    for grad in grads[0]:
        assert grad.dtype == torch.float32 and torch.isfinite(grad).all() and grad.any()
    low, high = (pack(part, "*")[0] for part in grads)
    assert difference(low, high) < 0.03


def test_adapter_refuses_a_target_that_is_not_a_linear_map_of_a_layer():
    for name in ("conv1d", "lm_head", "norm", "gate_prog"):
        with pytest.raises(ValueError, match=name):
            Backbone(tiny_lm(), cfg=replace(LORA, lora_targets=("gate_proj", name)))
    backbone = Backbone(tiny_lm(), cfg=replace(LORA, lora=4, lora_alpha=8, lora_targets=MLP))
    assert {kind(name) for name in backbone.adapter} == set(MLP)
    module = backbone.lm.model.layers[0].mlp.gate_proj
    assert module.scaling["default"] == 2.0 and module.lora_A["default"].weight.shape == (4, 64)


def test_model_refuses_a_backbone_with_another_adapter_than_its_config():
    with pytest.raises(ValueError, match="ModelConfig.lora = 16, and the backbone has no adapter"):
        FWEM(LORA, Backbone(tiny_lm()))
    with pytest.raises(ValueError, match="ModelConfig.lora = 0, and the backbone has an adapter"):
        FWEM(replace(LORA, lora=0), Backbone(tiny_lm(), cfg=LORA))


def test_peft_version_pinned_in_pyproject(monkeypatch):
    pin = "peft==0.22.0"
    assert f'"{pin}"' in (REPO / "pyproject.toml").read_text()
    assert pin in NO_PEFT and "\n" not in NO_PEFT
    assert importlib.metadata.version("peft") == "0.22.0"
    monkeypatch.setitem(sys.modules, "peft", None)
    with pytest.raises(ImportError, match=pin):
        Backbone(tiny_lm(), cfg=LORA)
    assert Backbone(tiny_lm(), cfg=ModelConfig()).adapter is None


def test_attn_lora_targets():
    assert len(ATTN_LORA_TARGETS) == 9
    assert not set(ATTN_LORA_TARGETS) & set(MLP)
    assert set(ModelConfig().lora_targets) == set(ATTN_LORA_TARGETS) | set(MLP)

    attn_cfg = replace(LORA, lora_targets=ATTN_LORA_TARGETS)
    model = adapted_model(attn_cfg)
    assert len(model.backbone.adapter) == 2 * (3 * 5 + 4) == 38
    assert {kind(name) for name in model.backbone.adapter} == set(ATTN_LORA_TARGETS)
    for layer in model.backbone.lm.model.layers:
        for name in MLP:
            assert not hasattr(getattr(layer.mlp, name), "lora_A")
