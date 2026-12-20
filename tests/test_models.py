import pytest
import torch

from fwem.models.cache import DeltaLayer, fork
from fwem.models.store import Store, blank, rms_norm


def ids(n, seed=0):
    return torch.randint(0, 128, (n,), generator=torch.Generator().manual_seed(seed))


def close(a, b):
    torch.testing.assert_close(a.float(), b.float(), atol=1e-4, rtol=1e-3)


def same(a, b):
    # A batched call against its items one by one: 1e-5 of the largest value.
    atol = 1e-5 * max(1.0, b.abs().max().item())
    torch.testing.assert_close(a.float(), b.float(), atol=atol, rtol=0)


@torch.no_grad()
def test_cache_in_blocks_matches_one_pass(backbone):
    x = ids(50)
    cache = backbone.cache()
    blocks = [backbone(part, cache) for part in (x[:7], x[7:8], x[8:30], x[30:31], x[31:])]
    close(torch.cat(blocks), backbone(x))
    assert cache.get_seq_length() == 50


@torch.no_grad()
def test_fork_does_not_change_the_cache(backbone):
    x = ids(40)
    full = backbone(x)
    cache = backbone.cache()
    backbone(x[:20], cache)
    branch = fork(cache)
    backbone(ids(9, seed=1), branch)
    backbone(ids(1, seed=2), branch)
    assert cache.get_seq_length() == 20 and branch.get_seq_length() == 30
    close(backbone(x[20:], cache), full[20:])


@torch.no_grad()
def test_frozen_fork_gives_the_same_pass_two_times(backbone):
    x = ids(40)
    cache = backbone.cache()
    backbone(x[:20], cache)
    frozen = fork(cache, frozen=True)
    first, second = backbone(x[20:], frozen), backbone(x[20:21], frozen)
    close(first, backbone(x)[20:])
    close(second, first[:1])
    assert frozen.get_seq_length() == 20


def test_only_writer_and_reader_train(model):
    names = {name.split(".")[0] for name, p in model.named_parameters() if p.requires_grad}
    assert names == {"writer", "reader"}
    assert "w1" not in model.state_dict()


def test_blank_store_is_the_identity(model):
    a, b = model.blank(), model.blank()
    x = torch.randn(5, 64)
    close(a.read(x), x)
    assert torch.equal(a.w1, b.w1) and torch.equal(a.w1, blank(64, 256).w1)
    assert a.w1.shape == (256, 64) and a.w2.shape == (64, 256)
    # Neuron tokens differ, so neurons can get different updates.
    assert model.writer.tokens(a).std(0).mean() > 0


def test_store_reads_through_both_matrices():
    store = Store(torch.randn(8, 4), torch.randn(4, 8))
    x = torch.randn(3, 4)
    want = x + torch.nn.functional.gelu(rms_norm(x) @ store.w1.T) @ store.w2.T
    close(store.read(x), want)


def test_first_memory_token_is_the_hidden_state(model):
    hidden = torch.randn(3, 64)
    close(model.reader(hidden, model.blank()), rms_norm(hidden) * model.reader.scale)
    assert torch.equal(model.reader.logit(hidden).sigmoid(), torch.full((3,), 0.5))


@torch.no_grad()
def test_first_write_adds_zero(model):
    cache = model.backbone.cache()
    model.backbone(ids(12), cache)
    store = model.write(cache, model.blank())
    assert torch.equal(store.w1, model.w1) and store.w2.abs().sum() == 0
    assert cache.get_seq_length() == 12


def trained_head(model):
    torch.manual_seed(2)
    torch.nn.init.normal_(model.writer.head[-1].weight, std=0.05)
    # New layers are the identity: give them weights, so the tests of a write cover them.
    for layer in model.writer.layers:
        torch.nn.init.normal_(layer.out.weight, std=0.05)
        torch.nn.init.normal_(layer.down.weight, std=0.05)


@torch.no_grad()
def test_new_head_layers_are_the_identity(model):
    states = torch.randn(256, 64)
    assert len(model.writer.layers) == 2
    for layer in model.writer.layers:
        assert torch.equal(layer(states), states)


@torch.no_grad()
def test_head_layers_let_a_neuron_read_the_other_neurons(model):
    torch.manual_seed(2)
    torch.nn.init.normal_(model.writer.head[-1].weight, std=0.05)
    states = torch.randn(256, 64)
    other = torch.cat([states[:128], torch.randn(128, 64)])
    # The MLP alone: the update of a neuron comes from its own state.
    close(model.writer(other)[0][:128], model.writer(states)[0][:128])
    trained_head(model)
    # With the layers, the states of the other neurons change it.
    change = model.writer(other)[0][:128] - model.writer(states)[0][:128]
    assert change.abs().mean() > 1e-5


@torch.no_grad()
def test_write_reads_the_text_before_the_neuron_tokens(model):
    trained_head(model)
    x, blank_store = ids(12), model.blank()
    cache = model.backbone.cache()
    model.backbone(x, cache)
    store = model.write(cache, blank_store)
    # One pass over text and neuron tokens gives the same update.
    inputs = torch.cat([model.backbone.embed(x).float(), model.writer.tokens(blank_store)])
    dw1, dw2 = model.writer(model.backbone(inputs)[len(x) :])
    close(store.w1 - blank_store.w1, dw1)
    close(store.w2, dw2)
    assert store.w1.shape == (256, 64) and store.w2.shape == (64, 256)
    # Other text gives another update, and each neuron gets its own.
    other = model.backbone.cache()
    model.backbone(ids(12, seed=1), other)
    assert (model.write(other, blank_store).w2 - store.w2).abs().mean() > 1e-4
    assert store.w2.std(1).mean() > 0


def test_write_gradients_match_a_pass_without_checkpoints(model):
    trained_head(model)
    cache = model.backbone.cache()
    with torch.no_grad():
        model.backbone(ids(12), cache)
    params = [p for p in model.writer.parameters()]
    probe = torch.randn(64, 256)

    def grads():
        store = model.write(cache, model.blank())
        # A second write reads the first one through the neuron tokens.
        store = model.write(cache, store)
        return torch.autograd.grad((store.w2 * probe).sum(), params)

    with_checkpoints = grads()
    for layer in model.backbone.lm.model.layers:
        layer.gradient_checkpointing = False
    for a, b in zip(with_checkpoints, grads(), strict=True):
        close(a, b)
        assert a.abs().sum() > 0


def test_writer_computes_its_activations_again_in_the_backward_pass(model, monkeypatch):
    from torch.utils.checkpoint import checkpoint

    from fwem.models import writer

    trained_head(model)
    cache = model.backbone.cache()
    with torch.no_grad():
        model.backbone(ids(12), cache)
    params = [p for p in model.writer.parameters()]
    probe = torch.randn(64, 256)
    parts = []

    def grads():
        # A second write reads the first one through the neuron tokens.
        store = model.write(cache, model.write(cache, model.blank()))
        return store.w2, torch.autograd.grad((store.w2 * probe).sum(), params)

    def spy(part, *args, **kwargs):
        parts.append(part)
        return checkpoint(part, *args, **kwargs)

    monkeypatch.setattr(writer, "checkpoint", spy)
    update, again = grads()
    # Each write: the embedding, the two layers, and the MLP of the head.
    assert len(parts) == 2 * 4
    # The same writes with every activation kept for the backward pass.
    monkeypatch.setattr(writer, "checkpoint", lambda part, *args, **kwargs: part(*args))
    kept_update, kept = grads()
    assert torch.equal(update, kept_update)
    for a, b in zip(again, kept, strict=True):
        close(a, b)
        assert a.abs().sum() > 0


def test_flops_count_passes_with_gradients_four_times(backbone):
    x = ids(10)
    with torch.no_grad():
        backbone(x)
    plain = backbone.flops
    assert plain == 10 * backbone.token_flops
    backbone(backbone.embed(x).float().requires_grad_())
    assert backbone.flops - plain == 4 * plain


def test_memory_token_has_the_embedding_scale_for_any_store(model):
    hidden = torch.randn(5, 64)
    big = Store(model.w1 * 50, torch.randn(64, 256) * 1000)
    for store in (model.blank(), big):
        token = model.reader(hidden, store)
        close(token.pow(2).mean(-1).sqrt(), torch.full((5,), model.reader.scale))
    # The store still sets the direction.
    cos = torch.nn.functional.cosine_similarity(model.reader(hidden, big), hidden, dim=-1)
    assert cos.abs().max() < 0.9


def test_store_mlp_reads_the_direction_of_its_input():
    store = Store(torch.randn(8, 4), torch.randn(4, 8))
    x = torch.randn(3, 4)
    # The MLP branch is the same for a larger input; the residual is not.
    close(store.read(10 * x) - 10 * x, store.read(x) - x)


def test_neuron_tokens_have_the_embedding_scale_and_read_directions(model):
    torch.manual_seed(4)
    store = Store(model.w1, torch.randn(64, 256) * 0.1)
    tokens = model.writer.tokens(store)
    close(tokens.pow(2).mean(-1).sqrt(), torch.full((256,), model.writer.scale))
    # A larger store gives the same tokens, and so does one larger neuron.
    close(model.writer.tokens(Store(store.w1 * 100, store.w2 * 100)), tokens)
    scale = torch.ones(256)
    scale[0] = 100
    one = Store(store.w1 * scale[:, None], store.w2 * scale)
    close(model.writer.tokens(one), tokens)
    # The balance of a neuron's W1 row against its W2 column changes its token.
    other = model.writer.tokens(Store(store.w1, store.w2 * 100))
    assert (other - tokens).abs().mean() > 1e-4
    # Neurons with other weights get other tokens.
    assert tokens.std(0).mean() > 0


@torch.no_grad()
def test_batch_of_sequences_matches_the_sequences_one_by_one(backbone):
    x = torch.stack([ids(40, seed=seed) for seed in range(3)])
    full = backbone(x)
    assert full.shape == (3, 40, 64) and backbone.embed(x).shape == (3, 40, 64)
    same(full, torch.stack([backbone(row) for row in x]))
    same(backbone(backbone.embed(x).float()), full)
    same(backbone.logits(full), torch.stack([backbone.logits(row) for row in full]))
    # A cache of 3 items: a block, one token, a branch, and a pass that keeps nothing.
    cache, alone = backbone.cache(), [backbone.cache() for _ in x]
    for start, end in ((0, 20), (20, 21), (21, 30)):
        blocks = [backbone(row[start:end], one) for row, one in zip(x, alone, strict=True)]
        same(backbone(x[:, start:end], cache), torch.stack(blocks))
    branch, frozen = fork(cache), fork(cache, frozen=True)
    same(backbone(x[:, 30:], branch), full[:, 30:])
    same(backbone(x[:, 30:], frozen), full[:, 30:])
    assert cache.get_seq_length() == frozen.get_seq_length() == 30
    assert branch.get_seq_length() == 40
    rest = [backbone(row[30:], one) for row, one in zip(x, alone, strict=True)]
    same(backbone(x[:, 30:], cache), torch.stack(rest))


def test_batch_gradients_stay_inside_each_item(backbone):
    x = torch.stack([ids(20), ids(20, seed=1)])
    inputs = (torch.randn(2, 6, 64) * 0.02).requires_grad_()
    weights = torch.randn(6, 64)
    cache = backbone.cache()
    with torch.no_grad():
        backbone(x, cache)
    # As in a write: new inputs with gradients after a frozen cache, with checkpoints.
    out = backbone(inputs, fork(cache, frozen=True))
    (grad,) = torch.autograd.grad((out[0] * weights).sum(), inputs)
    assert grad[1].abs().sum() == 0 and grad[0].abs().sum() > 0
    alone = backbone.cache()
    with torch.no_grad():
        backbone(x[0], alone)
    single = inputs[0].detach().requires_grad_()
    out = backbone(single, fork(alone, frozen=True))
    same(grad[0], torch.autograd.grad((out * weights).sum(), single)[0])


def test_flops_scale_with_the_batch(backbone):
    with torch.no_grad():
        backbone(torch.stack([ids(10), ids(10, seed=1)]))
    assert backbone.flops == 20 * backbone.token_flops
    backbone.flops = 0.0
    backbone.logits(torch.randn(2, 10, 64))
    assert backbone.flops == 2.0 * 20 * backbone.lm.lm_head.weight.numel()


def test_batch_of_stores_reads_each_item_from_its_own_store():
    w1, w2 = torch.randn(3, 8, 4), torch.randn(3, 4, 8)
    stores = Store(w1, w2)
    one_by_one = [Store(a, b) for a, b in zip(w1, w2, strict=True)]
    for x in (torch.randn(3, 4), torch.randn(3, 5, 4), torch.randn(3, 2, 5, 4)):
        want = torch.stack([store.read(row) for store, row in zip(one_by_one, x, strict=True)])
        same(stores.read(x), want)
    after = stores.add(torch.ones(3, 8, 4), torch.ones(3, 4, 8)).detach()
    assert torch.equal(after.w1, w1 + 1) and torch.equal(after.w2, w2 + 1)


def stores(model, batch=3):
    # Stores with weights in both matrices, and the same stores one by one.
    torch.manual_seed(5)
    w1 = model.w1 + 0.05 * torch.randn(batch, 256, 64)
    w2 = 0.1 * torch.randn(batch, 64, 256)
    return Store(w1, w2), [Store(a.clone(), b.clone()) for a, b in zip(w1, w2, strict=True)]


def test_batch_of_new_stores_is_the_blank_store_for_each_item(model):
    blank_stores, one = model.blank(3), model.blank()
    assert blank_stores.w1.shape == (3, 256, 64) and blank_stores.w2.shape == (3, 64, 256)
    assert torch.equal(blank_stores.w1[2], one.w1) and blank_stores.w2.abs().sum() == 0
    x = torch.randn(3, 5, 64)
    close(blank_stores.read(x), x)
    assert model.blank(1).w1.shape == (1, 256, 64)


@torch.no_grad()
def test_batch_of_stores_gives_the_tokens_and_the_updates_of_each_store(model):
    trained_head(model)
    both, one_by_one = stores(model)
    tokens = model.writer.tokens(both)
    assert tokens.shape == (3, 256, 64)
    same(tokens, torch.stack([model.writer.tokens(store) for store in one_by_one]))
    hidden = torch.randn(3, 256, 64)
    for layer in model.writer.layers:
        same(layer(hidden), torch.stack([layer(states) for states in hidden]))
    dw1, dw2 = model.writer(hidden)
    assert dw1.shape == (3, 256, 64) and dw2.shape == (3, 64, 256)
    updates = [model.writer(states) for states in hidden]
    same(dw1, torch.stack([update[0] for update in updates]))
    same(dw2, torch.stack([update[1] for update in updates]))


def test_writer_gradients_stay_inside_each_item(model):
    trained_head(model)
    hidden = torch.randn(3, 256, 64, requires_grad=True)
    weights = torch.randn(64, 256)
    (grad,) = torch.autograd.grad((model.writer(hidden)[1][1] * weights).sum(), hidden)
    assert grad[0].abs().sum() == 0 and grad[2].abs().sum() == 0
    single = hidden[1].detach().requires_grad_()
    same(grad[1], torch.autograd.grad((model.writer(single)[1] * weights).sum(), single)[0])
    assert grad[1].abs().sum() > 0


@torch.no_grad()
def test_batch_of_stores_gives_the_memory_tokens_of_each_store(model):
    both, one_by_one = stores(model)
    torch.nn.init.normal_(model.reader.gate.weight, std=0.5)
    for hidden in (torch.randn(3, 64), torch.randn(3, 5, 64)):
        tokens = model.reader(hidden, both)
        rows = zip(hidden, one_by_one, strict=True)
        same(tokens, torch.stack([model.reader(row, store) for row, store in rows]))
        logits = model.reader.logit(hidden)
        assert logits.shape == hidden.shape[:-1]
        same(logits, torch.stack([model.reader.logit(row) for row in hidden]))
    # Each item reads its own store: another store gives another token.
    hidden = torch.randn(1, 5, 64).expand(3, 5, 64)
    assert (model.reader(hidden, both)[0] - model.reader(hidden, both)[1]).abs().mean() > 1e-4


def test_batch_of_writes_matches_the_writes_one_by_one(model):
    trained_head(model)
    x = torch.stack([ids(12, seed=seed) for seed in range(3)])
    both, one_by_one = stores(model)
    both.w2.requires_grad_()
    cache = model.backbone.cache()
    with torch.no_grad():
        model.backbone(x, cache)
    states = model.states(cache, both)
    assert states.shape == (3, 256, 64) and cache.get_seq_length() == 12
    # A second write reads the first one through the neuron tokens.
    after = model.write(cache, model.write(cache, both))
    weights = torch.randn(64, 256)
    (grad,) = torch.autograd.grad((after.w2[1] * weights).sum(), both.w2)
    assert grad[0].abs().sum() == 0 and grad[2].abs().sum() == 0
    for b, (row, store) in enumerate(zip(x, one_by_one, strict=True)):
        alone = model.backbone.cache()
        with torch.no_grad():
            model.backbone(row, alone)
        same(states[b], model.states(alone, store))
        store.w2.requires_grad_(b == 1)
        single = model.write(alone, model.write(alone, store))
        same(after.w1[b], single.w1)
        same(after.w2[b], single.w2)
        if b == 1:
            same(grad[b], torch.autograd.grad((single.w2 * weights).sum(), store.w2)[0])


@torch.no_grad()
def test_buffer_cache_delta_one_token_and_fwem_sdpa_match_reference(backbone):
    # Short prefill, one-token steps, chunk after cache, and overflow past buffer capacity.
    x = ids(36)
    full = backbone(x)
    cache = backbone.cache(size=20)
    parts = (x[:2], x[2:3], x[3:4], x[4:15], x[15:16], x[16:])
    out = torch.cat([backbone(part, cache) for part in parts])
    close(out, full)
    assert cache.get_seq_length() == 36
    # Mutable and frozen forks stay isolated even after in-place 1-token updates on both.
    base = backbone.cache(size=40)
    backbone(x[:12], base)
    branch, frozen = fork(base), fork(base, frozen=True)
    backbone(ids(1, seed=9), branch)
    backbone(ids(5, seed=8), branch)
    backbone(ids(1, seed=7), frozen)
    assert base.get_seq_length() == 12 and frozen.get_seq_length() == 12
    assert branch.get_seq_length() == 18
    close(backbone(x[12:], base), full[12:])
    # `fwem_sdpa` matches transformers' built-in `"sdpa"` across full, decode, and chunk.
    from fwem.models.backbone import ATTENTION

    backbone.lm.set_attn_implementation("sdpa")
    ref = backbone(x)
    backbone.lm.set_attn_implementation(ATTENTION)
    close(full, ref)


def test_blank_store_broadcasts_neuron_tokens_and_matches_batch_gradients(model):
    trained_head(model)
    x = torch.stack([ids(12, seed=seed) for seed in range(3)])
    blank_shared = model.blank(3)
    assert blank_shared.w1.stride(0) == 0 and blank_shared.w2.stride(0) == 0
    # Explicit per-item blank copies (non-zero stride) must match shared broadcast.
    blank_copied = Store(blank_shared.w1.clone(), blank_shared.w2.clone())
    calls, orig = [], model.writer.tokens

    def spy(store):
        calls.append(tuple(store.w1.shape))
        return orig(store)

    model.writer.tokens = spy
    s_shared = model.text_states(x, blank_shared)
    s_copied = model.text_states(x, blank_copied)
    del model.writer.tokens
    # Shared blank store embeds a single [neurons, dim] store once; copied embeds [3, neurons, dim].
    assert calls == [(256, 64), (3, 256, 64)]
    same(s_shared, s_copied)
    weights = torch.randn(3, 256, 64)
    params = list(model.writer.emb.parameters())
    g_shared = torch.autograd.grad((s_shared * weights).sum(), params)
    g_copied = torch.autograd.grad((s_copied * weights).sum(), params)
    for a, b in zip(g_shared, g_copied, strict=True):
        same(a, b)
        assert a.abs().sum() > 0


def test_backbone_toggles_gradient_checkpointing_and_caches_wrapped_adapters():
    from fwem.config import ModelConfig
    from fwem.models import Backbone
    from tests.conftest import tiny_lm

    lora_cfg = ModelConfig(lora=8)
    bb = Backbone(tiny_lm(), cfg=lora_cfg)
    plain = Backbone(tiny_lm())
    x = ids(20)
    # Checkpointing starts enabled with preserve_rng_state=False; wrapped LoRA modules are cached.
    assert bb._ckpt_on and all(layer.gradient_checkpointing for layer in bb.lm.model.layers)
    assert not bb.lm.model.layers[0]._gradient_checkpointing_func.keywords["preserve_rng_state"]
    assert plain._wrapped == [] and len(bb._wrapped) > 0
    assert bb._wrapped == [m for m in bb.lm.modules() if hasattr(m, "lora_A")]

    # Randomize LoRA B so adapter outputs and gradients are non-trivial.
    gen = torch.Generator().manual_seed(11)
    for name, weight in bb.adapter.items():
        if "lora_B" in name:
            torch.nn.init.normal_(weight, std=0.05, generator=gen)

    # no_grad disables layer.gradient_checkpointing; grad re-enables it.
    with torch.no_grad():
        out_ng = bb(x)
    assert not bb._ckpt_on
    assert all(not layer.gradient_checkpointing for layer in bb.lm.model.layers)

    probe = torch.randn(20, 64, generator=torch.Generator().manual_seed(12))
    lora_params = list(bb.adapter.values())
    out_grad = bb(x)
    assert bb._ckpt_on and all(layer.gradient_checkpointing for layer in bb.lm.model.layers)
    assert torch.equal(out_ng, out_grad.detach())
    grads_ckpt = torch.autograd.grad((out_grad * probe).sum(), lora_params)

    # Reference pass with checkpointing forced off matches outputs and gradients bit-for-bit.
    for layer in bb.lm.model.layers:
        layer.gradient_checkpointing = False
    out_ref = bb(x)
    grads_ref = torch.autograd.grad((out_ref * probe).sum(), lora_params)
    assert torch.equal(out_grad.detach(), out_ref.detach())
    for a, b in zip(grads_ckpt, grads_ref, strict=True):
        close(a, b)
        assert a.abs().sum() > 0

    # Frozen backbone without adapter toggles checkpointing off on no_grad and on for grad.
    with torch.no_grad():
        plain(x)
    assert not plain._ckpt_on
    assert all(not layer.gradient_checkpointing for layer in plain.lm.model.layers)
    emb = plain.embed(x).float().detach().requires_grad_()
    plain(emb)
    assert plain._ckpt_on and all(layer.gradient_checkpointing for layer in plain.lm.model.layers)

    # Backbone.base() disables cached LoRA modules and restores them even after an error.
    with torch.no_grad():
        with bb.base():
            base_out = bb(x)
        restored_out = bb(x)
        plain_out = plain(x)
    assert torch.equal(base_out, plain_out)
    assert torch.equal(restored_out, out_ng)
    assert (restored_out - base_out).abs().max() > 1e-3

    with pytest.raises(RuntimeError, match="boom"):
        with bb.base():
            raise RuntimeError("boom")
    with torch.no_grad():
        assert torch.equal(bb(x), out_ng)


def test_delta_layer_update_conv_state_default_kernel_size():
    layer = DeltaLayer()
    first = torch.randn(1, 8, 5)
    out = layer.update_conv_state(first)
    assert torch.equal(out, first)
    assert torch.equal(layer.conv_states[0], first)

    second = torch.randn(1, 8, 3)
    out2 = layer.update_conv_state(second)
    expected = torch.cat([first, second], dim=-1)
    assert torch.equal(out2, expected)
    assert torch.equal(layer.conv_states[0], expected)

    layer.frozen = True
    third = torch.randn(1, 8, 2)
    out3 = layer.update_conv_state(third)
    assert torch.equal(out3, torch.cat([expected, third], dim=-1))
    assert torch.equal(layer.conv_states[0], expected)

    bounded = DeltaLayer()
    short = torch.randn(1, 8, 2)
    bounded.update_conv_state(short, conv_kernel_size=4)
    assert bounded.conv_states[0].shape == (1, 8, 4)
    assert torch.equal(bounded.conv_states[0][..., -2:], short)
    assert bounded.conv_states[0][..., :2].abs().sum() == 0

    more = torch.randn(1, 8, 3)
    bounded.update_conv_state(more, conv_kernel_size=4)
    assert bounded.conv_states[0].shape == (1, 8, 4)
    assert torch.equal(bounded.conv_states[0][..., -3:], more)
