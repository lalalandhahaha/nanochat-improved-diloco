"""CPU integration tests for local matrix optimizers and DiLoCo checkpoints."""
import io

import pytest
import torch

from nanochat import optim
from nanochat.gpt import GPT, GPTConfig
from nanochat.matrix_options import resolve_matrix_options
from nanochat.torchalgos import SOAP, SPlus
from nanochat.torchalgos.soap import initialize_accumulators


@pytest.fixture
def model(monkeypatch):
    # Run the actual kernel math without requiring an Inductor toolchain on CPU.
    for name in ("adamw_step_fused", "muon_step_fused"):
        kernel = getattr(optim, name)
        monkeypatch.setattr(optim, name, getattr(kernel, "__wrapped__", kernel))
    torch.manual_seed(42)
    model = GPT(GPTConfig(sequence_len=8, vocab_size=64, n_layer=2, n_head=2,
                          n_kv_head=2, n_embd=32, window_pattern="L"))
    model.init_weights()
    return model


@pytest.mark.parametrize("name,cls,lr,freq,solver", [
    ("muon", optim.MuonAdamW, 0.02, None, None),
    ("soap", SOAP, 0.003, 10, "pogo"),
    ("splus", SPlus, 0.1, 100, "eigh"),
])
def test_optimizer_groups(model, name, cls, lr, freq, solver):
    wrapper = model.setup_optimizer(use_diloco=1, matrix_optimizer=name)
    assert isinstance(wrapper.inner_optimizers[-1], cls)
    assert not wrapper.inner_optimizers[0].use_dist
    assert len(wrapper.inner_optimizers) == (1 if name == "muon" else 2)
    assert [g["kind"] for g in wrapper.param_groups[:6]] == ["adamw"] * 6
    params = [p for g in wrapper.param_groups for p in g["params"]]
    assert len(params) == len(set(params)) == len(list(model.parameters()))
    assert set(params) == set(model.parameters())
    assert wrapper.outer_optimizer.param_groups[0]["params"] == params
    matrix_groups = wrapper.param_groups[6:]
    assert {p for g in matrix_groups for p in g["params"]} == set(model.transformer.h.parameters())
    for group in matrix_groups:
        assert group["kind"] == name
        assert group["initial_lr"] == group["lr"] == lr
        if name != "muon":
            assert group["precond_freq"] == freq
            assert group["solver"] == solver
            assert group["ema_rate"] == group["weight_decay"] == 0


def test_defaults_and_overrides(model):
    assert isinstance(model.setup_optimizer(), optim.MuonAdamW)
    assert resolve_matrix_options("soap", 1, 0.001, 4, "subspace") == (0.001, 4, "subspace")
    for name in ("soap", "splus"):
        with pytest.raises(ValueError, match="use-diloco"):
            model.setup_optimizer(matrix_optimizer=name)
    with pytest.raises(ValueError, match="precond-freq"):
        resolve_matrix_options("soap", 1, precond_freq=0)
    with pytest.raises(ValueError, match="precond-max-dim"):
        resolve_matrix_options("splus", 1, precond_max_dim=-1)
    left, right = initialize_accumulators(torch.empty(3, 4), -2, False, 4)
    assert left.shape == (3, 3) and right is None


@pytest.mark.parametrize("name", ["soap", "splus", "muon"])
def test_training_and_mid_round_resume(model, name):
    def make_optimizer(m):
        return m.setup_optimizer(use_diloco=1, diloco_H=3, matrix_optimizer=name,
                                 precond_freq=1, precond_max_dim=32)

    x = torch.arange(16).reshape(2, 8)

    def step(m, opt):
        loss = m(x, x + 1)
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        opt.zero_grad()

    opt = make_optimizer(model)
    matrix = model.transformer.h[0].mlp.c_proj.weight
    before = matrix.detach().clone()
    head_before = model.lm_head.weight.detach().clone()
    step(model, opt)
    assert not torch.equal(head_before, model.lm_head.weight)
    if name != "muon":
        assert torch.equal(before, matrix)  # First gradient initializes the basis.
        left, right = opt.inner_optimizers[-1].state[matrix]["Qs"]
        assert left.shape == (32, 32) and right is None
    step(model, opt)
    assert not torch.equal(before, matrix)
    assert opt.last_sync_step == 0

    buffer = io.BytesIO()
    torch.save((model.state_dict(), opt.state_dict()), buffer)
    buffer.seek(0)
    weights, state = torch.load(buffer, map_location="cpu", weights_only=True)
    if name == "muon":
        del state["inner_optimizer_types"]  # Existing checkpoints have no type list.
    restored = GPT(model.config)
    restored.init_weights()
    restored.load_state_dict(weights)
    resumed = make_optimizer(restored)
    resumed.load_state_dict(state)
    for _ in range(2):
        step(model, opt)
        step(restored, resumed)
        assert opt.last_sync_step == resumed.last_sync_step == 3
        for p, q in zip(model.parameters(), restored.parameters(), strict=True):
            torch.testing.assert_close(p, q, rtol=0, atol=0)


def test_incompatible_checkpoint_is_rejected(model):
    saved = model.setup_optimizer(use_diloco=1, matrix_optimizer="soap").state_dict()
    for name in ("muon", "splus"):
        opt = model.setup_optimizer(use_diloco=1, matrix_optimizer=name)
        with pytest.raises(ValueError, match="matrix-optimizer"):
            opt.load_state_dict(saved)
        assert not opt.inner_optimizers[0].state
