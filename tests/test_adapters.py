"""Tests for src/adapters.py (CLAUDE.md, Section 6.1). Run with: pytest tests/test_adapters.py -v

1. output == frozen layer output at init (B = 0), with and without bias
2. merged weight gives the same output as the adapter forward
3. PEFT equality: same W0, bias, A, B, m -> same outputs and same gradients
4. trainable-parameter counts
5. detach_norm=True and False give the same forward output
"""
import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from src.adapters import DoRALinear, LoRALinear

IN, OUT, RANK, ALPHA = 32, 24, 4, 8      # small layer; alpha = 2 * rank as in CLAUDE.md
ATOL = 1e-5


def make_base(bias, seed=0):
    """A random 'pretrained' nn.Linear(IN -> OUT)."""
    torch.manual_seed(seed)
    return nn.Linear(IN, OUT, bias=bias)


def make_input(seed=1):
    torch.manual_seed(seed)
    return torch.randn(3, 5, IN)          # (batch, seq_len, in_features)


def make_adapter(kind, base, dropout=0.0, detach_norm=True):
    if kind == "lora":
        return LoRALinear(base, RANK, ALPHA, dropout)
    return DoRALinear(base, RANK, ALPHA, dropout, detach_norm=detach_norm)


def randomize(adapter, seed=2):
    """Give B (and m) non-zero random values, as if the adapter had been trained."""
    torch.manual_seed(seed)
    with torch.no_grad():
        adapter.lora_B.normal_(std=0.1)
        if isinstance(adapter, DoRALinear):
            adapter.magnitude.mul_(1 + 0.1 * torch.randn_like(adapter.magnitude))


# ---------- 1. init equality ----------

@pytest.mark.parametrize("kind", ["lora", "dora"])
@pytest.mark.parametrize("bias", [True, False])
def test_init_equals_frozen_layer(kind, bias):
    base = make_base(bias)
    x = make_input()
    expected = base(x)                                     # (3, 5, OUT)
    adapter = make_adapter(kind, base).eval()
    assert torch.allclose(adapter(x), expected, atol=ATOL)


def test_dora_magnitude_init_and_frozen_base():
    base = make_base(bias=True)
    adapter = make_adapter("dora", base)
    assert torch.allclose(adapter.magnitude, torch.linalg.norm(base.weight, dim=1))  # m = ||W0||_c
    assert adapter.magnitude.shape == (OUT,)
    assert adapter.magnitude.requires_grad
    assert not adapter.base_layer.weight.requires_grad
    assert not adapter.base_layer.bias.requires_grad


# ---------- 2. merge equality ----------

@pytest.mark.parametrize("kind", ["lora", "dora"])
@pytest.mark.parametrize("bias", [True, False])
def test_merged_weight_equals_forward(kind, bias):
    base = make_base(bias)
    x = make_input()
    adapter = make_adapter(kind, base).eval()
    randomize(adapter)
    merged_out = F.linear(x, adapter.merged_weight(), base.bias)   # one ordinary linear layer
    assert torch.allclose(merged_out, adapter(x), atol=ATOL)
    # sanity check: the adapter really changed the output
    assert not torch.allclose(merged_out, base(x), atol=1e-3)


def test_dora_merged_row_norms_equal_magnitude():
    # By construction every row of the merged DoRA weight has norm m
    adapter = make_adapter("dora", make_base(bias=False))
    randomize(adapter)
    row_norms = torch.linalg.norm(adapter.merged_weight(), dim=1)
    assert torch.allclose(row_norms, adapter.magnitude, atol=ATOL)


# ---------- 3. PEFT equality ----------

class Wrapper(nn.Module):
    """PEFT adapts modules inside a model, so we put the single linear layer into a tiny model."""

    def __init__(self, linear):
        super().__init__()
        self.lin = linear

    def forward(self, x):
        return self.lin(x)


def make_peft_pair(kind, bias, dropout=0.0):
    """Our adapter and a PEFT adapter with identical W0, bias, A, B (and m)."""
    base = make_base(bias)
    ours = make_adapter(kind, copy.deepcopy(base), dropout)
    randomize(ours)

    config = LoraConfig(r=RANK, lora_alpha=ALPHA, lora_dropout=dropout,
                        target_modules=["lin"], use_dora=(kind == "dora"))
    peft_model = get_peft_model(Wrapper(copy.deepcopy(base)), config)
    peft_lin = peft_model.base_model.model.lin            # PEFT's lora.Linear

    with torch.no_grad():
        peft_lin.lora_A["default"].weight.copy_(ours.lora_A)        # (r, in)
        peft_lin.lora_B["default"].weight.copy_(ours.lora_B)        # (out, r)
        if kind == "dora":
            peft_lin.lora_magnitude_vector["default"].weight.copy_(ours.magnitude)  # (out,)
    return ours, peft_model, peft_lin


def peft_params(peft_lin, kind):
    params = {"A": peft_lin.lora_A["default"].weight, "B": peft_lin.lora_B["default"].weight}
    if kind == "dora":
        params["m"] = peft_lin.lora_magnitude_vector["default"].weight
    return params


def our_params(ours, kind):
    params = {"A": ours.lora_A, "B": ours.lora_B}
    if kind == "dora":
        params["m"] = ours.magnitude
    return params


@pytest.mark.parametrize("kind", ["lora", "dora"])
@pytest.mark.parametrize("bias", [True, False])
def test_peft_equality_eval(kind, bias):
    ours, peft_model, peft_lin = make_peft_pair(kind, bias)
    ours.eval()
    peft_model.eval()
    x = make_input()

    out_ours = ours(x)
    out_peft = peft_model(x)
    assert torch.allclose(out_ours, out_peft, atol=ATOL)

    # gradients of A, B (and m) for the same scalar loss
    torch.manual_seed(3)
    w = torch.randn_like(out_ours)                        # random weights -> every output matters
    (out_ours * w).sum().backward()
    (out_peft * w).sum().backward()
    theirs = peft_params(peft_lin, kind)
    for name, p in our_params(ours, kind).items():
        assert torch.allclose(p.grad, theirs[name].grad, atol=ATOL), f"gradient of {name} differs"


@pytest.mark.parametrize("kind", ["lora", "dora"])
def test_peft_equality_train_with_dropout(kind):
    # Same seed right before each forward -> both layers draw the same dropout mask
    ours, peft_model, peft_lin = make_peft_pair(kind, bias=True, dropout=0.5)
    ours.train()
    peft_model.train()
    x = make_input()

    torch.manual_seed(4)
    out_ours = ours(x)
    torch.manual_seed(4)
    out_peft = peft_model(x)
    assert torch.allclose(out_ours, out_peft, atol=ATOL)

    torch.manual_seed(5)
    w = torch.randn_like(out_ours)
    (out_ours * w).sum().backward()
    (out_peft * w).sum().backward()
    theirs = peft_params(peft_lin, kind)
    for name, p in our_params(ours, kind).items():
        assert torch.allclose(p.grad, theirs[name].grad, atol=ATOL), f"gradient of {name} differs"


# ---------- 4. trainable-parameter counts ----------

def count_trainable(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


@pytest.mark.parametrize("bias", [True, False])
def test_trainable_parameter_counts(bias):
    lora = make_adapter("lora", make_base(bias))
    dora = make_adapter("dora", make_base(bias))
    assert count_trainable(lora) == RANK * (IN + OUT)              # 4 * (32 + 24) = 224
    assert count_trainable(dora) == RANK * (IN + OUT) + OUT        # + magnitude: 224 + 24 = 248


def test_trainable_parameter_counts_match_peft():
    for kind in ("lora", "dora"):
        ours, peft_model, _ = make_peft_pair(kind, bias=True)
        assert count_trainable(ours) == count_trainable(peft_model)


# ---------- 5. detach_norm ----------

def test_detach_norm_same_forward_different_gradient():
    base = make_base(bias=True)
    x = make_input()
    detached = make_adapter("dora", copy.deepcopy(base), detach_norm=True)
    full = make_adapter("dora", copy.deepcopy(base), detach_norm=False)
    randomize(detached)
    full.load_state_dict(detached.state_dict())           # same W0, bias, A, B, m in both

    out_detached = detached(x)
    out_full = full(x)
    assert torch.allclose(out_detached, out_full, atol=ATOL)       # forward identical

    out_detached.sum().backward()
    out_full.sum().backward()
    # m's gradient does not go through the norm -> identical; A's gradient does -> different
    assert torch.allclose(detached.magnitude.grad, full.magnitude.grad, atol=ATOL)
    assert not torch.allclose(detached.lora_A.grad, full.lora_A.grad, atol=ATOL)
