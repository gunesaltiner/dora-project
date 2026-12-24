"""Tests for src/inject.py. Run with: pytest tests/test_inject.py -v

They use a TINY randomly initialised Qwen2 model (same architecture: GQA, bias in q/k/v,
no bias in the MLP), so no download is needed and the tests run in seconds.
"""
import copy

import pytest
import torch
import torch.nn as nn
from transformers import Qwen2Config, Qwen2ForSequenceClassification

from src.adapters import DoRALinear, LoRALinear
from src.inject import TARGET_MODULES, inject_adapters, prepare_model
from src.utils import count_parameters, set_seed

HIDDEN, FFN, LAYERS, HEADS, KV_HEADS, VOCAB = 64, 128, 2, 4, 2, 1000
NUM_LABELS, RANK, ALPHA = 3, 4, 8
PAD = 0
ATOL = 1e-5


def make_tiny_model():
    set_seed(0)
    config = Qwen2Config(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=FFN,
                         num_hidden_layers=LAYERS, num_attention_heads=HEADS,
                         num_key_value_heads=KV_HEADS, num_labels=NUM_LABELS, pad_token_id=PAD)
    return Qwen2ForSequenceClassification(config).eval()


def make_batch():
    torch.manual_seed(1)
    input_ids = torch.randint(1, VOCAB, (3, 7))          # (batch, seq_len); 0 is reserved for padding
    input_ids[1, 5:] = PAD                               # right padding in the second example
    attention_mask = (input_ids != PAD).long()
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def target_linears(model):
    """(name, nn.Linear) of every target module of the ORIGINAL model."""
    return [(n, m) for n, m in model.named_modules()
            if n.split(".")[-1] in TARGET_MODULES and isinstance(m, nn.Linear)]


# ---------- which modules are replaced ----------

@pytest.mark.parametrize("method, cls", [("lora", LoRALinear), ("dora", DoRALinear)])
def test_inject_replaces_exactly_the_targets(method, cls):
    model = make_tiny_model()
    names = inject_adapters(model, method, RANK, ALPHA)
    assert len(names) == len(TARGET_MODULES) * LAYERS   # 5 per layer
    for layer in model.model.layers:
        for name in ("q_proj", "k_proj", "v_proj"):
            assert isinstance(getattr(layer.self_attn, name), cls)
        for name in ("up_proj", "down_proj"):
            assert isinstance(getattr(layer.mlp, name), cls)
        # not targeted -> still a plain nn.Linear
        assert type(layer.self_attn.o_proj) is nn.Linear
        assert type(layer.mlp.gate_proj) is nn.Linear
    assert type(model.score) is nn.Linear


# ---------- trainable parameters ----------

def expected_adapter_params(model, method):
    total = 0
    for _, lin in target_linears(model):
        total += RANK * (lin.in_features + lin.out_features)   # A and B
        if method == "dora":
            total += lin.out_features                           # magnitude
    return total


@pytest.mark.parametrize("method", ["head", "lora", "dora", "full", "peft_lora", "peft_dora"])
def test_trainable_parameter_counts(method):
    model = make_tiny_model()
    _, total_before = count_parameters(model)
    head_params = HIDDEN * NUM_LABELS
    if method in ("lora", "dora", "peft_lora", "peft_dora"):
        expected = expected_adapter_params(model, method.replace("peft_", "")) + head_params
    elif method == "head":
        expected = head_params
    else:  # full
        expected = total_before

    model = prepare_model(model, method, RANK, ALPHA)
    trainable, _ = count_parameters(model)
    assert trainable == expected


def test_lora_freezes_base_model():
    model = prepare_model(make_tiny_model(), "lora", RANK, ALPHA)
    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
    for n in trainable_names:
        assert n.endswith(("lora_A", "lora_B", "magnitude")) or n == "score.weight", n
    assert not model.model.embed_tokens.weight.requires_grad
    assert not model.model.layers[0].self_attn.q_proj.base_layer.weight.requires_grad


def test_adapter_dropout_default():
    model = prepare_model(make_tiny_model(), "dora", RANK, ALPHA)
    assert model.model.layers[0].self_attn.q_proj.dropout.p == 0.05


# ---------- the model output ----------

@pytest.mark.parametrize("method", ["lora", "dora"])
def test_output_unchanged_at_init(method):
    original = make_tiny_model()
    adapted = prepare_model(copy.deepcopy(original), method, RANK, ALPHA).eval()
    batch = make_batch()
    with torch.no_grad():
        assert torch.allclose(adapted(**batch).logits, original(**batch).logits, atol=ATOL)


@pytest.mark.parametrize("method", ["lora", "dora"])
def test_whole_model_matches_peft(method):
    """End-to-end: our adapters and PEFT's, with the same A, B, m, give the same logits and gradients."""
    base = make_tiny_model()
    ours = prepare_model(copy.deepcopy(base), method, RANK, ALPHA)
    peft_model = prepare_model(copy.deepcopy(base), "peft_" + method, RANK, ALPHA)
    peft_inner = peft_model.base_model.model             # the Qwen model inside the PEFT wrapper

    # give our adapters random "trained" values and copy them into PEFT's layers
    set_seed(2)
    with torch.no_grad():
        for name, module in ours.named_modules():
            if isinstance(module, LoRALinear):
                module.lora_B.normal_(std=0.1)
                peft_layer = peft_inner.get_submodule(name)
                peft_layer.lora_A["default"].weight.copy_(module.lora_A)
                peft_layer.lora_B["default"].weight.copy_(module.lora_B)
                if isinstance(module, DoRALinear):
                    module.magnitude.mul_(1 + 0.1 * torch.randn_like(module.magnitude))
                    peft_layer.lora_magnitude_vector["default"].weight.copy_(module.magnitude)

    ours.eval()
    peft_model.eval()
    batch = make_batch()
    labels = torch.tensor([0, 1, 2])
    out_ours = ours(**batch, labels=labels)              # HF computes the cross-entropy loss
    out_peft = peft_model(**batch, labels=labels)
    assert torch.allclose(out_ours.logits, out_peft.logits, atol=ATOL)

    out_ours.loss.backward()
    out_peft.loss.backward()
    for name, module in ours.named_modules():
        if isinstance(module, LoRALinear):
            peft_layer = peft_inner.get_submodule(name)
            assert torch.allclose(module.lora_B.grad, peft_layer.lora_B["default"].weight.grad, atol=ATOL), name
            assert torch.allclose(module.lora_A.grad, peft_layer.lora_A["default"].weight.grad, atol=ATOL), name
