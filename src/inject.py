"""Prepare Qwen2.5-0.5B for one of the methods (CLAUDE.md, Section 6).

    load_base_model()  -> fp32 classification model, pad token set, score head re-initialised with a seed
    inject_adapters()  -> replace the target nn.Linear layers with our LoRALinear / DoRALinear
    prepare_model()    -> freeze / unfreeze parameters for head, lora, dora, full, peft_lora, peft_dora

Run `python -m src.inject` to print the parameter counts of every method.
"""
import argparse

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.adapters import DoRALinear, LoRALinear
from src.utils import count_parameters, set_seed

MODEL_NAME = "Qwen/Qwen2.5-0.5B"
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "up_proj", "down_proj")  # paper: Q, K, V, Up, Down
METHODS = ("head", "lora", "dora", "full", "peft_lora", "peft_dora")


def load_base_model(num_labels, seed, model_name=MODEL_NAME):
    """Load the pretrained model in fp32 with a freshly initialised classification head.

    The head `score` (Linear hidden -> num_labels, no bias) is initialised with ZEROS:
    Qwen's last hidden state has a norm of ~300, so even a small random head (std 0.02) gives
    logits around +-10 and a first loss of ~6 instead of ln(2) = 0.69. With zeros all logits
    start at 0 and the first loss is exactly ln(num_labels) (CLAUDE.md, Section 12.5/12.7).
    The run seed still controls the adapters' A initialisation and the batch order.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # transformers 5.x would load the checkpoint dtype (bfloat16) -> ask for float32 explicitly
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_labels, dtype=torch.float32)
    model.config.pad_token_id = tokenizer.pad_token_id  # needed for last non-padding token pooling

    set_seed(seed)
    nn.init.zeros_(model.score.weight)                   # score.weight: (num_labels, hidden), all 0
    return model, tokenizer


def freeze_all(model):
    for p in model.parameters():
        p.requires_grad_(False)


def inject_adapters(model, method, rank, alpha, dropout=0.05, detach_norm=True,
                    target_modules=TARGET_MODULES):
    """Replace every nn.Linear whose name ends with a target name by LoRALinear or DoRALinear.

    Returns the list of replaced module names, e.g. "model.layers.0.self_attn.q_proj".
    """
    # 1) collect the names first (changing a model while iterating over it is not safe)
    names = []
    for name, module in model.named_modules():
        short_name = name.split(".")[-1]                 # "model.layers.0.self_attn.q_proj" -> "q_proj"
        if short_name in target_modules and isinstance(module, nn.Linear):
            names.append(name)

    # 2) replace them one by one
    for name in names:
        parent_name, child_name = name.rsplit(".", 1)    # "model.layers.0.self_attn", "q_proj"
        parent = model.get_submodule(parent_name)
        base_layer = getattr(parent, child_name)
        if method == "lora":
            new_layer = LoRALinear(base_layer, rank, alpha, dropout)
        elif method == "dora":
            new_layer = DoRALinear(base_layer, rank, alpha, dropout, detach_norm=detach_norm)
        else:
            raise ValueError(f"inject_adapters: unknown method {method}")
        setattr(parent, child_name, new_layer)           # the adapter now sits where the Linear was
    return names


def prepare_model(model, method, rank=8, alpha=16, dropout=0.05, detach_norm=True):
    """Set which parameters are trainable for the given method. Returns the (possibly wrapped) model.

    head      : only `score`
    lora/dora : our adapters on the target modules + `score`
    full      : everything
    peft_*    : PEFT's LoRA / DoRA on the target modules + `score` (only for the correctness check)
    """
    if method == "full":
        for p in model.parameters():
            p.requires_grad_(True)
        return model

    if method == "head":
        freeze_all(model)
        model.score.weight.requires_grad_(True)
        return model

    if method in ("lora", "dora"):
        freeze_all(model)
        inject_adapters(model, method, rank, alpha, dropout, detach_norm)  # A, B (and m) are trainable
        model.score.weight.requires_grad_(True)
        return model

    if method in ("peft_lora", "peft_dora"):
        config = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            lora_dropout=dropout,
            target_modules=list(TARGET_MODULES),
            use_dora=(method == "peft_dora"),
            modules_to_save=["score"],   # PEFT keeps a trainable copy of the head
        )
        return get_peft_model(model, config)  # freezes everything else itself

    raise ValueError(f"unknown method {method}; choose from {METHODS}")


def main():
    parser = argparse.ArgumentParser(description="Print parameter counts for every method.")
    parser.add_argument("--num_labels", type=int, default=2)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=None, help="default: 2 * rank")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    alpha = args.alpha if args.alpha is not None else 2 * args.rank

    print(f"num_labels={args.num_labels} rank={args.rank} alpha={alpha}")
    print(f"{'method':10s} {'trainable':>12s} {'total':>12s} {'trainable %':>12s}")
    for method in METHODS:
        model, _ = load_base_model(args.num_labels, args.seed)
        set_seed(args.seed)                               # same A initialisation for lora and dora
        model = prepare_model(model, method, args.rank, alpha)
        trainable, total = count_parameters(model)
        print(f"{method:10s} {trainable:12,d} {total:12,d} {100 * trainable / total:11.4f}%")


if __name__ == "__main__":
    main()
