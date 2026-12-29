"""ONE training run from command-line arguments; appends one row to a results CSV (CLAUDE.md, Section 7).

Example (E0 smoke test):
    python -m src.train --dataset sst2 --method dora --rank 4 --lr 2e-4 --seed 0 \
        --epochs 2 --max_train 200 --max_steps 20 --max_eval 200 --out results/smoke.csv
"""
import argparse
import csv
import os
import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from transformers import get_linear_schedule_with_warmup

from src.adapters import DoRALinear, LoRALinear
from src.data import DATASET_INFO, build_dataloaders
from src.inject import METHODS, MODEL_NAME, load_base_model, prepare_model
from src.utils import (count_parameters, get_device, git_commit, peak_memory_mb,
                       reset_peak_memory, set_seed, synchronize)

CSV_COLUMNS = [
    "run_id", "timestamp", "dataset", "method", "rank", "alpha", "lr", "seed", "epochs",
    "batch_size", "max_train", "detach_norm", "trainable_params", "total_params", "trainable_pct",
    "best_epoch", "val_acc", "val_f1", "test_acc", "test_f1", "train_time_s", "time_per_step_ms",
    "peak_mem_mb", "device", "git_commit",
]
CKPT_MODULES = ("q_proj", "v_proj")   # merged weights saved for the ΔM / ΔD analysis


# ---------- command line and run id ----------

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="One training run.")
    # arguments from CLAUDE.md, Section 7
    p.add_argument("--dataset", choices=list(DATASET_INFO), required=True)
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=int, default=None, help="default: 2 * rank")
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_train", type=int, default=None, help="fixed train subset (seed 42)")
    p.add_argument("--detach_norm", type=int, choices=[0, 1], default=1)
    p.add_argument("--save_ckpts", type=int, choices=[0, 1], default=0)
    p.add_argument("--out", default="results/main.csv")
    # extra arguments (defaults = values from CLAUDE.md)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--warmup_steps", type=int, default=100, help="capped at 6%% of all steps")
    p.add_argument("--max_length", type=int, default=64)
    p.add_argument("--max_steps", type=int, default=None, help="smoke tests only: stop after N steps")
    p.add_argument("--max_eval", type=int, default=None, help="smoke tests only: subset of val/test")
    p.add_argument("--model_name", default=MODEL_NAME)
    p.add_argument("--ckpt_dir", default="checkpoints")
    args = p.parse_args(argv)

    if args.method in ("head", "full"):
        args.rank, args.alpha = 0, 0          # no adapters: rank / alpha are meaningless
    elif args.alpha is None:
        args.alpha = 2 * args.rank            # alpha = 2r (CLAUDE.md, Section 2.4)
    return args


def make_run_id(args):
    """Deterministic id built from the settings, e.g. sst2_dora_r8_a16_lr0.0002_s0_e3_n10000_d1.

    The same settings always give the same id -> a finished run can be skipped after a Colab disconnect.
    Settings that differ from their default are appended, e.g. "_b8" for batch size 8.
    """
    n = args.max_train if args.max_train is not None else "all"
    run_id = (f"{args.dataset}_{args.method}_r{args.rank}_a{args.alpha}_lr{args.lr:g}"
              f"_s{args.seed}_e{args.epochs}_n{n}_d{args.detach_norm}")
    extras = [  # (short name, value, default)
        ("b", args.batch_size, 16),
        ("drop", args.dropout, 0.05),
        ("wd", args.weight_decay, 0.0),
        ("wu", args.warmup_steps, 100),
        ("len", args.max_length, 64),
        ("steps", args.max_steps, None),
        ("eval", args.max_eval, None),
    ]
    for short, value, default in extras:
        if value != default:
            run_id += f"_{short}{value}"
    return run_id


def run_exists(csv_path, run_id):
    if not os.path.exists(csv_path):
        return False
    with open(csv_path, newline="") as f:
        return any(row["run_id"] == run_id for row in csv.DictReader(f))


def append_row(csv_path, row):
    """Append one row; write the header first if the file is new. Never overwrites."""
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    new_file = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


# ---------- evaluation ----------

@torch.no_grad()
def evaluate(model, loader, device):
    """Accuracy and macro-F1 on one split."""
    model.eval()
    all_preds = []
    all_labels = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)                 # (batch, seq_len)
        attention_mask = batch["attention_mask"].to(device)       # (batch, seq_len)
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits  # (batch, num_labels)
        preds = logits.argmax(dim=-1)                             # (batch,) predicted class
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(batch["labels"].tolist())
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")         # every class weighted equally
    return acc, f1


# ---------- checkpoints for the ΔM / ΔD analysis ----------

def checkpoint_steps(total_steps):
    """3 evenly spaced steps + the last step, e.g. 100 -> [25, 50, 75, 100]."""
    steps = {round(total_steps * i / 4) for i in (1, 2, 3)}
    steps.add(total_steps)
    return sorted(s for s in steps if s > 0)


def save_checkpoint(model, method, path):
    """Save A, B, m of every adapter and the (merged) weights of q_proj / v_proj."""
    state = {}
    for name, module in model.named_modules():
        short_name = name.split(".")[-1]
        if isinstance(module, LoRALinear):
            state[f"{name}.lora_A"] = module.lora_A.detach().cpu().clone()
            state[f"{name}.lora_B"] = module.lora_B.detach().cpu().clone()
            if isinstance(module, DoRALinear):
                state[f"{name}.magnitude"] = module.magnitude.detach().cpu().clone()
            if short_name in CKPT_MODULES:
                state[f"{name}.merged_weight"] = module.merged_weight().detach().cpu().clone()
        elif method == "full" and short_name in CKPT_MODULES and isinstance(module, nn.Linear):
            state[f"{name}.merged_weight"] = module.weight.detach().cpu().clone()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


# ---------- one run ----------

def train(args):
    run_id = make_run_id(args)
    if run_exists(args.out, run_id):
        print(f"[skip] {run_id} already in {args.out}")
        return None
    print(f"[run] {run_id}")

    device = get_device()
    num_labels = DATASET_INFO[args.dataset]["num_labels"]

    # Model: load (head initialised with the seed), then seed again before the adapters' A init
    model, tokenizer = load_base_model(num_labels, args.seed, args.model_name)
    set_seed(args.seed)
    model = prepare_model(model, args.method, args.rank, args.alpha, args.dropout, bool(args.detach_norm))
    model.to(device)
    trainable_params, total_params = count_parameters(model)
    print(f"trainable params: {trainable_params:,} / {total_params:,}")

    # Data: fixed splits / subsets; the run seed only changes the order of the training batches
    loaders, _ = build_dataloaders(args.dataset, tokenizer, args.batch_size, args.max_length,
                                   args.max_train, args.seed, args.max_eval)

    # Optimizer and schedule
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(loaders["train"])
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = min(args.warmup_steps, round(0.06 * total_steps))   # 100, or 6% for short runs
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    ckpt_steps = checkpoint_steps(total_steps) if args.save_ckpts else []
    log_every = max(1, total_steps // 20)                              # about 20 log lines per run
    print(f"device={device} total_steps={total_steps} warmup={warmup_steps} ckpt_steps={ckpt_steps}")

    step = 0
    train_time = 0.0                                                   # seconds, without evaluation
    best = None
    reset_peak_memory(device)

    for epoch in range(1, args.epochs + 1):
        model.train()
        synchronize(device)
        start = time.perf_counter()
        for batch in loaders["train"]:
            input_ids = batch["input_ids"].to(device)                  # (batch, seq_len)
            attention_mask = batch["attention_mask"].to(device)        # (batch, seq_len)
            labels = batch["labels"].to(device)                        # (batch,)

            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits  # (batch, num_labels)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)       # gradient clipping 1.0
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1

            if step == 1 or step % log_every == 0:
                print(f"epoch {epoch} step {step}/{total_steps} loss {loss.item():.4f} "
                      f"lr {scheduler.get_last_lr()[0]:.2e}")
            if step in ckpt_steps:
                synchronize(device)
                train_time += time.perf_counter() - start              # pause the clock while saving
                save_checkpoint(model, args.method, os.path.join(args.ckpt_dir, run_id, f"step_{step}.pt"))
                start = time.perf_counter()
            if step >= total_steps:
                break
        synchronize(device)
        train_time += time.perf_counter() - start

        # Validation decides the best epoch; test is measured every epoch but only reported for that epoch
        val_acc, val_f1 = evaluate(model, loaders["validation"], device)
        test_acc, test_f1 = evaluate(model, loaders["test"], device)
        print(f"epoch {epoch}: val_acc {val_acc:.4f} val_f1 {val_f1:.4f}")
        if best is None or val_acc > best["val_acc"]:
            best = {"epoch": epoch, "val_acc": val_acc, "val_f1": val_f1,
                    "test_acc": test_acc, "test_f1": test_f1}
        if step >= total_steps:
            break

    peak = peak_memory_mb(device)
    device_name = str(device)
    if device.type == "cuda":
        device_name += f" ({torch.cuda.get_device_name(0)})"

    row = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "dataset": args.dataset,
        "method": args.method,
        "rank": args.rank,
        "alpha": args.alpha,
        "lr": args.lr,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "max_train": args.max_train if args.max_train is not None else "",
        "detach_norm": args.detach_norm,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(100 * trainable_params / total_params, 4),
        "best_epoch": best["epoch"],
        "val_acc": round(best["val_acc"], 4),
        "val_f1": round(best["val_f1"], 4),
        "test_acc": round(best["test_acc"], 4),
        "test_f1": round(best["test_f1"], 4),
        "train_time_s": round(train_time, 1),
        "time_per_step_ms": round(1000 * train_time / step, 1),
        "peak_mem_mb": round(peak, 1) if peak is not None else "",
        "device": device_name,
        "git_commit": git_commit(),
    }
    append_row(args.out, row)                                          # saved immediately after the run
    print(f"[done] best epoch {best['epoch']}: val_acc {best['val_acc']:.4f} "
          f"test_acc {best['test_acc']:.4f} -> {args.out}")
    return row


def main(argv=None):
    train(parse_args(argv))


if __name__ == "__main__":
    main()
