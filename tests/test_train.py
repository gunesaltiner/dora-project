"""Tests for src/train.py. Run with: pytest tests/test_train.py -v

End-to-end runs use a TINY Qwen2 model saved to a temporary folder (real tokenizer, real data,
a few steps), so they check the whole pipeline in seconds without the 0.5B model.
"""
import csv
import math

import pytest
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from src.inject import MODEL_NAME, load_base_model
from src.train import CSV_COLUMNS, checkpoint_steps, make_run_id, parse_args, train


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    """Save a tiny random Qwen2 + the real Qwen tokenizer, loadable with from_pretrained(path)."""
    path = tmp_path_factory.mktemp("tiny_qwen")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    config = Qwen2Config(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    torch.manual_seed(0)
    # Like the real checkpoint: a causal LM without a "score" head (the head is created when loading)
    Qwen2ForCausalLM(config).save_pretrained(path)
    tokenizer.save_pretrained(path)
    return str(path)


def tiny_args(tiny_model_dir, tmp_path, method="dora", extra=()):
    argv = ["--dataset", "sst2", "--method", method, "--rank", "2", "--lr", "1e-3",
            "--epochs", "2", "--max_train", "32", "--max_eval", "32", "--max_steps", "4",
            "--batch_size", "8", "--model_name", tiny_model_dir,
            "--out", str(tmp_path / "results.csv"), "--ckpt_dir", str(tmp_path / "ckpts"), *extra]
    return parse_args(argv)


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ---------- small helpers ----------

def test_run_id_is_deterministic_and_lists_non_defaults():
    a = parse_args(["--dataset", "sst2", "--method", "dora", "--rank", "8", "--lr", "2e-4"])
    b = parse_args(["--dataset", "sst2", "--method", "dora", "--rank", "8", "--lr", "2e-4"])
    assert make_run_id(a) == make_run_id(b) == "sst2_dora_r8_a16_lr0.0002_s0_e1_nall_d1"
    c = parse_args(["--dataset", "sst2", "--method", "dora", "--rank", "8", "--lr", "2e-4",
                    "--batch_size", "8"])
    assert make_run_id(c).endswith("_b8")


def test_head_and_full_have_no_rank():
    args = parse_args(["--dataset", "emotion", "--method", "full", "--rank", "8", "--lr", "1e-5"])
    assert (args.rank, args.alpha) == (0, 0)


def test_checkpoint_steps():
    assert checkpoint_steps(100) == [25, 50, 75, 100]
    assert checkpoint_steps(4) == [1, 2, 3, 4]


# ---------- head initialisation ----------

@pytest.mark.parametrize("num_labels", [2, 6])
def test_zero_head_gives_chance_loss(tiny_model_dir, num_labels):
    model, tokenizer = load_base_model(num_labels, seed=0, model_name=tiny_model_dir)
    assert torch.count_nonzero(model.score.weight) == 0
    batch = tokenizer(["a gorgeous movie.", "bad."], padding=True, return_tensors="pt")
    with torch.no_grad():
        logits = model(**batch).logits                          # (2, num_labels)
    assert torch.allclose(logits, torch.zeros_like(logits))
    loss = F.cross_entropy(logits, torch.tensor([0, 1]))
    assert abs(loss.item() - math.log(num_labels)) < 1e-6      # chance level: ln(num_labels)


# ---------- end-to-end with the tiny model ----------

def test_train_writes_one_row_and_skips_rerun(tiny_model_dir, tmp_path):
    args = tiny_args(tiny_model_dir, tmp_path, extra=["--save_ckpts", "1"])
    row = train(args)
    rows = read_rows(args.out)
    assert len(rows) == 1
    assert list(rows[0].keys()) == CSV_COLUMNS
    assert rows[0]["run_id"] == make_run_id(args)
    assert 0.0 <= float(rows[0]["test_acc"]) <= 1.0
    assert int(rows[0]["best_epoch"]) in (1, 2)
    assert row["trainable_params"] < row["total_params"]

    # same settings again -> skipped, still one row
    assert train(args) is None
    assert len(read_rows(args.out)) == 1


def test_dora_checkpoints_contain_adapters_and_merged_qv(tiny_model_dir, tmp_path):
    args = tiny_args(tiny_model_dir, tmp_path, extra=["--save_ckpts", "1"])
    train(args)
    ckpt_dir = tmp_path / "ckpts" / make_run_id(args)
    files = sorted(p.name for p in ckpt_dir.iterdir())
    assert files == ["step_1.pt", "step_2.pt", "step_3.pt", "step_4.pt"]

    state = torch.load(ckpt_dir / "step_4.pt")
    q = "model.layers.0.self_attn.q_proj"
    assert state[f"{q}.lora_A"].shape == (2, 32)                 # (rank, in)
    assert f"{q}.magnitude" in state
    assert state[f"{q}.merged_weight"].shape == (32, 32)         # (out, in)
    assert "model.layers.0.self_attn.v_proj.merged_weight" in state
    assert "model.layers.0.mlp.up_proj.merged_weight" not in state   # only q / v are merged


def test_full_checkpoints_contain_qv_weights(tiny_model_dir, tmp_path):
    args = tiny_args(tiny_model_dir, tmp_path, method="full", extra=["--save_ckpts", "1"])
    train(args)
    state = torch.load(tmp_path / "ckpts" / make_run_id(args) / "step_4.pt")
    assert set(state) == {f"model.layers.{i}.self_attn.{m}.merged_weight"
                          for i in range(2) for m in ("q_proj", "v_proj")}


@pytest.mark.parametrize("method", ["head", "lora", "peft_dora"])
def test_other_methods_run(tiny_model_dir, tmp_path, method):
    args = tiny_args(tiny_model_dir, tmp_path, method=method)
    assert train(args) is not None
