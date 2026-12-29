"""Tests for src/data.py (CLAUDE.md, Section 5). Run with: pytest tests/test_data.py -v

The datasets and the tokenizer are downloaded once and then read from the Hugging Face cache.
"""
import pytest
import torch
from datasets import DatasetDict
from transformers import AutoTokenizer

from src.data import (build_dataloaders, collate_batch, load_splits, subsample,
                      tokenize_splits)

MODEL_NAME = "Qwen/Qwen2.5-0.5B"


# Fixtures with scope="module" are created once and shared by all tests in this file
@pytest.fixture(scope="module")
def sst2():
    return load_splits("sst2")


@pytest.fixture(scope="module")
def emotion():
    return load_splits("emotion")


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_NAME)


# ---------- split sizes ----------

def test_sst2_split_sizes(sst2):
    # official train (67,349) is divided into our train + our validation
    assert len(sst2["train"]) + len(sst2["validation"]) == 67349
    assert len(sst2["validation"]) == 3368   # 5% of 67,349, rounded up
    assert len(sst2["test"]) == 872          # official validation = our test


def test_emotion_split_sizes(emotion):
    assert len(emotion["train"]) == 16000
    assert len(emotion["validation"]) == 2000
    assert len(emotion["test"]) == 2000


def test_columns(sst2, emotion):
    for splits in (sst2, emotion):
        for split in ("train", "validation", "test"):
            assert splits[split].column_names == ["text", "label"]


def test_texts_are_stripped(sst2, emotion):
    for splits in (sst2, emotion):
        for split in ("train", "validation", "test"):
            texts = list(splits[split]["text"])
            assert all(t == t.strip() for t in texts)


# ---------- label sets ----------

def test_sst2_labels(sst2):
    for split in ("train", "validation", "test"):
        labels = set(sst2[split]["label"])
        assert labels == {0, 1}   # in particular: no hidden -1 labels in our test split


def test_emotion_labels(emotion):
    for split in ("train", "validation", "test"):
        assert set(emotion[split]["label"]) == set(range(6))


def test_sst2_validation_is_stratified(sst2):
    # the positive ratio of our validation split should match our train split
    train_pos = sum(sst2["train"]["label"]) / len(sst2["train"])
    val_pos = sum(sst2["validation"]["label"]) / len(sst2["validation"])
    assert abs(train_pos - val_pos) < 0.005


# ---------- reproducibility ----------

def test_sst2_split_is_deterministic(sst2):
    again = load_splits("sst2")
    assert list(again["validation"]["text"][:20]) == list(sst2["validation"]["text"][:20])


def test_subsample(sst2):
    a = subsample(sst2["train"], 1000)
    b = subsample(sst2["train"], 1000)
    assert len(a) == 1000
    assert list(a["text"]) == list(b["text"])                  # same subset every time
    assert subsample(sst2["train"], None) is sst2["train"]     # None = use everything


# ---------- tokenization and padding ----------

def test_tokenize_truncates_and_does_not_pad(emotion, tokenizer):
    small = DatasetDict({"train": emotion["train"].select(range(2000))})
    tokenized = tokenize_splits(small, tokenizer, max_length=64)["train"]
    lengths = [len(ids) for ids in tokenized["input_ids"]]
    assert max(lengths) <= 64
    assert len(set(lengths)) > 1                              # different lengths -> no padding yet
    assert tokenized.column_names == ["label", "input_ids", "attention_mask"]


def test_collate_batch_right_padding():
    pad = 99
    examples = [
        {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "label": 0},
        {"input_ids": [4],       "attention_mask": [1],       "label": 1},
    ]
    batch = collate_batch(examples, pad_token_id=pad)
    assert batch["input_ids"].tolist() == [[1, 2, 3], [4, pad, pad]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    assert batch["labels"].tolist() == [0, 1]
    assert batch["input_ids"].dtype == torch.long


def test_build_dataloaders(tokenizer):
    loaders, num_labels = build_dataloaders("sst2", tokenizer, batch_size=16, max_train=200, seed=0)
    assert num_labels == 2
    assert len(loaders["train"].dataset) == 200
    assert len(loaders["test"].dataset) == 872

    small, _ = build_dataloaders("sst2", tokenizer, max_train=200, max_eval=50)
    assert len(small["validation"].dataset) == 50
    assert len(small["test"].dataset) == 50

    batch = next(iter(loaders["train"]))
    assert batch["input_ids"].shape[0] == 16                   # (batch, seq_len)
    assert batch["input_ids"].shape == batch["attention_mask"].shape
    assert batch["labels"].shape == (16,)


def test_train_shuffle_depends_on_seed(tokenizer):
    a, _ = build_dataloaders("sst2", tokenizer, batch_size=16, max_train=200, seed=0)
    b, _ = build_dataloaders("sst2", tokenizer, batch_size=16, max_train=200, seed=0)
    c, _ = build_dataloaders("sst2", tokenizer, batch_size=16, max_train=200, seed=1)
    # first batch of the first epoch of each loader
    ids_a = next(iter(a["train"]))["input_ids"]
    ids_b = next(iter(b["train"]))["input_ids"]
    ids_c = next(iter(c["train"]))["input_ids"]
    assert torch.equal(ids_a, ids_b)                                       # same seed -> same order
    assert not (ids_a.shape == ids_c.shape and torch.equal(ids_a, ids_c))  # other seed -> other order
