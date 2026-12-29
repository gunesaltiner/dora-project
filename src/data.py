"""Load, split and tokenize SST-2 and Emotion (CLAUDE.md, Section 5).

Pipeline:
    load_splits()      -> DatasetDict with "train", "validation", "test" (columns: text, label)
    subsample()        -> optional fixed subset of the training split
    tokenize_splits()  -> columns: input_ids, attention_mask, label (no padding yet)
    collate_batch()    -> pads one batch dynamically and builds tensors
    build_dataloaders()-> puts everything together, returns three DataLoaders
"""
from functools import partial

import torch
from datasets import DatasetDict, load_dataset
from torch.utils.data import DataLoader

# Everything we need to know about each dataset in one place
DATASET_INFO = {
    "sst2": {
        "hf_id": "stanfordnlp/sst2",
        "config": None,
        "text_col": "sentence",
        "num_labels": 2,
        "label_names": ["negative", "positive"],
    },
    "emotion": {
        "hf_id": "dair-ai/emotion",
        "config": "split",  # 16,000 / 2,000 / 2,000; "unsplit" would be one big table
        "text_col": "text",
        "num_labels": 6,
        "label_names": ["sadness", "joy", "love", "anger", "fear", "surprise"],
    },
}

SPLIT_SEED = 42        # fixed seed for our SST-2 validation split and the train subset
SST2_VAL_FRACTION = 0.05


def load_splits(name):
    """Return a DatasetDict with our "train", "validation" and "test" splits.

    Every split has exactly two columns: "text" (str) and "label" (int).
    """
    info = DATASET_INFO[name]
    raw = load_dataset(info["hf_id"], info["config"])

    if name == "sst2":
        # The official SST-2 test labels are hidden (all -1), so we never use that split.
        # Official train -> our train + our validation (stratified 5%, seed 42).
        # Official validation (872) -> our test.
        split = raw["train"].train_test_split(
            test_size=SST2_VAL_FRACTION,
            stratify_by_column="label",  # same positive/negative ratio in both parts
            seed=SPLIT_SEED,
        )
        splits = DatasetDict({
            "train": split["train"],
            "validation": split["test"],
            "test": raw["validation"],
        })
    else:
        # Emotion already has a labelled train / validation / test split
        splits = DatasetDict({
            "train": raw["train"],
            "validation": raw["validation"],
            "test": raw["test"],
        })

    # Same column names for both datasets: "text" and "label" only
    if info["text_col"] != "text":
        splits = splits.rename_column(info["text_col"], "text")
    extra_cols = [c for c in splits["train"].column_names if c not in ("text", "label")]
    splits = splits.remove_columns(extra_cols)  # e.g. SST-2's "idx"

    # Every SST-2 text ends with a space -> the last token would always be " ".
    # Strip leading/trailing whitespace so the last token is a real word or punctuation.
    splits = splits.map(strip_text)
    return splits


def strip_text(example):
    return {"text": example["text"].strip()}


def subsample(dataset, n, seed=SPLIT_SEED):
    """Return a fixed random subset of n examples (same subset for every method and run seed)."""
    if n is None or n >= len(dataset):
        return dataset
    return dataset.shuffle(seed=seed).select(range(n))


def tokenize_splits(splits, tokenizer, max_length=64):
    """Tokenize every split. No padding here: padding is done per batch in collate_batch."""

    def tokenize(batch):
        # batch["text"] is a list of strings (batched=True gives up to 1000 examples at once)
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    # Result columns: input_ids (list[int]), attention_mask (list[int]), label (int)
    return splits.map(tokenize, batched=True, remove_columns=["text"])


def collate_batch(examples, pad_token_id):
    """Pad a list of tokenized examples to the longest one in the batch (right padding).

    examples: list of dicts {"input_ids": list[int], "attention_mask": list[int], "label": int}
    returns:  dict of tensors input_ids (batch, seq_len), attention_mask (batch, seq_len), labels (batch,)
    """
    max_len = max(len(ex["input_ids"]) for ex in examples)  # longest sequence in this batch

    input_ids = []
    attention_mask = []
    labels = []
    for ex in examples:
        n_pad = max_len - len(ex["input_ids"])
        input_ids.append(ex["input_ids"] + [pad_token_id] * n_pad)   # real tokens, then padding
        attention_mask.append(ex["attention_mask"] + [0] * n_pad)    # 1 = real token, 0 = padding
        labels.append(ex["label"])

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),            # (batch, seq_len)
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),  # (batch, seq_len)
        "labels": torch.tensor(labels, dtype=torch.long),                  # (batch,)
    }


def build_dataloaders(name, tokenizer, batch_size=16, max_length=64, max_train=None, seed=0,
                      max_eval=None):
    """Load, split, (optionally) subsample and tokenize a dataset; return DataLoaders.

    seed: the run seed; it only controls the shuffling order of the training batches.
    The splits and the subsets always use SPLIT_SEED, so they are identical in every run.
    max_eval: ONLY for quick smoke tests — fixed subset of validation and test.
    """
    splits = load_splits(name)
    splits["train"] = subsample(splits["train"], max_train)
    splits["validation"] = subsample(splits["validation"], max_eval)
    splits["test"] = subsample(splits["test"], max_eval)
    tokenized = tokenize_splits(splits, tokenizer, max_length)

    collate = partial(collate_batch, pad_token_id=tokenizer.pad_token_id)
    generator = torch.Generator().manual_seed(seed)  # reproducible shuffling of the training data

    loaders = {
        "train": DataLoader(tokenized["train"], batch_size=batch_size, shuffle=True,
                            collate_fn=collate, generator=generator),
        "validation": DataLoader(tokenized["validation"], batch_size=batch_size, shuffle=False,
                                 collate_fn=collate),
        "test": DataLoader(tokenized["test"], batch_size=batch_size, shuffle=False,
                           collate_fn=collate),
    }
    return loaders, DATASET_INFO[name]["num_labels"]
