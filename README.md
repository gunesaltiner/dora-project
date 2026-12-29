# DoRA vs. LoRA at Small Scale

From-scratch PyTorch implementation of **LoRA** and **DoRA** (Liu et al., ICML 2024, [arXiv:2402.09353](https://arxiv.org/abs/2402.09353)),
verified against Hugging Face PEFT and compared on **Qwen2.5-0.5B** for text classification (SST-2, Emotion).
AI425/525 course project. The full project brief, design decisions and progress log are in [CLAUDE.md](CLAUDE.md).

## Setup (local, macOS / Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # exact local versions: requirements-lock.txt
```

The model and datasets are downloaded from the Hugging Face Hub on first use (~1 GB).

## Tests

```bash
python -m pytest tests/ -v
```

| file | checks |
|---|---|
| `tests/test_data.py` | splits, label sets, stripping, tokenization, dynamic padding, dataloaders |
| `tests/test_adapters.py` | init / merge equality, **PEFT equality** (outputs and gradients), parameter counts, `detach_norm` |
| `tests/test_inject.py` | module replacement, trainable parameters per method, whole-model PEFT equality (tiny Qwen2) |
| `tests/test_train.py` | run id, zero head = chance loss, end-to-end runs with a tiny Qwen2, CSV and checkpoints |

## One training run

```bash
python -m src.train --dataset {sst2,emotion} --method {head,lora,dora,full,peft_lora,peft_dora} \
    --rank 8 --lr 2e-4 --seed 0 --epochs 3 --max_train 10000 --out results/main.csv
```

- `--alpha` defaults to `2 * rank`; `--detach_norm 1` (default) detaches DoRA's norm; `--save_ckpts 1` saves
  checkpoints for the ΔM / ΔD analysis to `checkpoints/{run_id}/`.
- Each run appends **one row** to the CSV. A run whose `run_id` is already in the CSV is skipped, so the same
  list of commands can simply be restarted after an interruption.
- Smoke test (E0): `python -m src.train --dataset sst2 --method dora --rank 4 --lr 2e-4 --epochs 2 --max_train 200 --max_steps 20 --max_eval 200 --out results/smoke.csv`

Parameter counts of every method: `python -m src.inject --num_labels 2 --rank 8`.

## Repository layout

```
src/data.py       load + split + tokenize SST-2 / Emotion, dynamic padding
src/adapters.py   LoRALinear, DoRALinear
src/inject.py     load the model, insert adapters, freeze / unfreeze per method
src/train.py      one run from the command line -> one CSV row
src/utils.py      seed, device, parameter count, timing, memory, git commit
notebooks/        00_check_setup.ipynb (environment check)
results/          CSV files (in git)      figures/  plots (in git)
checkpoints/      adapter / merged weights for the analysis (not in git)
```
