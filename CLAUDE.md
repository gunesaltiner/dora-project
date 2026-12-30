# CLAUDE.md — DoRA vs. LoRA at Small Scale (AI425/525 course project)

This file is the project brief for Claude Code. Read it fully at the start of every session and follow it.

## 0. Who I am and how to work with me

- I am Güneş Altıner, a master's student in AI (AI425/525, LLM course based on Raschka, *Build a Large Language Model (From Scratch)*).
- **Answer me in Turkish.** Code, comments, file names, commit messages and the report are in **English**.
- I must be able to **explain every line** of this project in my report and presentation. Therefore:
  - Write **simple, readable PyTorch**, in the style of the book (small classes, explicit loops, no clever one-liners).
  - Add short comments that say **what a line does and the tensor shapes**, e.g. `# (batch, seq_len, d_out)`.
  - Before writing a larger piece of code, give me a **short plan** (which files, which functions) and wait for my OK.
  - After writing code, explain it to me briefly in Turkish (what it does, why, how it is tested).
- Work in **small steps**: one module → its test → my review → git commit. Do not write the whole project at once.
- Never silently change the experiment design in this file. If something here seems wrong or impossible, tell me and propose a change.
- Do not invent results, numbers or citations. Every number in the report must come from a run in `results/` or from the paper.

## 1. Project in one paragraph

From-scratch PyTorch implementation of **LoRA** and **DoRA** layers, verified against the Hugging Face **PEFT** implementation, applied to **Qwen2.5-0.5B** for text classification on **SST-2** and **Emotion**. The two methods are compared across ranks (1–16) with multiple random seeds against **head-only** and **full fine-tuning** baselines, measuring accuracy, number of trainable parameters, training time and memory. The paper's **weight-decomposition analysis** (magnitude vs. direction changes, ΔM / ΔD) is reproduced to test whether DoRA's learning pattern resembles full fine-tuning at small scale. If time permits, the experiments are repeated on GPT-2 small.

**Research questions**
1. Does our from-scratch DoRA match PEFT's DoRA numerically? (correctness)
2. Does DoRA beat LoRA at small scale, and is the gap larger at low ranks, as the paper reports for LLaMA-7B? (main question; a "no / only small difference" answer is a valid result)
3. Does DoRA show a learning pattern (ΔM vs. ΔD) closer to full fine-tuning than LoRA does?
4. What does DoRA cost compared to LoRA (parameters, time, memory), and what does the paper's "detach the norm" trick save?

## 2. Reference paper (facts to use — do not change)

- Liu, S.-Y., Wang, C.-Y., Yin, H., Molchanov, P., Wang, Y.-C. F., Cheng, K.-T., Chen, M.-H. **"DoRA: Weight-Decomposed Low-Rank Adaptation."** ICML 2024 (Oral). https://arxiv.org/abs/2402.09353 — official code: https://github.com/NVlabs/DoRA
- ⚠️ Do not confuse it with a different paper that uses the same acronym: "DoRA: Enhancing Parameter-Efficient Fine-Tuning with Dynamic Rank Distribution" (arXiv:2405.17357). We only use arXiv:2402.09353.

### 2.1 Method
- Pretrained weight `W0`. LoRA: `W' = W0 + s·B·A`, with `A ∈ R^{r×in}`, `B ∈ R^{out×r}`, `B = 0` at init, scaling `s = α / r`.
- DoRA (paper Eq. 5): `W' = m · (W0 + s·B·A) / ||W0 + s·B·A||_c`
  - `m` = trainable **magnitude** vector, initialised as `m = ||W0||_c`; `W0` frozen; `A`, `B` as in LoRA.
  - `||·||_c` is the norm of each weight vector that belongs to **one output feature**. In PyTorch's `nn.Linear` layout `weight` has shape `(out_features, in_features)`, so this is `torch.linalg.norm(weight, dim=1)` → shape `(out_features,)`. Our PEFT comparison test (Section 6) is the final judge of this convention.
  - At init (`B = 0`) DoRA's output equals the frozen layer's output exactly.
- **Detach trick** (paper Sec. 4.3): treat `||W0 + s·B·A||_c` as a constant (no gradient through the norm). Paper: −24.4% training memory on LLaMA-7B, −12.4% on VL-BART, about 0.2 accuracy difference. Implement as a flag `detach_norm: bool` (default `True`, which is also what PEFT does).
- **Bias** (Qwen2's `q_proj`, `k_proj`, `v_proj` have a bias; `up_proj`, `down_proj` do not): the magnitude scales the weight part only; the bias is added unchanged. Match PEFT's behaviour; the PEFT test decides.
- An efficient equivalent forward (used by PEFT): with `base = x @ W0ᵀ` (without bias) and `lora = s · x @ Aᵀ @ Bᵀ`, `scale = m / ||W0 + s·B·A||_c`, output `= scale · (base + lora) + bias`. Either form is fine if the test passes.
- After training DoRA can be merged into a single weight (no inference overhead).

### 2.2 Weight-decomposition analysis (paper Eq. 3–4)
For a weight matrix with `k` output features (columns in the paper's notation), at checkpoint `t`:
- `ΔM_t = (1/k) Σ_n | m_t^n − m_0^n |` (mean absolute change of the magnitudes; `m^n = ||W^n||`)
- `ΔD_t = (1/k) Σ_n ( 1 − cos(W_t^n, W_0^n) )` (mean change of the directions)
- The paper analysed the query (and value) matrices at 3 intermediate checkpoints + the final checkpoint and plotted ΔD (x) vs. ΔM (y).
- Paper finding (VL-BART): LoRA shows a **positive** ΔD–ΔM correlation (0.83); full FT is **negative** (−0.62); DoRA is negative (−0.31), i.e. closer to FT.
- For LoRA/DoRA compute these quantities on the **merged** weight `W'`.

### 2.3 Paper numbers we compare against (LLaMA-7B, commonsense reasoning, average accuracy)
| rank | LoRA | DoRA |
|---|---|---|
| 4 | 39.5 | 61.9 |
| 8 | 40.7 | 77.9 |
| 16 | 70.9 | 77.5 |
| 32 | 74.7 | 78.4 |
| 64 | 65.8 | 72.1 |
Paper text: the gap widens for ranks below 8. Other averages: LLaMA-7B r=32: DoRA 78.4 vs LoRA 74.7; LLaMA3-8B: 85.2 vs 80.8.

### 2.4 Paper hyper-parameters (commonsense reasoning) — our starting point
- Target modules: **Q, K, V, Up, Down** → in Qwen2: `q_proj, k_proj, v_proj, up_proj, down_proj`.
- α = 2·r (r=16 → α=32, r=32 → α=64). We use **α = 2r for every rank**.
- dropout 0.05, AdamW, linear LR schedule, batch size 16, 100 warmup steps, 3 epochs.
- LR (DoRA, LLaMA-7B): 2e-4 (r=16), 1e-4 (r=32). DoRA uses LoRA's configuration and only changes the LR.
- Independent evidence: on GLUE with RoBERTa, DoRA (r=16) was only ≈ +0.4% over LoRA (r=16). So a small difference at our scale is plausible — design the experiments (seeds, low ranks) so that we can still say something meaningful.

## 3. Environment

- Local: macOS, VS Code, Python 3.11/3.12, virtual env in `.venv/` (activate: `source .venv/bin/activate`; Windows: `.venv\Scripts\activate`). Always run Python, pip and pytest **inside `.venv`**.
- Local use is for **development and smoke tests only** (CPU or Apple MPS, tiny subsets).
- Real experiments: **Google Colab, T4 GPU (16 GB)**, either via the Colab VS Code extension or the browser. The Colab runtime **cannot see local files**: it gets the code with `git clone` from my private GitHub repo. Results must be saved before the runtime ends (download / git push / Google Drive).
- Packages (`requirements.txt`): torch, transformers, datasets, peft, accelerate, scikit-learn, pandas, matplotlib, tqdm, ipykernel, pytest. Exact versions are frozen in `requirements-lock.txt` (`pip freeze`) and reported.
- Device selection: `cuda` → `mps` → `cpu`. Code must run on all three (no hard-coded `cuda`).
- On T4: use fp32 for the adapters and the optimizer; use `torch.autocast(dtype=torch.float16)` for speed only if results stay stable (T4 has no bf16). Full fine-tuning may need a small batch + gradient accumulation.

## 4. Repository layout

```
dora-project/
├── CLAUDE.md                 # this file
├── README.md                 # how to run everything
├── requirements.txt / requirements-lock.txt
├── configs/                  # optional: YAML/JSON experiment configs
├── src/
│   ├── data.py               # load + split + tokenize SST-2 / Emotion
│   ├── adapters.py           # LoRALinear, DoRALinear (from scratch)
│   ├── inject.py             # replace target nn.Linear modules, freeze the rest
│   ├── train.py              # ONE run from CLI arguments, appends a row to results CSV
│   ├── analysis.py           # ΔM / ΔD from saved checkpoints
│   ├── plots.py              # all figures for the report
│   └── utils.py              # seed, device, timing, memory, param counting
├── tests/
│   ├── test_adapters.py      # init equality, merge equality, PEFT equality
│   ├── test_data.py          # split sizes, label sets
│   ├── test_inject.py        # module replacement, trainable counts, whole-model PEFT equality (tiny Qwen2)
│   └── test_train.py         # run_id, checkpoints, end-to-end runs with a tiny Qwen2 + CSV / skip
├── notebooks/
│   ├── 00_check_setup.ipynb
│   └── 01_colab_runs.ipynb   # clone repo, install, run experiment blocks
├── results/                  # CSV files (committed to git)
├── figures/                  # PNG/PDF figures (committed)
└── checkpoints/              # adapter/magnitude weights for analysis (NOT in git)
```
`.gitignore`: `.venv/`, `checkpoints/`, `__pycache__/`, `.ipynb_checkpoints/`, `*.pth`, `*.safetensors`, `.DS_Store`, `.pytest_cache/`.

## 5. Data

| dataset | HF id | text column | classes | our splits |
|---|---|---|---|---|
| SST-2 | `stanfordnlp/sst2` | `sentence` | 2 (negative=0, positive=1) | train (67,349) → our **train** + **our validation** (stratified 5%, seed 42); official **validation (872) = our test** |
| Emotion | `dair-ai/emotion` | `text` | 6 (sadness, joy, love, anger, fear, surprise) | official train 16,000 / validation 2,000 / test 2,000 |

- ⚠️ The official SST-2 **test** labels are hidden (all `-1`). Never use that split.
- Model selection (LR, early stopping) uses **only the validation split**; the test split is evaluated once per run at the end.
- Optional for speed: a fixed SST-2 train subset (e.g. 10,000 examples, seed 42). If used, the same subset for every method; note it in the report.
- Tokenisation: Qwen tokenizer, `max_length = 64` (check the length distribution first; increase if many texts are truncated), dynamic padding per batch.
- Emotion is imbalanced → report **accuracy and macro-F1**. SST-2 → accuracy (+ macro-F1 for completeness).

## 6. Model and methods

- Main model: **`Qwen/Qwen2.5-0.5B`** (base model, not Instruct) loaded with `AutoModelForSequenceClassification` (`Qwen2ForSequenceClassification`): 24 layers, hidden size 896, 14 query heads, 2 KV heads, FFN 4864; classification head is `model.score` (Linear 896 → num_labels, no bias). The classifier uses the **last non-padding token**, so always set `model.config.pad_token_id = tokenizer.pad_token_id`.
- Methods (`--method`):
  - `head`: freeze everything except `score` (ch. 6 style baseline).
  - `lora`: our `LoRALinear` on q,k,v,up,down + trainable `score`.
  - `dora`: our `DoRALinear` on q,k,v,up,down + trainable `score`.
  - `full`: all parameters trainable (upper reference).
  - (`peft_lora`, `peft_dora`: same with PEFT `LoraConfig(..., use_dora=...)`, `modules_to_save=["score"]` — only for the correctness check and one sanity run.)
- In every method the classification head `score` is trainable and freshly initialised with **zeros** (decided 2026-12-30, see 12.7; originally: random with a fixed seed). Initial logits are 0 → first loss = ln(num_labels).
- GPT-2 small (optional, Section 9): GPT-2 uses `Conv1D` (weight shape `(in, out)`) — PEFT's DoRA supports only embedding, linear and Conv2d layers, so for GPT-2 we use only our own implementation (handle the transposed weight).

### 6.1 Required tests (`tests/test_adapters.py`, run with `pytest`)
1. LoRA and DoRA output == frozen layer output at init (B = 0), with and without bias.
2. Merged weight gives the same output as the adapter forward (after random non-zero B).
3. **PEFT equality:** copy the same `W0`, bias, `A`, `B`, `m` into PEFT's DoRA layer (`use_dora=True`) and ours → `torch.allclose(out_ours, out_peft, atol=1e-5)` for a random input; also for LoRA (`use_dora=False`). Do the same for gradients of `A`, `B`, `m` (with `detach_norm=True`).
4. Trainable-parameter counts: LoRA = r·(in+out) per adapted layer; DoRA = LoRA + out (magnitude) per layer.
5. `detach_norm=True` and `False` give the same forward output.

## 7. Training and logging (`src/train.py`)

CLI: `python -m src.train --dataset {sst2,emotion} --method {head,lora,dora,full,peft_lora,peft_dora} --rank R --alpha A --lr LR --seed S [--epochs E] [--batch_size 16] [--max_train N] [--detach_norm 1] [--save_ckpts 1] [--out results/main.csv]`

- AdamW (weight decay 0.0 for **all** methods, incl. `full` — decided 2026-12-24), linear schedule with warmup (`min(100, round(6% of all steps))`), batch size 16, dropout 0.05 on the adapter input, gradient clipping 1.0.
- Epochs: start with 1–3 (decide after the LR sweep and timing); same number for all methods of a block. **Decided 2026-12-31 (12.10): 1 epoch; SST-2 10k subset (seed 42), Emotion all 16,000.**
- Seeds: `0, 1, 2`. Set `random`, `numpy`, `torch` seeds; record them.
- Evaluate on validation each epoch; keep the epoch with the best validation accuracy; report that epoch's test score. Implementation (decided 2026-12-24): val **and** test are measured after every epoch (no weights stored); only the test score of the best-val epoch (first one on ties) is written to the CSV. Nothing is selected on test.
- If `--save_ckpts 1`: save adapter weights (A, B, m) and the merged q/v weights at 3 evenly spaced steps + the end → `checkpoints/{run_id}/step_{k}.pt`.
- **One CSV row per run** in `results/*.csv` with columns:
  `run_id, timestamp, dataset, method, rank, alpha, lr, seed, epochs, batch_size, max_train, detach_norm, trainable_params, total_params, trainable_pct, best_epoch, val_acc, val_f1, test_acc, test_f1, train_time_s, time_per_step_ms, peak_mem_mb, device, git_commit`
- Append, never overwrite; skip a run whose `run_id` already exists (so interrupted Colab sessions can resume).
- `run_id` is deterministic (decided 2026-12-24): `{dataset}_{method}_r{rank}_a{alpha}_lr{lr}_s{seed}_e{epochs}_n{max_train|all}_d{detach_norm}`, plus `_b…`, `_drop…`, `_wd…`, `_wu…`, `_len…`, `_steps…`, `_eval…` for settings that differ from their default. For `head` / `full`, rank and alpha are recorded as 0.

## 8. Experiment plan (in this order)

| # | block | settings | purpose |
|---|---|---|---|
| E0 | smoke test (local) | dora, r=4, 200 train examples, 20 steps | pipeline works, loss decreases, CSV written |
| E1 | correctness | `pytest`; 1 short run `dora` vs `peft_dora` with same seed | implementation verified |
| E2 | LR sweep | SST-2 (subset), lora & dora, r=8, lr ∈ {1e-4, 2e-4, 5e-4, 1e-3}, seed 0 | pick the best LR **per method** on validation |
| E3 | baselines | head & full, both datasets, 3 seeds (full: LR sweep {1e-5, 2e-5, 5e-5}; head: LR sweep {1e-3, 5e-3}, decided 2026-12-24) | lower / upper reference |
| E4 | **main rank sweep** | lora & dora, r ∈ {1, 2, 4, 8, 16}, α=2r, both datasets, 3 seeds | main table and figure |
| E5 | detach ablation | dora r=8, detach_norm ∈ {1, 0}, SST-2, 3 seeds | memory/time/accuracy cost of the trick |
| E6 | ΔM / ΔD analysis | checkpoints from full, lora r=8, dora r=8 (seed 0) | reproduce the paper's Figure-2-style plot |
| E7 (optional) | GPT-2 small | lora & dora, r ∈ {2, 8}, SST-2 | model-size effect |

Before E4, estimate the total GPU time from E2 timings and tell me; reduce (subset, epochs) if it does not fit into a few Colab sessions.

## 9. Analysis, figures, report

- Aggregate over seeds: mean ± std; for LoRA vs. DoRA per rank also report the per-seed differences (and a paired test only if meaningful — with 3 seeds be careful with claims).
- Figures (`src/plots.py`, saved in `figures/`): (1) test accuracy vs. rank (log₂ x-axis), LoRA vs. DoRA, with head/full as horizontal lines, one panel per dataset; (2) accuracy vs. trainable parameters; (3) ΔD vs. ΔM scatter per method with checkpoint order and the correlation value; (4) time/memory bar chart incl. the detach ablation.
- Report structure: Introduction → LoRA & DoRA (formulas) → Implementation & verification (PEFT test) → Experimental setup (data splits, hyper-parameters, versions, hardware) → Results (RQ1–RQ4) → Comparison with the paper's LLaMA results → Limitations (small model, classification instead of commonsense generation, few seeds, compute budget) → Conclusion.

## 10. Known pitfalls (check these)

- SST-2 test split has no labels (`-1`) → official validation is our test.
- Forgetting `model.config.pad_token_id` → wrong last-token pooling / errors with padding.
- PEFT DoRA does not support GPT-2 `Conv1D`.
- Wrong norm axis in DoRA (per output feature) → the PEFT test catches it.
- Magnitude `m` must be initialised from the **frozen** `W0` and be trainable; `W0` and bias frozen.
- Make the comparison fair: same data, steps, batch size, seeds, schedule and target modules for LoRA and DoRA; only LR tuned per method.
- Frozen model in `eval()` vs `train()` mode: dropout in the base model should follow the run's mode consistently.
- Colab disconnects: save CSV rows immediately after each run; resume via `run_id`.
- Do not tune anything on the test split.
- transformers 5.x loads the model in the checkpoint dtype (**bfloat16** for Qwen2.5) unless told otherwise → always pass `dtype=torch.float32` to `from_pretrained` (otherwise: dtype mismatch errors or silent bf16 training).
- datasets 5.x: `ds[split]["col"]` returns a `Column` object, not a list → wrap in `list(...)` before passing it to the tokenizer (inside `.map(batched=True)` the values are plain lists).

## 11. Milestones (tick when done)

- [x] Setup: venv, requirements, `00_check_setup.ipynb` runs (datasets + model + one forward pass)
- [x] `src/data.py` + `tests/test_data.py`
- [x] `src/adapters.py` (LoRALinear, DoRALinear) + `tests/test_adapters.py` all green, incl. PEFT equality
- [x] `src/inject.py` + parameter counts printed for each method
- [x] `src/train.py` + E0 smoke test locally
- [x] Repo on GitHub, `01_colab_runs.ipynb` works on a T4 (first T4 session 2026-12-30, see 12.10)
- [ ] E1, E2 done → chosen LRs written here: LoRA = **2e-4**, DoRA = **5e-4** (E2, 12.10), full = ____ (from E3), head = ____ (from E3)
- [ ] E3, E4, E5 done (CSV in `results/`)
- [ ] E6 analysis + all figures
- [ ] (optional) E7 GPT-2
- [ ] Report + presentation

## 12. Progress log (what has been done, with details)

Keep this section up to date after every milestone: what was built, decisions taken, verified facts, open questions. Numbers here come from actual runs on the local machine (macOS, Apple MPS / CPU).

### 12.1 Milestone 1 — Setup (done)
- Files: `requirements.txt` (added `pytest`, which was missing), `requirements-lock.txt` (`pip freeze`), `.gitignore` (+ `.DS_Store`, `.pytest_cache/`), folders `configs/ src/ tests/ notebooks/ results/ figures/ checkpoints/`, empty `src/__init__.py` and `tests/__init__.py` (so `python -m src.train` and `from src.data import ...` work), `.gitkeep` in `results/` and `figures/`.
- Versions (local `.venv`): Python 3.11.3, torch 2.15.0, transformers 5.27.1, datasets 5.2.0, peft 0.22.0, pytest 9.2.0. Local device: `mps`.
- `notebooks/00_check_setup.ipynb` runs end-to-end. Verified facts:
  - Split sizes match Section 5; SST-2 official test labels are all `-1` (1,821 rows).
  - Label counts — SST-2 train: 29,780 neg / 37,569 pos (55.8% pos); SST-2 official validation: 428 / 444. Emotion train: sadness 4,666, joy 5,362, love 1,304, anger 2,159, fear 1,937, surprise 572.
  - Majority-class baselines on our test splits: SST-2 444/872 = 50.9%; Emotion 695/2000 = 34.75% (always "joy").
  - Token lengths (Qwen tokenizer, no truncation): SST-2 train median 9 / p99 42 / max 63; SST-2 validation median 23 / max 59; Emotion train median 18 / p99 54 / max 81. Texts > 64 tokens: 0% (SST-2), 0.06% (Emotion) → **`max_length = 64` kept**.
  - SST-2 train contains short phrases, validation/test only full sentences (median 9 vs. 23 tokens) — known property of SST-2, mention in the report.
  - Tokenizer: pad token `<|endoftext|>` (id 151643), `padding_side = right`.
  - Model architecture as in Section 6; total params with a 2-class head: 494,034,560 (checked by hand: embeddings 136,134,656 + 24 × 14,912,384 + final norm 896 + score 1,792).
  - Target module shapes (weight = (out, in)): q_proj (896, 896) bias; k_proj (128, 896) bias; v_proj (128, 896) bias; up_proj (4864, 896) no bias; down_proj (896, 4864) no bias. k/v have 128 outputs because of GQA (2 KV heads × head_dim 64). Qwen's MLP also has `gate_proj`, which we do not adapt (paper targets Q, K, V, Up, Down).
  - Last-token pooling with right padding works: short sentence alone vs. in a padded batch → max |diff| 2.4e-5.

### 12.2 Milestone 2 — Data (done)
- `src/data.py`:
  - `DATASET_INFO`: HF id, config, text column, number of labels, label names per dataset.
  - `load_splits(name)` → `DatasetDict` with `train` / `validation` / `test`, columns exactly `text`, `label`. SST-2: official train split with `train_test_split(test_size=0.05, stratify_by_column="label", seed=42)` → **train 63,981 / validation 3,368**; official validation (872) = test. Positive ratio train 0.5578 vs. validation 0.5579. Emotion: config `"split"`, official 16,000 / 2,000 / 2,000.
  - `subsample(dataset, n, seed=42)`: fixed train subset, always seed 42 (independent of the run seed), so every method and seed sees the same examples.
  - `tokenize_splits(splits, tokenizer, max_length=64)`: truncation only, **no padding** (dynamic padding later).
  - `collate_batch(examples, pad_token_id)`: right-pads each batch to its longest sequence; returns `input_ids (batch, seq_len)`, `attention_mask (batch, seq_len)`, `labels (batch,)` (all `long`).
  - `build_dataloaders(name, tokenizer, batch_size, max_length, max_train, seed)` → `(loaders, num_labels)`. Only train is shuffled, with a `torch.Generator` seeded by the run seed (same seed → same batch order).
- `tests/test_data.py`: 12 tests (split sizes, columns, label sets incl. no `-1`, stratification, determinism of split and subset, truncation without padding, right padding of a hand-made batch, dataloader shapes, shuffle depends on seed) — all pass.
- **Open decision:** every SST-2 text ends with a trailing space (100% of train and test), so the last non-padding token is always the space token (id 220). Option: `.strip()` the texts in `load_splits`. Not applied yet — waiting for the user's decision.

### 12.3 Milestone 3 — Adapters (done)
- `src/adapters.py`:
  - `LoRALinear(base_layer, rank, alpha, dropout=0.0)`: wraps a pretrained `nn.Linear`, freezes its weight and bias. `lora_A (rank, in)` with `kaiming_uniform_(a=√5)` (same as nn.Linear and PEFT), `lora_B (out, rank)` zeros, `scaling = alpha / rank`. Forward: `base_layer(x) + s · dropout(x) @ Aᵀ @ Bᵀ`. Methods `lora_delta()` = `s·B@A` and `merged_weight()` = `W0 + s·B@A`.
  - `DoRALinear(base_layer, rank, alpha, dropout=0.0, detach_norm=True)`: subclass of `LoRALinear`, adds `magnitude (out,)` initialised as `||W0||_c = torch.linalg.norm(W0, dim=1)`. `weight_norm()` = row norms of `W0 + s·B@A`, `.detach()`ed if `detach_norm`. `merged_weight()` = `(m / norm)[:, None] · (W0 + s·B@A)`. Bias is never scaled by `m`.
  - **Dropout detail (decision: match PEFT):** reading PEFT 0.22's source (`peft/tuners/lora/variants.py`, `DoraLinearVariant.forward`; `dora.py`, `DoraLinearLayer.forward`) showed that, in training mode with dropout, PEFT computes `W0·x + bias + (scale − 1)·W0·drop(x) + scale · s·B·A·drop(x)`. Without dropout (eval, or p = 0) this equals `scale·(W0·x + s·B·A·x) + bias` from Section 2.1. Our `DoRALinear.forward` implements exactly PEFT's form (one extra matmul only when dropout is active).
  - PEFT also always detaches the norm (both `B@A` inside the norm and the norm itself) → our `detach_norm=True`. `detach_norm=False` (for the E5 ablation) lets the gradient flow through the norm into A and B; PEFT has no equivalent.
- `tests/test_adapters.py`: 20 tests, all pass (full suite incl. data: 32 passed):
  1. init equality for LoRA/DoRA, with/without bias; `m = ||W0||_c`, base frozen, `m` trainable;
  2. `F.linear(x, merged_weight(), bias)` == adapter forward after random B (and m); row norms of the merged DoRA weight == `m`;
  3. PEFT equality (PEFT `LoraConfig(target_modules=["lin"], use_dora=...)` on a 1-layer wrapper, same W0, bias, A, B, m copied in): outputs and gradients of A, B, m within `atol=1e-5`, in eval mode (with/without bias) **and in train mode with dropout 0.5** (same RNG seed before each forward → same dropout mask);
  4. trainable params LoRA = r·(in+out), DoRA = r·(in+out) + out, and equal to PEFT's counts;
  5. `detach_norm` True vs. False: same forward, same gradient for `m`, different gradient for `A`.
- Extra check on real Qwen2.5-0.5B layer-0 weights (fp32, r=8, α=16, random B): LoRA vs. PEFT max |diff| = 0 for q_proj, v_proj, down_proj; DoRA max |diff| = 2.1e-4 (q_proj, outputs up to 81.8 → relative ≈ 3e-6), 6.3e-7 (v_proj), 4.8e-7 (down_proj); gradients of B identical. Differences are float32 rounding from a different order of operations.

### 12.4 Milestone 4 — Injection and parameter counts (done)
- `src/utils.py`: `set_seed(seed)` (random, numpy, torch — `torch.manual_seed` also seeds CUDA/MPS), `get_device()` (cuda → mps → cpu), `count_parameters(model)` → `(trainable, total)` (tied tensors counted once). Timing/memory helpers will be added with `train.py`.
- `src/inject.py`:
  - `load_base_model(num_labels, seed)`: tokenizer + `AutoModelForSequenceClassification` with **`dtype=torch.float32`**, sets `model.config.pad_token_id`, then re-initialises `score.weight ~ N(0, 0.02)` (`config.initializer_range`, same distribution transformers uses) after `set_seed(seed)`. **Decision:** the head is seeded with the **run seed** → for a given seed all methods start from the same head; different seeds give different heads.
  - `inject_adapters(model, method, rank, alpha, dropout=0.05, detach_norm=True)`: first collects the names of all `nn.Linear` modules whose last name part is in `TARGET_MODULES = (q_proj, k_proj, v_proj, up_proj, down_proj)`, then replaces each with `LoRALinear` / `DoRALinear` via `setattr(parent, child, new_layer)`. Returns the replaced names (24 layers × 5 = 120 on Qwen2.5-0.5B). `o_proj` and `gate_proj` stay plain `nn.Linear`.
  - `prepare_model(model, method, rank, alpha, dropout, detach_norm)`: `full` → all trainable; `head` → only `score.weight`; `lora`/`dora` → freeze all, inject, unfreeze `score.weight`; `peft_lora`/`peft_dora` → `get_peft_model` with `LoraConfig(target_modules=TARGET_MODULES, use_dora=..., modules_to_save=["score"])`.
  - Order to keep in `train.py`: `load_base_model` (seeds + inits head) → `set_seed(seed)` → `prepare_model` (A initialisation uses the RNG). With this order LoRA and DoRA get the same A for the same seed.
  - `python -m src.inject --num_labels N --rank R` prints the table below.
- Parameter counts on Qwen2.5-0.5B (real model, α = 2r):

  | method | trainable (2 classes, r=8) | % of total | trainable (6 classes, r=8) |
  |---|---|---|---|
  | head | 1,792 | 0.0004% | 5,376 |
  | lora | 2,950,912 | 0.594% | 2,954,496 |
  | dora | 3,116,800 | 0.627% | 3,120,384 |
  | full | 494,034,560 | 100% | 494,038,144 |
  | peft_lora | 2,950,912 | 0.594% | 2,954,496 |
  | peft_dora | 3,116,800 | 0.627% | 3,120,384 |

  - Hand check (r=8): per layer A+B = q 8·(896+896) + k 8·(896+128) + v 8·(896+128) + up 8·(896+4864) + down 8·(4864+896) = 122,880; × 24 = 2,949,120; + head 1,792 = 2,950,912 ✓. DoRA magnitudes per layer = 896+128+128+4864+896 = 6,912; × 24 = 165,888 ✓.
  - Other ranks (2 classes): r=1: LoRA 370,432 / DoRA 536,320 (DoRA +45% params); r=16: LoRA 5,900,032 / DoRA 6,065,920 (+2.8%). The magnitude overhead is constant (165,888), so it matters most at low ranks → relevant for the "accuracy vs. trainable parameters" figure.
  - PEFT's `total` is larger by exactly the head size (1,792 / 5,376), because `modules_to_save` keeps the frozen original head plus a trainable copy. Trainable counts are identical to ours.
- `tests/test_inject.py` (tiny random Qwen2: 2 layers, hidden 64, 4 heads, 2 KV heads, FFN 128, 3 labels; no download): 14 tests, all pass — exactly the 5 target modules per layer replaced (o_proj, gate_proj, score untouched); trainable counts for all 6 methods equal the formula; base weights and embeddings frozen, only `lora_A/lora_B/magnitude/score.weight` trainable; adapter dropout 0.05; whole-model logits unchanged at init (lora, dora); **whole-model PEFT equality**: same A, B, m copied into PEFT → same logits and same gradients of every A and B for the HF cross-entropy loss (lora and dora).
- Full test suite: **46 passed** (data 12, adapters 20, inject 14).

### 12.5 Milestone 5 — Training script and E0 smoke test (done)
- **Decisions taken (user: "use your proposals", 2026-12-24):** `.strip()` all texts; head LR sweep {1e-3, 5e-3} in E3; weight decay 0.0 for all methods; best-epoch rule and deterministic `run_id` as written in Section 7.
- **Git:** repository initialised (`main`). First commit `13e0312` = milestones 1–4 (reviewed). Milestone 5 is **not committed yet** (waiting for review). Note: the user's global git config has an `nbstripout` filter pointing to a missing Python (`~/anaconda3/envs/myenv/bin/python3.10`) → git prints an error, the notebook is committed with its outputs. Not changed (global user setting).
- `src/data.py` changes: `load_splits` strips leading/trailing whitespace of every text (`strip_text`), so the last SST-2 token is no longer always the space token 220; `build_dataloaders(..., max_eval=None)` takes a fixed subset (seed 42) of validation and test — **smoke tests only**. `tests/test_data.py`: +1 test (all texts stripped), dataloader test checks `max_eval`.
- `src/utils.py` additions: `synchronize(device)` (CUDA/MPS work is asynchronous; timers need a sync), `reset_peak_memory` / `peak_memory_mb` (CUDA only; `None` → empty CSV cell on MPS/CPU), `git_commit()` (short hash + `-dirty` if tracked files have uncommitted changes).
- `src/train.py`:
  - CLI as in Section 7, plus extra arguments with CLAUDE.md defaults: `--dropout 0.05`, `--weight_decay 0.0`, `--warmup_steps 100`, `--max_length 64`, `--model_name`, `--ckpt_dir checkpoints`, and smoke-test-only `--max_steps`, `--max_eval`. `--alpha` defaults to 2·rank.
  - Order: `run_exists` check → `load_base_model(num_labels, seed)` → `set_seed(seed)` → `prepare_model` → `.to(device)` → `build_dataloaders` → AdamW over trainable params + `get_linear_schedule_with_warmup` → explicit loop (forward → `F.cross_entropy` → `backward` → `clip_grad_norm_(1.0)` → `optimizer.step` → `scheduler.step` → `zero_grad`) → after every epoch `evaluate` on val and test (accuracy + macro-F1 via scikit-learn) → one CSV row appended.
  - `train_time_s` excludes evaluation and checkpoint saving (clock paused, with `synchronize`); `time_per_step_ms = train_time / steps`. `device` column includes the GPU name on CUDA (e.g. `cuda (Tesla T4)`).
  - `--save_ckpts 1`: at `checkpoint_steps(total)` = steps at 1/4, 2/4, 3/4 + last → `checkpoints/{run_id}/step_{k}.pt` with `lora_A`, `lora_B`, (`magnitude`) of every adapter and `merged_weight` of every `q_proj` / `v_proj`; for `full` only the q/v weights. W0 (step 0) is not saved — reload it from the pretrained model.
- `tests/test_train.py`: 9 tests, all pass — run_id determinism and suffixes, rank/alpha = 0 for head/full, checkpoint steps, and end-to-end runs with a tiny Qwen2 (hidden 32, 2 layers) saved with `save_pretrained` + the real tokenizer (vocab = `len(tokenizer)`), real SST-2 data, 4 steps: one CSV row with exactly `CSV_COLUMNS`, rerun skipped (still one row), DoRA/full checkpoint files and keys, `head` / `lora` / `peft_dora` runs complete.
- Full test suite: **56 passed** (data 13, adapters 20, inject 14, train 9).
- **E0 smoke test** (real Qwen2.5-0.5B, MPS): `python -m src.train --dataset sst2 --method dora --rank 4 --lr 2e-4 --seed 0 --epochs 2 --max_train 200 --max_steps 20 --max_eval 200 --out results/smoke.csv`
  - trainable 1,642,240 / 495,675,008; 20 steps (13 + 7), warmup 1 step.
  - loss: step 1 → 6.43, step 5 → 3.13, step 8 → 1.60, step 13 → 1.16, steps 14–20 between 0.93 and 2.83 (noisy, batch 16) → **loss decreases** ✓; CSV row written ✓; pipeline works ✓.
  - val_acc 0.55 → 0.56 (200 examples), test_acc 0.43 — meaningless after 20 steps on 200 examples, as expected.
  - Speed on MPS: 25.4 s for 20 steps → **1,268 ms/step** (fp32, batch 16, r=4). Whole command ≈ 63 s incl. loading and evaluation. T4 timing still to be measured (E2).
- **Finding: very large initial loss.** Binary cross-entropy at chance is ln 2 ≈ 0.69, but the first loss is 6.4 (8.6 on 4 hand-written sentences). Cause: the last-token hidden state of Qwen2.5-0.5B (after the final norm) has norm ≈ 220–335 with single dimensions up to ≈ 209 ("massive activations"), so a head drawn from N(0, 0.02) already gives logits around ±10 (e.g. [−11.1, 1.2]) and every example is confidently assigned to one class. Gradient clipping limits the damage, but early steps are spent undoing the random head. Proposal (NOT applied, design decision for the user): initialise `score.weight` with zeros → initial logits 0, loss exactly ln(num_labels), same start for every seed and method (the seed still changes A and the batch order). Alternative: a much smaller std.

### 12.6 GitHub
- User created the GitHub repo and pushed: remote `origin` = `https://github.com/gunesaltiner/dora-project.git`, branch `main`. Commits: `13e0312` (milestones 1–4), `977a2f7` (milestone 5, committed by the user as-is, i.e. still with the random head).

### 12.7 Fixes after milestone 5 (2026-12-30, before the first Colab run)
- **Head initialisation → zeros** (user: "if there is a problem, fix it"). `load_base_model` now does `nn.init.zeros_(model.score.weight)` instead of `normal_(std=0.02)`. Reason: finding in 12.5 (last hidden state norm ≈ 300 → random head gives logits ≈ ±10, first loss ≈ 6.4). The seed still controls A and the batch order, so the 3 seeds remain meaningful. With a zero head, the first step gives no gradient to the body (gradient into the hidden state = scoreᵀ · dL/dlogits = 0) — only the head moves; from step 2 on everything trains. `tests/test_inject.py` is unaffected (its tiny model is built directly with a random head, so the whole-model PEFT test still has non-zero gradients).
  - E0 re-run with the zero head (same command as 12.5, output written outside `results/`): loss step 1 → **0.6931** (= ln 2), step 6 → 0.53, step 13 → 0.57, step 20 → 0.46; val_acc 0.71 (epoch 1) / 0.665 (epoch 2); test_acc **0.70** (200 examples). Old random head: first loss 6.43, val 0.56, test 0.43.
- **Commit `b35bcf5`** = these fixes. Then (user's request) the old random-head row was removed from `results/smoke.csv` and E0 was re-run into it with the committed code: row `sst2_dora_r4_a8_lr0.0002_s0_e2_n200_d1_steps20_eval200`, best epoch 1, val_acc 0.71, test_acc 0.70, test_f1 0.686, 24.3 s / 20 steps = 1,217 ms/step on MPS, `git_commit = b35bcf5` (clean). Identical numbers to the earlier re-run → same seed gives the same result on MPS.
- The repository on GitHub is now **public** (user, 2026-12-30) → Colab can `git clone` without a token.
- **`git_commit()` "-dirty" check limited to `src/`.** Before, any change of a tracked file counted — but `results/*.csv` are tracked and change after every run, so on Colab every run after the first would have been marked `-dirty`.
- **Tests:** `test_train.py` +2 (`test_zero_head_gives_chance_loss` for 2 and 6 labels: head all zeros, logits 0, loss = ln(num_labels)). The tiny test checkpoint is now saved as `Qwen2ForCausalLM` (like the real Qwen checkpoint, which has no `score`); before, a saved 2-label head made loading with 6 labels fail with a size mismatch. Full suite: **58 passed**.
- **`README.md`** added (setup, tests, one run, smoke test, layout).

### 12.8 Pushed to GitHub
- `b35bcf5` and `3bf3bd7` pushed by the user (2026-12-30); `origin/main` = local `main`.

### 12.9 Milestone 6 — Colab notebook (written, waiting for the first T4 run)
- `notebooks/01_colab_runs.ipynb` (24 cells, `accelerator: GPU`, `gpuType: T4` in the metadata). Generated from a script; all code cells checked for Python syntax, and every command line in it parsed with `src.train.parse_args` (run ids below).
- Cells in order:
  1. `!nvidia-smi`.
  2. Mount Google Drive; `DRIVE_DIR = /content/drive/MyDrive/dora-project`, `RESULTS_DIR = DRIVE_DIR/results`, `CKPT_DIR = DRIVE_DIR/checkpoints` → results and checkpoints survive the end of the runtime.
  3. `git clone https://github.com/gunesaltiner/dora-project.git /content/dora-project` the first time, `git pull` afterwards; `%cd` into it; print the commit. → **always push local changes before using Colab.**
  4. `pip install transformers==5.27.1 datasets==5.2.0 peft==0.22.0 accelerate==1.16.0` (lock versions; Colab's own CUDA torch is kept, scikit-learn/pandas/matplotlib/tqdm/pytest are preinstalled). Prints python, torch, CUDA, GPU name, transformers, datasets, peft, scikit-learn and saves them to `DRIVE_DIR/colab_versions.txt` for the report; asserts that a GPU is available.
  5. `python -m pytest tests/ -q` on the GPU runtime.
  6. Helpers: `run_block(arg_list, csv_name, save_ckpts=False)` runs `python -m src.train <args> --out RESULTS_DIR/csv_name --ckpt_dir CKPT_DIR` for each entry with `get_ipython().system` (output streamed into the cell); `show(csv_name)` displays the main CSV columns with pandas. After a disconnect: run cells 1–4 (+ helpers) again and re-run the experiment cell — finished `run_id`s are skipped.
  7. **E0 on T4** → `smoke.csv` (on Drive): (a) the local smoke command (`sst2_dora_r4_a8_lr0.0002_s0_e2_n200_d1_steps20_eval200`); (b) `sst2_dora_r8_a16_lr0.0002_s0_e1_n10000_d1_steps30_eval200` and (c) `sst2_full_r0_a0_lr2e-05_s0_e1_n10000_d1_steps30_eval200` → realistic ms/step and peak memory for adapters and for full fine-tuning (does full FT fit into 16 GB in fp32 with batch 16?).
  8. **E1** → `e1_correctness.csv`: `sst2_dora_r8_a16_lr0.0002_s0_e1_n2000_d1` vs. `sst2_peft_dora_r8_a16_lr0.0002_s0_e1_n2000_d1`.
  9. **E2** → `e2_lr_sweep.csv`: lora and dora, r=8, lr ∈ {1e-4, 2e-4, 5e-4, 1e-3}, seed 0, 10k SST-2 subset, `E2_EPOCHS = 1` (8 runs, e.g. `sst2_lora_r8_a16_lr0.0001_s0_e1_n10000_d1`); a cell prints the table and the best LR per method by **validation** accuracy.
  10. Placeholder for E3–E5 (added after the GPU-time estimate and the epochs decision).
  11. Zip `RESULTS_DIR` and download it (to copy the CSVs into the local `results/` and commit them).
- Choices made here (can be changed): E1 uses a 2,000-example subset and 1 epoch (correctness check, not a benchmark); E2 uses 1 epoch to keep the sweep short — the final number of epochs is decided after E2 together with the time estimate; full FT in the E0 timing uses lr 2e-5 (middle of the E3 sweep).

### 12.10 First T4 session — E0, E1, E2 (2026-12-30, commit `daa0672`, clean)
- CSVs downloaded from Drive into `results/`: `smoke.csv` (now the 3 T4 rows; the earlier local MPS row from 12.7 is kept in `results/smoke_mps.csv`, because both runs have the same `run_id`), `e1_correctness.csv`, `e2_lr_sweep.csv`, `colab_versions.txt`.
- Colab versions: Python 3.13.18, torch 2.14.1+cu130, CUDA 13.0, Tesla T4, transformers 5.27.1, datasets 5.2.0, peft 0.22.0, scikit-learn 1.6.1 (local: Python 3.11.3, torch 2.15.0, scikit-learn 1.9.1).
- `pytest` on the T4 runtime: run in cell 5 (user reported no failure).
- **E0 on T4** (`smoke.csv`, 20–30 steps each):

  | run | ms/step | peak mem (MB) |
  |---|---|---|
  | dora r4, 200 ex. (local smoke command) | 537 | 5,433 |
  | dora r8, 10k subset, 30 steps | 532 | 5,727 |
  | full, lr 2e-5, 10k subset, 30 steps | 595 | 9,480 |

  → **full fine-tuning fits on the T4 in fp32 with batch 16** (9.5 of 16 GB) → no gradient accumulation and no fp16 needed. The smoke command on T4 gives val 0.71 (same as MPS) and test 0.685 (MPS: 0.70): GPU vs. MPS floating-point differences.
- **E1** (`e1_correctness.csv`, r=8, lr 2e-4, 2,000 examples, 1 epoch, seed 0):

  | method | val_acc | test_acc | ms/step | peak mem (MB) |
  |---|---|---|---|---|
  | dora (ours) | 0.9041 | 0.906 | 554.8 | 5,905 |
  | peft_dora | 0.9008 | 0.906 | 592.2 | 5,930 |

  - Same trainable count (3,116,800). Not bit-identical: PEFT builds `lora_A` / `lora_B` as `nn.Linear` (`peft/tuners/lora/layer.py` l. 267–268), which draws default random weights first and then re-initialises A with `kaiming_uniform_` → PEFT consumes the RNG differently, so with the same seed the two runs start from **different A matrices** and follow different trajectories. Exact numerical equality (same weights → same outputs and gradients) is shown by the unit tests (12.3, 12.4); E1 shows that the two implementations behave the same end-to-end (val diff 0.0033 ≈ 11 of 3,368 examples, identical test accuracy).
  - Our DoRA is ≈ 6% faster per step than PEFT's, with the same memory.
- **E2** (`e2_lr_sweep.csv`, SST-2 10k subset, r=8, α=16, 1 epoch = 625 steps, warmup 38, seed 0):

  | lr | LoRA val_acc | DoRA val_acc |
  |---|---|---|
  | 1e-4 | 0.9249 | 0.9240 |
  | 2e-4 | **0.9314** | 0.9302 |
  | 5e-4 | 0.9183 | **0.9314** |
  | 1e-3 | 0.5704 (diverged) | 0.9112 |

  - Chosen by validation accuracy only (rule of Section 8): **LoRA 2e-4, DoRA 5e-4**. DoRA's 5e-4 vs. 2e-4 differ by 0.0012 (≈ 4 validation examples) — within single-seed noise; we follow the rule and note this in the report. The paper used 2e-4 for DoRA r=16 on LLaMA-7B.
  - Observation (single seed, do not over-claim): at lr 1e-3 LoRA collapses to near chance (val 0.57) while DoRA still reaches 0.91 → DoRA seems more robust to a large LR. Worth a sentence in the report.
  - Cost (RQ4, r=8, SST-2 batches): LoRA **314 ms/step, 4,739 MB**; DoRA **525 ms/step (+67%), 5,994 MB (+26%)**; full 595 ms/step, 9,480 MB.
- **GPU-time estimate for E3–E5** (script in the session scratchpad; inputs: measured ms/step above, ≈ 70–80 s per run for loading + evaluation (from the CSV timestamps), Emotion batches have 1.36× more padded tokens than SST-2 10k batches (705 vs. 519 per batch, measured locally) → assumed 1.36× slower; guesses: head ≈ 110 ms/step, DoRA without detach ≈ 1.25× DoRA). Run counts: E3 = per dataset full 3 (LR sweep, seed 0) + 2 (seeds 1, 2 at the best LR), head 2 + 2 → 18 runs; E4 = 60 runs; E5 = 3 runs with `detach_norm 0` (the `detach_norm 1` runs are reused from E4).

  | option | E3 | E4 | E5 | total |
  |---|---|---|---|---|
  | A: SST-2 10k, Emotion 16k (all), 1 epoch | 2.3 h | 8.2 h | 0.4 h | **10.9 h** |
  | B: same, 2 epochs | 4.4 h | 15.9 h | 0.8 h | 21.1 h |
  | C: SST-2 10k, Emotion 10k, 2 epochs | 3.4 h | 12.4 h | 0.8 h | 16.6 h |
  | D: SST-2 10k, Emotion 16k, 3 epochs (paper) | 6.5 h | 23.7 h | 1.2 h | 31.3 h |
  | E: SST-2 all (64k), Emotion 16k, 1 epoch | 5.5 h | 20.0 h | 2.2 h | 27.7 h |

  - **Decision (2026-12-31, user: "do what fits a course project and its presentation"): option A.** Reasons: the LRs were chosen with 1 epoch, so 1 epoch keeps E2 and E4 consistent; 1 epoch already reaches 92–93% on SST-2; ≈ 11 h fits into about three Colab sessions. Drawback: with 1 epoch there is no best-epoch selection (validation is still used for the LR). Fallback if time is left: option C.

### 12.11 E3–E5 cells added to `01_colab_runs.ipynb` (2026-12-31, now 34 cells)
- Settings cell: `EPOCHS = 1`, `DATA = {"sst2": "--max_train 10000", "emotion": ""}` (Emotion: all 16,000), `LR = {"lora": "2e-4", "dora": "5e-4"}`, `SEEDS = (0, 1, 2)`.
- **E3a** → `e3_baselines.csv`: full lr ∈ {1e-5, 2e-5, 5e-5} and head lr ∈ {1e-3, 5e-3}, seed 0, both datasets (10 runs). **E3b**: reads the seed-0 rows, picks the best LR per (dataset, method) by **validation** accuracy, runs seeds 1 and 2 (8 runs).
- **E4** → `e4_rank_sweep.csv`: lora / dora × r ∈ {1, 2, 4, 8, 16} × both datasets × 3 seeds (60 runs), looped **seed by seed** (complete rank curves after each seed). A cell prints mean / std / count of test accuracy per (dataset, rank, method).
- **E5** → `e5_detach.csv`: dora r=8, SST-2, `--detach_norm 0`, 3 seeds; compared with the `detach_norm 1` rows of E4 (same settings) on test accuracy, ms/step and peak memory.
- **Checkpoints for E6** (`--save_ckpts 1`, on Drive): SST-2 seed 0 — `full` at all three sweep LRs (best LR unknown beforehand) and `lora` / `dora` r=8 in E4.
- Note: the E2 rows `sst2_lora_r8_a16_lr0.0002_s0_…` / `sst2_dora_r8_a16_lr0.0005_s0_…` have the same `run_id`s as two E4 runs but live in another CSV → they are re-run in E4 (needed anyway for the checkpoints).
- Checked: all code cells parse; every generated command passes `src.train.parse_args`, all `run_id`s unique.

### 12.12 Open items
- **User:** push, then in Colab run cells 1–4 + helpers + settings, then E3a, E3b, E4, E5 (any order, several sessions; finished runs are skipped). Bring back `e3_baselines.csv`, `e4_rank_sweep.csv`, `e5_detach.csv`. Then: full / head LRs into milestone 7, and E6 (`src/analysis.py`) + figures (`src/plots.py`).
- Meanwhile (local, no GPU needed): `src/analysis.py` and `src/plots.py` can be written and tested on the E0–E2 CSVs and on checkpoints from a tiny local run.
- Global git config: the `nbstripout` filter points to a missing Python (`~/anaconda3/envs/myenv/bin/python3.10`) → harmless error message on every git command; user's own setting.
