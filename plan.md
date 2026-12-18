# Plan: build a character-level GPT from scratch (Tiny Shakespeare)

The full spec: every decision, hyperparameter, build step and check.

## Goal

Build a decoder-only Transformer language model in PyTorch, step by step. Train it on Tiny Shakespeare at the
character level and generate Shakespeare-like text.

**Done when:**
- `python gpt.py --config small` trains on this Mac and reaches val loss **< 2.0**.
- `python gpt.py --config full` is the 10.8M-parameter model, aiming for val loss **≈ 1.48** on a CUDA GPU.
- `pytest` passes in full.
- A 500-character sample is printed and 10,000 characters are written to `samples/<config>.txt`.

## Decisions (already made: don't reopen them without a reason)

| Topic | Decision | Why |
|---|---|---|
| Language | Python 3.11+ | Supported by current PyTorch |
| Framework | PyTorch (`torch`) only, plus `pytest` for tests | No other dependencies are needed |
| Environment | `python3 -m venv .venv` plus `pip install torch pytest` | Simplest. No uv/poetry |
| Format | Plain scripts, not a notebook | Easier to test and diff |
| Files | `bigram.py` (milestone 1, kept as a baseline) and `gpt.py` (the final model). `tests/` holds the tests | Keeps the baseline separate from the final model |
| Structure of `gpt.py` | One file: config, data, model classes, training loop under `if __name__ == "__main__":` | The tests import the classes/functions without starting training |
| Dataset | Tiny Shakespeare from `https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt`, saved as `input.txt` | Small, single-file dataset that trains quickly |
| Download | Done once by hand (`curl -o input.txt <url>`), not inside the script. Check that it's ~1,115,394 chars with 65 unique chars | Keeps the network out of the training script |
| Tokenizer | Character-level: sorted set of chars, `stoi`/`itos` dicts, `encode`/`decode` | Simplest. Vocab = 65 |
| Split | First 90% train, last 10% val | Simple held-out split |
| Device | Auto-pick `cuda` → `mps` → `cpu` | This machine is a Mac, so MPS (Apple GPU) is the likely device |
| Seed | `torch.manual_seed(1337)` | Gives reproducible runs |
| Optimizer | `torch.optim.AdamW` | Standard for Transformers |
| Config choice | `--config small|full` (argparse, one flag), defined as two dicts at the top of `gpt.py` | The full config is too heavy for a Mac |
| Attention style | Separate `Head` modules plus `MultiHeadAttention` that concatenates them, **not** a batched 4D version | Easier to read. The math is identical |
| Norm placement | Pre-norm: `x = x + sa(ln1(x))`, `x = x + ffwd(ln2(x))`, plus a final `ln_f` before `lm_head` | Modern practice (departs from the paper) |
| Nonlinearity | ReLU in the FFN (not GELU) | As in the paper. No pretrained weights to match |
| FFN width | 4 × `n_embd`, then a projection back to `n_embd` | From the paper |
| Biases | `bias=False` on the key/query/value linears. Default biases elsewhere | Common practice for attention projections |
| Weight init | PyTorch defaults (no custom init) | Good enough at this size |
| Checkpointing | At every eval, save `ckpt/<config>.pt` (model + optimizer state + iter). `--resume` continues from it. Nothing else (no best-model tracking, no weight loading for other uses) | Training on a Mac is slow; an interrupted run must resume, not restart |
| LR schedule, grad clipping, `torch.compile`, mixed precision, multi-GPU | **Out of scope** | Not needed for this build |
| Tokenizer upgrade (BPE/tiktoken), fine-tuning, RLHF | **Out of scope** | Not needed for a character-level model |

### Hyperparameter presets

| | `small` (Mac / CPU / MPS) | `full` (CUDA GPU) |
|---|---|---|
| batch_size | 32 | 64 |
| block_size | 64 | 256 |
| max_iters | 3000 | 5000 |
| eval_interval | 300 | 500 |
| eval_iters | 100 | 200 |
| learning_rate | 1e-3 | 3e-4 |
| n_embd | 128 | 384 |
| n_head | 4 (head_size 32) | 6 (head_size 64) |
| n_layer | 4 | 6 |
| dropout | 0.0 | 0.2 |
| Expected val loss | < 2.0 (~1.9) | ≈ 1.48 |
| Params | ~0.8M | ~10.8M |

`n_embd` must divide evenly by `n_head`. Assert this at startup.

## Build steps

Do each step, run its check, then review the diff before
starting the next. Don't move on while the check or `pytest` is failing.

### Step 0: setup
- Create the venv, install `torch pytest`, download `input.txt`.
- **Check:** `python -c "t=open('input.txt').read(); print(len(t), len(set(t)))"` → `1115394 65`.

### Step 1: data, tokenizer, batching (inside `bigram.py`)
- Read text, build the vocab, `encode`/`decode`, `data = torch.tensor(encode(text), dtype=torch.long)`, 90/10 split.
- `get_batch(split)` → `x, y` of shape `(B, T)`, with `y` offset by one. Move both to `device`.
- **Tests first** (`tests/test_data.py`):
  - `decode(encode(s)) == s` for a sample string.
  - `get_batch` shapes are `(batch_size, block_size)` and `y[:, :-1] == x[:, 1:]`.

### Step 2: bigram baseline (`bigram.py`)
- `BigramLanguageModel`: `nn.Embedding(vocab_size, vocab_size)` gives the logits.
- `forward(idx, targets=None)` → `(logits, loss)`. When targets are given, reshape the logits to `(B*T, C)` and the targets to `(B*T)` for `F.cross_entropy`. When they aren't, loss is `None`.
- `generate(idx, max_new_tokens)`: loop → forward → `logits[:, -1, :]` → softmax → `torch.multinomial(num_samples=1)` → concatenate on dim 1.
- `estimate_loss()` with `@torch.no_grad()`, `model.eval()`/`model.train()`, averaged over `eval_iters` for both splits.
- Training loop with AdamW (lr 1e-2, 3000 iters). Start generating from `torch.zeros((1,1), dtype=torch.long)` (newline).
- **Tests first** (`tests/test_bigram.py`):
  - Initial loss is close to `-ln(1/65) ≈ 4.17` (allow 4.0–5.0).
  - `generate` returns shape `(1, 1 + max_new_tokens)`.
- **Check:** training prints val loss ≈ **2.5** and the sample looks like gibberish with word-like shapes.

### Step 3: `gpt.py` skeleton
- Copy `bigram.py` to `gpt.py`. Add the `--config` presets, device auto-pick, the `n_embd % n_head` assert, the token embedding `(vocab, n_embd)`, the position embedding `(block_size, n_embd)`, and `lm_head = nn.Linear(n_embd, vocab)`.
- `x = tok_emb + pos_emb(torch.arange(T, device=device))`.
- In `generate`, crop to `idx[:, -block_size:]` before the forward pass.
- **Test:** `generate` from a context longer than `block_size` doesn't crash.

### Step 4: self-attention head
- `Head(head_size)`: key/query/value linears (`bias=False`), `register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))`.
- `wei = q @ k.transpose(-2,-1) * k.shape[-1]**-0.5` → `masked_fill(tril[:T,:T]==0, -inf)` → softmax → dropout → `wei @ v`.
- **Tests first** (`tests/test_attention.py`), the most important one:
  - **Causality:** take one input, change only the tokens after position `t`, run a forward pass in eval mode. Logits at positions `≤ t` must be unchanged (`torch.allclose`).
  - Output shape is `(B, T, head_size)`.

### Step 5: multi-head attention + feed-forward + Block
- `MultiHeadAttention(n_head, head_size)`: concatenate the heads on the last dim → `proj = nn.Linear(n_embd, n_embd)` → dropout.
- `FeedForward(n_embd)`: `Linear(n_embd, 4*n_embd) → ReLU → Linear(4*n_embd, n_embd) → Dropout`.
- `Block`: pre-norm residual (see Decisions).
- The model is `nn.Sequential(*[Block(...) for _ in range(n_layer)])` → `ln_f` → `lm_head`.
- **Tests:**
  - The causality test from Step 4 now runs on the full model.
  - Parameter count for `full` is about 10.8M (allow ±0.2M).
  - **Overfit one batch:** with the small config, train 200 steps on one fixed batch. Loss must fall below 1.0. This proves gradients flow through the residuals.

### Step 6: train and sample
- At every eval: write `ckpt/<config>.pt` atomically (save to `.tmp`, then `os.replace`) with `model`, `optimizer` state dicts and `iter`. `--resume` loads it and continues from `iter + 1`; without the file it fails with a clear message.
- Run training in the background with output appended to `logs/<config>.log`: `nohup python gpt.py --config small >> logs/small.log 2>&1 &`.
- **Test:** train 20 iters with a checkpoint at 10, resume, and check that the iter counter continues from 11 and the loss is finite.
- At the end, print the parameter count, a 500-char sample, and write 10,000 chars to `samples/<config>.txt`.
- **Check (small):** `python gpt.py --config small` → val loss < 2.0, with output that has Shakespeare-like structure (speaker names, line breaks).
- **Check (full, GPU only):** val loss ≈ 1.48 and train loss a bit below val. If you have no GPU, record this as not verified.

## Expected loss milestones (approximate, for sanity checks)

| Stage | Val loss |
|---|---|
| Random init | ~4.17 (ln 65) |
| Bigram | ~2.5 |
| + single head | ~2.4 |
| + multi-head | ~2.28 |
| + feed-forward | ~2.24 |
| + residuals + 4× FFN | ~2.08 |
| + LayerNorm | ~2.06 |
| Scaled up + dropout (full) | ~1.48 |

The steps above add pieces in bigger chunks than this table. If something regresses, add
components one at a time to find which one.

## Known pitfalls

- `F.cross_entropy` wants the class dimension second → reshape to `(B*T, C)`.
- Forgetting to crop the context in `generate` → position embedding index error once `T > block_size`.
- Creating tensors with no `device=` (the `arange`, the generate context) → device mismatch on MPS/CUDA.
- Missing the `1/sqrt(head_size)` scale → softmax too peaky at init, slower training.
- A learning rate that's too high once attention is in (1e-2 works for the bigram, not for the GPT).
- `masked_fill` must use `tril[:T, :T]`, not the full buffer, when `T < block_size`.
- MPS: if an op isn't supported, set `PYTORCH_ENABLE_MPS_FALLBACK=1` instead of dropping to CPU entirely.

## Final layout

```
.
├── input.txt          # downloaded, not committed if this becomes a repo
├── bigram.py
├── gpt.py
├── PROGRESS.md        # step-by-step status, used to resume after an interruption
├── ckpt/              # training checkpoints
├── logs/              # training logs
├── samples/
│   └── small.txt
└── tests/
    ├── test_data.py
    ├── test_bigram.py
    ├── test_attention.py
    └── test_gpt.py
```

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install torch pytest
```
```bash
curl -L -o input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```
```bash
pytest -q
```
```bash
python gpt.py --config small
```

## Reference

- Paper: Vaswani et al., "Attention Is All You Need" (2017).
