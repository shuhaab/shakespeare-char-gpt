# Small GPT (character-level, Tiny Shakespeare)

A decoder-only Transformer built from scratch in PyTorch. It trains on Tiny Shakespeare one character
at a time and generates Shakespeare-like text.

- `bigram.py`: the baseline (data, tokenizer, batching, a bigram model). Val loss ≈ 2.5.
- `gpt.py`: the full model: token + position embeddings, causal self-attention heads,
  multi-head attention, ReLU feed-forward, pre-norm residual Blocks, final LayerNorm.
  Two presets: `small` (~0.8M params, runs on a Mac) and `full` (~10.8M params, CUDA GPU).
- `tests/`: data, bigram, attention (causality) and GPT tests (shapes, param count, overfit one batch, checkpoint resume).

Results on an Apple M3 (MPS): bigram val loss 2.486; small GPT (816,705 params) train 1.433 / val 1.630
after 3000 iters, ~9 min. `logs/small.log` holds two runs of the small config (the original and a verification re-run).
Full checks: [QA_REPORT.md](QA_REPORT.md). Build status: [PROGRESS.md](PROGRESS.md).

## Key decisions

Every decision (stack, hyperparameters, norm placement, checkpointing, what's out of scope) is in
[plan.md](plan.md). In short: PyTorch only, character-level vocab of 65, 90/10 split, seed 1337,
AdamW, separate `Head` modules, pre-norm, ReLU, no LR schedule / clipping / compile.

## Set up

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install torch pytest
```
```bash
curl -L -o input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

## Test

```bash
pytest -q
```

## Train

```bash
python bigram.py
```
```bash
mkdir -p logs && nohup python gpt.py --config small >> logs/small.log 2>&1 &
```

A checkpoint is written to `ckpt/<config>.pt` at every eval. If a run stops early, continue it:

```bash
nohup python gpt.py --config small --resume >> logs/small.log 2>&1 &
```

`--config full` needs a CUDA GPU (target val loss ≈ 1.48); it was not run here.

## Generate

After training, generate new text any time (different every run):

```bash
.venv/bin/python generate.py
```
```bash
.venv/bin/python generate.py "JULIET:" 1000
```

The first argument is the starting text (default `ROMEO:`), the second the number of characters
(default 500). Training also writes a 10,000-character sample to `samples/<config>.txt`.
