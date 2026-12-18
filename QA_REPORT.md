# QA report

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Full pytest suite | passed | `.venv/bin/python -m pytest -q` -> `13 passed, 1 warning in 8.25s` (warning: NumPy not installed, harmless) |
| 2 | Second run `gpt.py --config small` (PID 32926, MPS) | passed | final train 1.4334, val 1.6304 (< 2.0); 816,705 params; first run: 1.4352 / 1.6341 |
| 3 | samples/small.txt | passed | `len(...)` = 10000; 83 `NAME:` lines (e.g. `First Servingman:`, `FLORIZEL:`), line breaks present |
| 4 | Code review vs plan.md | passed | see below |
| 5 | Loss milestones | passed | bigram val 2.4861 (~2.5); small val 1.6304 (< 2.0) |
| 6 | `--config full` | not verified | needs CUDA; preset values reviewed only (batch 64, block 256, 5000 iters, eval 500/200, lr 3e-4, 384/6/6, dropout 0.2); param-count test checks ~10.8M |

## Pytest output
```
.............                                                            [100%]
13 passed, 1 warning in 8.25s
```
Tests: test_data (roundtrip, batch shapes/offset), test_bigram (initial loss, generate shape), test_attention (head shape, head causal, full-model causal), test_gpt (long-context generate, full param count, n_head assert, overfit one batch, checkpoint resume, resume without ckpt). Matches plan.md's list.

## Code review (bigram.py, gpt.py)
Verified present: device= on arange (idx.device), batches, generate context, randint; tril[:T,:T] in masked_fill; context crop idx[:, -block_size:]; k.shape[-1]**-0.5; bias=False on k/q/v; pre-norm blocks + ln_f; ReLU 4x FFN; AdamW; seed 1337; 90/10 split; n_embd % n_head assert; atomic checkpoint (.tmp + os.replace) at each eval; --resume continues at iter+1 and exits with a clear message if no file; presets match both columns of the plan table; only torch/pytest used. No LR schedule, clipping, compile or other out-of-scope features in the code.

## Small run vs milestones
| Stage | Plan | Observed |
|---|---|---|
| Random init | ~4.17 | 3.89 at step 0 (after 1 update) |
| Bigram | ~2.5 | 2.4861 val (train 2.4644) |
| Small GPT | < 2.0 (~1.9) | val 1.6304, train 1.4334 |

## Open issues (minor)
- Files not in plan.md: README.md, conftest.py (empty, added so pytest works from root).
- logs/small.log contains two appended runs (the first and second); samples/small.txt and ckpt/small.pt were overwritten by the second run (same seed, similar result).
- Loss beats the plan's ~1.9 guide; plausible, not a defect.
