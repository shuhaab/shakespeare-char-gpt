# PROGRESS

Build record, updated after every step and before any long-running command.
Status values: not started / in progress / done. If this file and the disk disagree, trust the disk and fix this file.

## Data and baseline (plan.md Steps 0–2)

| Step | Status | Last check passed | Next action |
|---|---|---|---|
| 0 setup (.venv, input.txt) | done | input.txt prints 1115394 65 | – |
| 1 data/tokenizer/batching | done | tests/test_data.py pass | – |
| 2 bigram baseline | done | 4 tests pass; val loss 2.486 (logs/bigram.log) | – (plain `pytest` needs a root conftest.py) |

## Model (plan.md Steps 3–6)

| Step | Status | Last check passed | Next action |
|---|---|---|---|
| 3 gpt.py skeleton | done | tests/test_gpt.py pass | – |
| 4 self-attention head | done | tests/test_attention.py pass | – |
| 5 multi-head + FFN + Block | done | full suite 13 passed; review: no defects | – |
| 6 train + sample (small) | done | run finished, val < 2.0, samples/small.txt written | – |

Training run (finished):  `nohup .venv/bin/python gpt.py --config small >> logs/small.log 2>&1 &` from project root. Log: logs/small.log. PID: 32543. If it dies early: rerun with `--resume`.

## Verification (checks against plan.md)

| Check | Status | Last check passed | Next action |
|---|---|---|---|
| full pytest suite | done | 13 passed | – |
| second small run, val < 2.0 | done | val 1.6304, train 1.4334 | – |
| samples/small.txt 10,000 chars, speakers, line breaks | done | 10000 chars, 83 speaker lines (after second run) | – |
| code review vs Decisions + Known pitfalls | done, no failures found | – | – |
| QA_REPORT.md | done | written | – |

Second small run: PID 32926, started 17:28, log logs/small.log
