import math
import torch
import gpt


def test_generate_long_context():
    m = gpt.GPT(gpt.CONFIGS["small"], gpt.vocab_size).to(gpt.device).eval()
    ctx = torch.zeros((1, 200), dtype=torch.long, device=gpt.device)
    out = m.generate(ctx, 5)
    assert out.shape == (1, 205)


def test_full_param_count():
    n = sum(p.numel() for p in gpt.GPT(gpt.CONFIGS["full"], gpt.vocab_size).parameters())
    assert abs(n - 10.8e6) < 0.2e6


def test_n_head_divides_n_embd():
    bad = dict(gpt.CONFIGS["small"], n_head=5)
    try:
        gpt.GPT(bad, gpt.vocab_size)
    except AssertionError:
        return
    raise AssertionError("expected AssertionError")


def test_overfit_one_batch():
    cfg = gpt.CONFIGS["small"]
    torch.manual_seed(0)
    m = gpt.GPT(cfg, gpt.vocab_size).to(gpt.device)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg["learning_rate"])
    x, y = gpt.get_batch("train", cfg)
    for _ in range(200):
        _, loss = m(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    assert loss.item() < 1.0


def test_checkpoint_resume(tmp_path):
    cfg = dict(gpt.CONFIGS["small"], max_iters=11, eval_interval=10, eval_iters=2)
    path = str(tmp_path / "small.pt")
    r1 = gpt.train(cfg, "small", ckpt_path=path)
    assert r1["last_iter"] == 10
    assert torch.load(path)["iter"] == 10
    r2 = gpt.train(dict(cfg, max_iters=20), "small", ckpt_path=path, resume=True)
    assert r2["start_iter"] == 11 and r2["last_iter"] == 19
    assert math.isfinite(r2["val_loss"])


def test_resume_without_ckpt_fails(tmp_path):
    try:
        gpt.train(gpt.CONFIGS["small"], "small", ckpt_path=str(tmp_path / "no.pt"), resume=True)
    except SystemExit as e:
        assert "no checkpoint" in str(e).lower()
        return
    raise AssertionError("expected SystemExit")
