import torch
import gpt

cfg = gpt.CONFIGS["small"]


def test_head_shape():
    h = gpt.Head(cfg["n_embd"], 32, cfg["block_size"], 0.0)
    out = h(torch.randn(3, 10, cfg["n_embd"]))
    assert out.shape == (3, 10, 32)


def test_head_causal():
    h = gpt.Head(cfg["n_embd"], 32, cfg["block_size"], 0.0).eval()
    x = torch.randn(2, 12, cfg["n_embd"])
    x2 = x.clone()
    x2[:, 6:] = torch.randn(2, 6, cfg["n_embd"])
    assert torch.allclose(h(x)[:, :6], h(x2)[:, :6], atol=1e-6)


def test_model_causal():
    torch.manual_seed(0)
    m = gpt.GPT(cfg, gpt.vocab_size).eval()
    idx = torch.randint(0, gpt.vocab_size, (2, 20))
    idx2 = idx.clone()
    t = 9
    idx2[:, t + 1 :] = torch.randint(0, gpt.vocab_size, (2, 10))
    with torch.no_grad():
        a, _ = m(idx)
        b, _ = m(idx2)
    assert torch.allclose(a[:, : t + 1], b[:, : t + 1], atol=1e-5)
    assert not torch.allclose(a[:, t + 1 :], b[:, t + 1 :])
