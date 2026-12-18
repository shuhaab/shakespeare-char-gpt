import argparse
import os

import torch
import torch.nn as nn
from torch.nn import functional as F

CONFIGS = {
    "small": dict(batch_size=32, block_size=64, max_iters=3000, eval_interval=300, eval_iters=100,
                  learning_rate=1e-3, n_embd=128, n_head=4, n_layer=4, dropout=0.0),
    "full": dict(batch_size=64, block_size=256, max_iters=5000, eval_interval=500, eval_iters=200,
                 learning_rate=3e-4, n_embd=384, n_head=6, n_layer=6, dropout=0.2),
}
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

torch.manual_seed(1337)

with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()

# character-level tokenizer
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join(itos[i] for i in l)

# 90/10 train/val split
data = torch.tensor(encode(text), dtype=torch.long, device=device)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]


def get_batch(split, cfg):
    d = train_data if split == "train" else val_data
    T = cfg["block_size"]
    ix = torch.randint(len(d) - T, (cfg["batch_size"],), device=device)
    x = torch.stack([d[i : i + T] for i in ix])
    y = torch.stack([d[i + 1 : i + T + 1] for i in ix])
    return x, y


@torch.no_grad()
def estimate_loss(model, cfg):
    out = {}
    model.eval()
    for split in ("train", "val"):
        losses = torch.zeros(cfg["eval_iters"], device=device)
        for k in range(cfg["eval_iters"]):
            _, loss = model(*get_batch(split, cfg))
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


class Head(nn.Module):
    """One head of causal self-attention."""

    def __init__(self, n_embd, head_size, block_size, dropout):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k, q, v = self.key(x), self.query(x), self.value(x)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5  # (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = self.dropout(F.softmax(wei, dim=-1))
        return wei @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.heads = nn.ModuleList(
            [Head(n_embd, n_embd // n_head, block_size, dropout) for _ in range(n_head)]
        )
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), nn.ReLU(), nn.Linear(4 * n_embd, n_embd), nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.sa = MultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.ffwd = FeedForward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        return x + self.ffwd(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, cfg, vocab_size):
        super().__init__()
        n_embd, n_head = cfg["n_embd"], cfg["n_head"]
        assert n_embd % n_head == 0, "n_embd must be divisible by n_head"
        self.block_size = cfg["block_size"]
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(self.block_size, n_embd)
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, self.block_size, cfg["dropout"]) for _ in range(cfg["n_layer"])]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.token_embedding_table(idx) + self.position_embedding_table(
            torch.arange(T, device=idx.device)
        )
        logits = self.lm_head(self.ln_f(self.blocks(x)))  # (B, T, vocab)
        if targets is None:
            return logits, None
        B, T, C = logits.shape
        return logits, F.cross_entropy(logits.view(B * T, C), targets.view(B * T))

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.block_size :])
            probs = F.softmax(logits[:, -1, :], dim=-1)
            idx = torch.cat((idx, torch.multinomial(probs, num_samples=1)), dim=1)
        return idx


def train(cfg, name, ckpt_path=None, resume=False):
    ckpt_path = ckpt_path or f"ckpt/{name}.pt"
    model = GPT(cfg, vocab_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
    start = 0
    if resume:
        if not os.path.exists(ckpt_path):
            raise SystemExit(f"No checkpoint found at {ckpt_path}; run without --resume first.")
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        start = ck["iter"] + 1
        print(f"resumed from {ckpt_path} at iter {start}", flush=True)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters, device {device}", flush=True)

    losses = {"train": float("nan"), "val": float("nan")}
    it = start - 1
    for it in range(start, cfg["max_iters"]):
        xb, yb = get_batch("train", cfg)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if it % cfg["eval_interval"] == 0 or it == cfg["max_iters"] - 1:
            losses = estimate_loss(model, cfg)
            print(f"step {it}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}", flush=True)
            os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
            tmp = ckpt_path + ".tmp"
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "iter": it}, tmp)
            os.replace(tmp, ckpt_path)
    return dict(start_iter=start, last_iter=it, train_loss=losses["train"], val_loss=losses["val"], model=model)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=CONFIGS, required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    res = train(CONFIGS[args.config], args.config, resume=args.resume)
    model = res["model"].eval()
    print(f"final: train loss {res['train_loss']:.4f}, val loss {res['val_loss']:.4f}")
    print(f"params: {sum(p.numel() for p in model.parameters())}")
    ctx = torch.zeros((1, 1), dtype=torch.long, device=device)
    sample = decode(model.generate(ctx, 10000)[0].tolist())
    print(sample[:500])
    os.makedirs("samples", exist_ok=True)
    with open(f"samples/{args.config}.txt", "w", encoding="utf-8") as f:
        f.write(sample[:10000])
