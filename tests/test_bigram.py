import torch
from bigram import BigramLanguageModel, vocab_size, get_batch, device


def test_initial_loss():
    model = BigramLanguageModel(vocab_size).to(device)
    _, loss = model(*get_batch("train"))
    assert 4.0 < loss.item() < 5.0


def test_generate_shape():
    model = BigramLanguageModel(vocab_size).to(device)
    out = model.generate(torch.zeros((1, 1), dtype=torch.long, device=device), max_new_tokens=20)
    assert out.shape == (1, 21)
