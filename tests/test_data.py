import torch
from bigram import encode, decode, get_batch, batch_size, block_size


def test_roundtrip():
    s = "First Citizen:\nBefore we proceed any further, hear me speak."
    assert decode(encode(s)) == s


def test_get_batch_shapes_and_offset():
    for split in ("train", "val"):
        x, y = get_batch(split)
        assert x.shape == y.shape == (batch_size, block_size)
        assert torch.equal(y[:, :-1], x[:, 1:])
