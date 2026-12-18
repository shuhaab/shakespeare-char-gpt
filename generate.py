"""Generate text from the trained small model: python generate.py ["PROMPT"] [LENGTH]"""
import os, sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # gpt.py reads input.txt by relative path
from gpt import CONFIGS, GPT, vocab_size, device, encode, decode, stoi, torch

prompt = sys.argv[1] if len(sys.argv) > 1 else "ROMEO:"
length = int(sys.argv[2]) if len(sys.argv) > 2 else 500
bad = sorted(set(prompt) - set(stoi))
if bad:
    sys.exit(f"Prompt has characters the model never saw: {bad}")

torch.manual_seed(int.from_bytes(os.urandom(4), "little"))  # new text every run
model = GPT(CONFIGS["small"], vocab_size).to(device)
model.load_state_dict(torch.load("ckpt/small.pt", map_location=device)["model"])
model.eval()
ctx = torch.tensor([encode(prompt + "\n")], device=device)
print(decode(model.generate(ctx, length)[0].tolist()))
