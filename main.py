"""Smoke test: load a checkpoint (baseline or looped) and predict the next token for a short prompt."""
import sys

import torch
from transformers import GPT2Tokenizer

from config import DEVICE
from model import load_checkpoint

checkpoint = sys.argv[1] if len(sys.argv) > 1 else "best_model.pt"
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model, metadata = load_checkpoint(checkpoint, DEVICE)
model.eval()

tokens = tokenizer.encode("London is", return_tensors="pt").to(DEVICE)
with torch.no_grad():
    logits, _ = model(tokens)

next_id = logits[0, -1].argmax().item()
print(f"arch={metadata['arch']}  next token after 'London is': {tokenizer.decode([next_id])!r}")
