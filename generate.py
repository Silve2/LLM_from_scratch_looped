import argparse
import torch
from transformers import GPT2Tokenizer

from config import DEVICE, ARCH_PRESETS
from model import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description="Generate text from a GPT or LoopedGPT checkpoint")
    parser.add_argument("--prompt", type=str, default="The meaning of life is")
    parser.add_argument("--max_tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--checkpoint", type=str, default="best_model.pt")
    parser.add_argument("--arch", type=str, default=None, choices=list(ARCH_PRESETS.keys()))
    parser.add_argument("--loop_cd_alpha", type=float, default=0.0, help="LoopCD strength for LoopedGPT (0 disables)")
    parser.add_argument("--loop_cd_mode", type=str, default="hidden", choices=["hidden", "logits"])
    parser.add_argument("--num_loops", type=int, default=None, help="Override inference loop count for LoopedGPT")
    args = parser.parse_args()

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

    model, meta = load_checkpoint(args.checkpoint, DEVICE, arch=args.arch)
    print(f"Loaded {args.checkpoint} (arch={meta['arch']}, effective_layers={model.effective_layers})")

    tokens = tokenizer.encode(args.prompt)
    idx = torch.tensor([tokens], device=DEVICE)

    gen_kwargs = {
        "max_new_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if hasattr(model, "num_loops"):
        gen_kwargs["loop_cd_alpha"] = args.loop_cd_alpha
        gen_kwargs["loop_cd_mode"] = args.loop_cd_mode
        gen_kwargs["num_loops"] = args.num_loops

    generated = model.generate(idx, **gen_kwargs)
    print(tokenizer.decode(generated[0].tolist()))


if __name__ == "__main__":
    main()
