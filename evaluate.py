import argparse
import math
import time
import torch

from config import DEVICE, ARCH_PRESETS
from model import load_checkpoint


def _sync_device():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    elif DEVICE.type == "mps":
        torch.mps.synchronize()


def count_parameters(model, metadata=None):
    total = sum(p.numel() for p in model.parameters())
    unique = sum(p.numel() for p in set(model.parameters()))
    embedding = model.token_embedding.weight.numel()

    print("Parameter Breakdown")
    if metadata is not None:
        print(f"Architecture:      {metadata['arch']} (budget={metadata.get('budget', 'unknown')})")
    print(f"Stored layers:     {model.num_layers} -> Effective layers: {model.effective_layers}")
    print(f"Total parameters:  {total / 1e6:.2f}M")
    print(f"Unique parameters: {unique / 1e6:.2f}M  (weight tying saves {(total - unique) / 1e6:.2f}M)")
    print(f"Embedding:         {embedding / 1e6:.2f}M  ({embedding / unique * 100:.1f}% of unique)")
    if hasattr(model, "reinjection"):
        reinj_params = sum(p.numel() for p in model.reinjection.parameters())
        print(f"Loop reinjection:  {reinj_params / 1e3:.2f}K  ({reinj_params / unique * 100:.4f}% of unique)")

    for i, block in enumerate(model.blocks):
        attn_params = sum(p.numel() for p in block.mha.parameters())
        moe_params = sum(p.numel() for p in block.moe.parameters())
        norm_params = sum(p.numel() for p in block.norm1.parameters()) + sum(
            p.numel() for p in block.norm2.parameters()
        )
        role = ""
        if hasattr(model, "n_prelude"):
            if i < model.n_prelude:
                role = " [prelude]"
            elif i < model.n_prelude + model.n_loop_layers:
                role = f" [core x{model.num_loops}]"
            else:
                role = " [coda]"
        print(
            f"  Block {i}{role}: attn={attn_params / 1e3:.1f}K  "
            f"moe={moe_params / 1e3:.1f}K  norm={norm_params / 1e3:.1f}K"
        )

    print()
    return {"total_params": total, "unique_params": unique, "effective_layers": model.effective_layers}


@torch.no_grad()
def evaluate_perplexity(model, val_loader, max_batches=None):
    total_loss = 0.0
    total_tokens = 0
    n_batches = 0
    loop_metric_sums = {}
    loop_metric_counts = 0

    for x, y in val_loader:
        if max_batches is not None and n_batches >= max_batches:
            break
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits, _ = model(x)
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)), y.view(-1)
        )
        batch_tokens = y.numel()
        total_loss += loss.item() * batch_tokens
        total_tokens += batch_tokens
        n_batches += 1

        if hasattr(model, "get_loop_metrics"):
            metrics = model.get_loop_metrics()
            if metrics:
                for k, v in metrics.items():
                    loop_metric_sums[k] = loop_metric_sums.get(k, 0.0) + v
                loop_metric_counts += 1

    avg_loss = total_loss / total_tokens
    ppl = math.exp(avg_loss)

    print("Validation Perplexity")
    print(f"Batches evaluated: {n_batches}")
    print(f"Total tokens:      {total_tokens:,}")
    print(f"Avg CE loss:       {avg_loss:.4f}")
    print(f"Perplexity:        {ppl:.2f}")
    if loop_metric_counts > 0:
        print("Cross-Loop Routing & Gate Stats (validation avg):")
        for k, v in sorted(loop_metric_sums.items()):
            print(f"  {k}: {v / loop_metric_counts:.4f}")
    print()

    avg_loop_metrics = {
        k: v / loop_metric_counts for k, v in loop_metric_sums.items()
    } if loop_metric_counts > 0 else {}
    return avg_loss, ppl, avg_loop_metrics


@torch.no_grad()
def benchmark_inference(
    model,
    prompt_len=128,
    gen_tokens=64,
    warmup_runs=2,
    timed_runs=5,
    loop_cd_alpha=0.0,
    loop_cd_mode="hidden",
):
    """Measure prefill latency, per-token decode latency (ms/token), and peak KV cache size."""
    vocab_size = model.token_embedding.num_embeddings
    prompt = torch.randint(0, vocab_size, (1, prompt_len), device=DEVICE)

    def _run_prefill_and_decode():
        model.clear_kv_cache()
        _sync_device()
        t0 = time.perf_counter()

        # Prefill
        if hasattr(model, "_forward_core"):
            from model.attention import causal_mask

            mask = causal_mask(prompt_len, DEVICE)
            h_final, h_early, _ = model._forward_core(prompt, mask=mask, use_cache=True)
            logits = model._readout_logits(
                h_final, h_early, mask=mask, use_cache=True,
                loop_cd_alpha=loop_cd_alpha, loop_cd_mode=loop_cd_mode, loops=model.num_loops,
            )
        else:
            from model.attention import causal_mask

            x = model.token_embedding(prompt)
            mask = causal_mask(prompt_len, DEVICE)
            for block in model.blocks:
                x = block(x, mask, use_cache=True)
            logits = model.lm_head(model.ln_f(x))

        idx_next = logits[:, -1:, :].argmax(dim=-1)
        _sync_device()
        t1 = time.perf_counter()

        # Autoregressive decode
        for _ in range(gen_tokens - 1):
            if hasattr(model, "_forward_core"):
                h_final, h_early, _ = model._forward_core(idx_next, mask=None, use_cache=True)
                logits = model._readout_logits(
                    h_final, h_early, mask=None, use_cache=True,
                    loop_cd_alpha=loop_cd_alpha, loop_cd_mode=loop_cd_mode, loops=model.num_loops,
                )
            else:
                x = model.token_embedding(idx_next)
                for block in model.blocks:
                    x = block(x, mask=None, use_cache=True)
                logits = model.lm_head(model.ln_f(x))
            idx_next = logits[:, -1:, :].argmax(dim=-1)

        _sync_device()
        t2 = time.perf_counter()
        kv_bytes = model.kv_cache_bytes()
        model.clear_kv_cache()
        return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, kv_bytes

    for _ in range(warmup_runs):
        _run_prefill_and_decode()

    prefill_times = []
    decode_times = []
    kv_bytes = 0
    for _ in range(timed_runs):
        pf_ms, dec_ms, kv_bytes = _run_prefill_and_decode()
        prefill_times.append(pf_ms)
        decode_times.append(dec_ms)

    avg_prefill_ms = sum(prefill_times) / len(prefill_times)
    avg_decode_total_ms = sum(decode_times) / len(decode_times)
    decode_steps = max(gen_tokens - 1, 1)
    ms_per_tok = avg_decode_total_ms / decode_steps
    tok_per_sec = 1000.0 / ms_per_tok if ms_per_tok > 0 else 0.0
    kv_kb = kv_bytes / 1024.0

    print(f"Inference Benchmark (prompt={prompt_len}, gen={gen_tokens}, runs={timed_runs})")
    print(f"Prefill latency:   {avg_prefill_ms:.2f} ms")
    print(f"Decode latency:    {ms_per_tok:.2f} ms/token ({tok_per_sec:.1f} tok/s)")
    print(f"Peak KV cache:     {kv_kb:.1f} KB (at seq_len={prompt_len + gen_tokens - 1})")
    print()

    return {
        "prefill_ms": avg_prefill_ms,
        "decode_ms_per_tok": ms_per_tok,
        "decode_tok_per_sec": tok_per_sec,
        "kv_cache_kb": kv_kb,
    }


@torch.no_grad()
def evaluate_generation(
    model,
    tokenizer,
    prompts,
    max_tokens=100,
    loop_cd_alpha=0.0,
    loop_cd_mode="hidden",
):
    print("Generation Samples")
    is_looped = hasattr(model, "num_loops")

    for temp in [0.5, 0.8, 1.0]:
        cd_tag = f", LoopCD({loop_cd_mode}) alpha={loop_cd_alpha}" if (is_looped and loop_cd_alpha > 0) else ""
        print(f"\ntemperature={temp}, top_p=0.9{cd_tag}")
        for prompt in prompts:
            tokens = tokenizer.encode(prompt)
            idx = torch.tensor([tokens], device=DEVICE)
            gen_kwargs = {
                "max_new_tokens": max_tokens,
                "temperature": temp,
                "top_p": 0.9,
                "eos_token_id": tokenizer.eos_token_id,
            }
            if is_looped:
                gen_kwargs["loop_cd_alpha"] = loop_cd_alpha
                gen_kwargs["loop_cd_mode"] = loop_cd_mode
            generated = model.generate(idx, **gen_kwargs)
            text = tokenizer.decode(generated[0].tolist())
            print(f"\n  Prompt: {prompt}")
            print(f"  Output: {text}")
    print()


@torch.no_grad()
def evaluate_moe_routing(model):
    print("MoE Router Analysis")

    for i, block in enumerate(model.blocks):
        router = block.moe.moe_model.router
        bias = router.expert_bias
        print(f"Layer {i}:")
        print(f"Expert biases: {[f'{b:.4f}' for b in bias.tolist()]}")
        print(f"Bias std:      {bias.std().item():.6f}")
        print(f"Bias range:    {(bias.max() - bias.min()).item():.6f}")

    print()


def compare_checkpoints(checkpoints, arch_override, skip_perplexity, prompt_len, gen_tokens, max_val_batches):
    """Evaluate multiple checkpoints under identical conditions and print a comparison table."""
    val_loader = None
    if not skip_perplexity:
        from data import get_tokenizer, get_dataloaders

        tokenizer = get_tokenizer()
        _, val_loader, _ = get_dataloaders(tokenizer, batch_size=48)

    rows = []
    for ckpt_path in checkpoints:
        print("=" * 72)
        print(f"Evaluating: {ckpt_path}")
        print("=" * 72)
        model, meta = load_checkpoint(ckpt_path, DEVICE, arch=arch_override)
        param_info = count_parameters(model, meta)

        avg_loss = ppl = None
        loop_metrics = {}
        if val_loader is not None:
            avg_loss, ppl, loop_metrics = evaluate_perplexity(model, val_loader, max_batches=max_val_batches)

        timing = benchmark_inference(model, prompt_len=prompt_len, gen_tokens=gen_tokens)
        rows.append({
            "ckpt": ckpt_path,
            "arch": meta["arch"],
            "budget": meta.get("budget", "?"),
            "unique_m": param_info["unique_params"] / 1e6,
            "eff_layers": param_info["effective_layers"],
            "val_loss": avg_loss,
            "val_ppl": ppl,
            "prefill_ms": timing["prefill_ms"],
            "decode_ms": timing["decode_ms_per_tok"],
            "kv_kb": timing["kv_cache_kb"],
            "route_div": loop_metrics.get("loop/routing_divergence_avg"),
        })

    print("\n" + "=" * 72)
    print("Side-by-Side Comparison")
    print("=" * 72)
    header = "| Checkpoint | Arch | Unique Params | Eff Layers | Val CE | Val PPL | Prefill (ms) | Decode (ms/tok) | KV Cache (KB) | Route Div |"
    sep = "|------------|------|---------------|------------|--------|---------|--------------|-----------------|---------------|-----------|"
    print(header)
    print(sep)
    for r in rows:
        ce_s = f"{r['val_loss']:.4f}" if r["val_loss"] is not None else "n/a"
        ppl_s = f"{r['val_ppl']:.2f}" if r["val_ppl"] is not None else "n/a"
        rd_s = f"{r['route_div']:.3f}" if r["route_div"] is not None else "-"
        print(
            f"| {r['ckpt']} | {r['arch']} | {r['unique_m']:.2f}M | {r['eff_layers']} "
            f"| {ce_s} | {ppl_s} | {r['prefill_ms']:.2f} | {r['decode_ms']:.2f} | {r['kv_kb']:.1f} | {rd_s} |"
        )
    print()


def main():
    parser = argparse.ArgumentParser(description="Evaluate and compare GPT / LoopedGPT checkpoints")
    parser.add_argument(
        "--checkpoint", type=str, default="best_model.pt", help="Path to model checkpoint"
    )
    parser.add_argument(
        "--compare",
        nargs="+",
        default=None,
        help="Compare two or more checkpoints side by side (e.g. --compare best_model.pt best_model_looped_iso_token.pt)",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default=None,
        choices=list(ARCH_PRESETS.keys()),
        help="Override architecture preset (needed only for legacy state_dict checkpoints)",
    )
    parser.add_argument("--max_tokens", type=int, default=100, help="Max tokens to generate per sample")
    parser.add_argument("--skip_perplexity", action="store_true", help="Skip perplexity evaluation (requires data)")
    parser.add_argument("--max_val_batches", type=int, default=None, help="Limit validation batches for quick eval")
    parser.add_argument("--bench_prompt_len", type=int, default=128, help="Prompt length for inference benchmark")
    parser.add_argument("--bench_gen_tokens", type=int, default=64, help="Generated tokens for inference benchmark")
    parser.add_argument("--loop_cd_alpha", type=float, default=0.0, help="LoopCD strength (0 disables)")
    parser.add_argument("--loop_cd_mode", type=str, default="hidden", choices=["hidden", "logits"])
    args = parser.parse_args()

    print(f"Device: {DEVICE}\n")

    if args.compare:
        compare_checkpoints(
            args.compare,
            arch_override=args.arch,
            skip_perplexity=args.skip_perplexity,
            prompt_len=args.bench_prompt_len,
            gen_tokens=args.bench_gen_tokens,
            max_val_batches=args.max_val_batches,
        )
        return

    print(f"Checkpoint: {args.checkpoint}\n")
    from data import get_tokenizer, get_dataloaders

    model, metadata = load_checkpoint(args.checkpoint, DEVICE, arch=args.arch)
    tokenizer = get_tokenizer()

    count_parameters(model, metadata)

    if not args.skip_perplexity:
        _, val_loader, _ = get_dataloaders(tokenizer, batch_size=48)
        evaluate_perplexity(model, val_loader, max_batches=args.max_val_batches)

    benchmark_inference(
        model,
        prompt_len=args.bench_prompt_len,
        gen_tokens=args.bench_gen_tokens,
        loop_cd_alpha=args.loop_cd_alpha,
        loop_cd_mode=args.loop_cd_mode,
    )

    prompts = [
        "The meaning of life is",
        "In the beginning",
        "Science has shown that",
        "The most important thing about education is",
        "Once upon a time",
    ]
    evaluate_generation(
        model,
        tokenizer,
        prompts,
        max_tokens=args.max_tokens,
        loop_cd_alpha=args.loop_cd_alpha,
        loop_cd_mode=args.loop_cd_mode,
    )

    evaluate_moe_routing(model)


if __name__ == "__main__":
    main()
