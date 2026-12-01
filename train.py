import argparse
import math
import time
import torch
import wandb

from config import (
    DEVICE,
    DATA_CONFIG,
    ARCH_PRESETS,
    BUDGET_PRESETS,
    get_experiment_config,
)
from data import get_tokenizer, get_dataloaders
from model import build_model

USE_AMP = DEVICE.type == "cuda"
USE_BF16 = USE_AMP and torch.cuda.is_bf16_supported()
AMP_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
USE_SCALER = USE_AMP and (not USE_BF16)


def get_lr(step, warmup_steps, max_steps, max_lr):
    if step < warmup_steps:
        return max_lr * (step / warmup_steps)
    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    return max_lr * 0.5 * (1 + math.cos(math.pi * decay_ratio))


@torch.no_grad()
def estimate_val_loss(model, val_loader, max_batches=50):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    for x, y in val_loader:
        if n_batches >= max_batches:
            break
        x, y = x.to(DEVICE), y.to(DEVICE)
        with torch.amp.autocast('cuda', dtype=AMP_DTYPE, enabled=USE_AMP):
            _, loss = model(x, y)
        total_loss += loss.item()
        n_batches += 1
    model.train()
    return total_loss / n_batches


@torch.no_grad()
def get_expert_utilization(model):
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    stats = {}
    for i, block in enumerate(raw_model.blocks):
        bias = block.moe.moe_model.router.expert_bias
        stats[f"moe/layer_{i}_bias_std"] = bias.std().item()
        stats[f"moe/layer_{i}_bias_max"] = bias.max().item()
        stats[f"moe/layer_{i}_bias_min"] = bias.min().item()
        stats[f"moe/layer_{i}_bias_range"] = (bias.max() - bias.min()).item()
    all_std = [block.moe.moe_model.router.expert_bias.std().item() for block in raw_model.blocks]
    stats["moe/avg_bias_std"] = sum(all_std) / len(all_std)
    return stats


def _default_checkpoint_paths(arch, budget):
    if arch == "baseline" and budget == "iso_token":
        return "best_model.pt", "resume_checkpoint.pt"
    tag = f"{arch}_{budget}"
    return f"best_model_{tag}.pt", f"resume_checkpoint_{tag}.pt"


def train(
    arch="baseline",
    budget="iso_token",
    resume=False,
    save_path=None,
    resume_path=None,
    run_name=None,
    max_steps_override=None,
    batch_size_override=None,
    grad_accum_override=None,
    compile_model=False,
):
    model_cfg, train_cfg = get_experiment_config(arch=arch, budget=budget)
    if max_steps_override is not None:
        train_cfg["max_steps"] = max_steps_override
    if batch_size_override is not None:
        train_cfg["batch_size"] = batch_size_override
    if grad_accum_override is not None:
        train_cfg["grad_accum"] = grad_accum_override

    default_best, default_resume = _default_checkpoint_paths(arch, budget)
    best_ckpt_path = save_path or default_best
    resume_ckpt_path = resume_path or default_resume

    tokenizer = get_tokenizer()

    print("Loading dataset...")
    train_loader, val_loader, train_dataset = get_dataloaders(
        tokenizer, train_cfg["batch_size"]
    )
    print(f"Dataset size: {len(train_dataset)} samples")
    print(f"Total tokens: {len(train_dataset) * DATA_CONFIG['block_size'] / 1e6:.1f}M")

    raw_model = build_model(arch=arch, model_config=model_cfg).to(DEVICE)
    total_params = sum(p.numel() for p in raw_model.parameters())
    unique_params = sum(p.numel() for p in set(raw_model.parameters()))
    eff_layers = raw_model.effective_layers

    batch_size = train_cfg["batch_size"]
    grad_accum_steps = train_cfg["grad_accum"]
    max_steps = train_cfg["max_steps"]
    warmup_steps = train_cfg["warmup_steps"]
    eval_interval = train_cfg["eval_interval"]
    log_interval = train_cfg["log_interval"]
    tokens_per_step = batch_size * grad_accum_steps * DATA_CONFIG["block_size"]

    amp_label = f"enabled ({'bf16' if USE_BF16 else 'fp16'})" if USE_AMP else "disabled"
    print(f"Arch: {arch} | Budget: {budget}")
    print(
        f"Model: {total_params/1e6:.2f}M total / {unique_params/1e6:.2f}M unique params "
        f"| {model_cfg['num_layers']} stored layers -> {eff_layers} effective layers on {DEVICE}"
    )
    print(f"AMP: {amp_label} | torch.compile: {'enabled' if compile_model else 'disabled'}")
    print(f"Steps: {max_steps:,} (warmup {warmup_steps:,}) | Batch: {batch_size}x{grad_accum_steps} | Tokens/step: {tokens_per_step:,}")
    print(f"Total training tokens: {max_steps * tokens_per_step / 1e9:.2f}B")
    print(f"Checkpoints: best='{best_ckpt_path}', resume='{resume_ckpt_path}'")

    optimizer = torch.optim.AdamW(
        raw_model.parameters(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg["weight_decay"],
        betas=train_cfg["betas"],
    )
    scaler = torch.amp.GradScaler('cuda', enabled=USE_SCALER)

    start_step = 0
    best_val_loss = float('inf')

    if resume:
        ckpt = torch.load(resume_ckpt_path, map_location=DEVICE, weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scaler" in ckpt and USE_SCALER:
            scaler.load_state_dict(ckpt["scaler"])
        start_step = ckpt["step"] + 1
        best_val_loss = ckpt["best_val_loss"]
        print(f"Resumed from {resume_ckpt_path} at step {start_step}, best val loss: {best_val_loss:.4f}")

    model = torch.compile(raw_model) if compile_model else raw_model

    wandb.init(
        project="gpt-50M-scratch",
        name=run_name or f"{arch}-{budget}",
        config={
            "arch": arch,
            "budget": budget,
            "effective_layers": eff_layers,
            "amp_dtype": str(AMP_DTYPE) if USE_AMP else "fp32",
            "compile": compile_model,
            **model_cfg,
            **train_cfg,
        },
        resume="allow" if resume else None,
    )
    wandb.watch(raw_model, log="gradients", log_freq=500)

    train_iter = iter(train_loader)
    step_time_start = time.perf_counter()

    for step in range(start_step, max_steps):
        lr = get_lr(step, warmup_steps, max_steps, train_cfg["lr"])
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        optimizer.zero_grad()
        total_loss = 0.0

        for _ in range(grad_accum_steps):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)

            x, y = x.to(DEVICE), y.to(DEVICE)

            with torch.amp.autocast('cuda', dtype=AMP_DTYPE, enabled=USE_AMP):
                _, loss = model(x, y)

            total_loss += loss.item()
            scaler.scale(loss / grad_accum_steps).backward()

        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), train_cfg["grad_clip"])
        scaler.step(optimizer)
        scaler.update()

        avg_loss = total_loss / grad_accum_steps

        step_time_end = time.perf_counter()
        step_duration = step_time_end - step_time_start
        tokens_per_sec = tokens_per_step / step_duration
        step_time_start = step_time_end

        if step % eval_interval == 0:
            total_tokens_seen = step * tokens_per_step

            val_loss = estimate_val_loss(model, val_loader)
            try:
                train_ppl = math.exp(avg_loss)
            except OverflowError:
                train_ppl = float('inf')
            try:
                val_ppl = math.exp(val_loss)
            except OverflowError:
                val_ppl = float('inf')

            loss_gap = avg_loss - val_loss

            log_dict = {
                "train/loss": avg_loss,
                "train/perplexity": train_ppl,
                "val/loss": val_loss,
                "val/perplexity": val_ppl,
                "val/loss_gap": loss_gap,
                "train/lr": lr,
                "train/grad_norm": grad_norm.item(),
                "train/step": step,
                "train/tokens_seen": total_tokens_seen,
                "train/effective_layer_tokens": total_tokens_seen * eff_layers,
                "train/tokens_per_second": tokens_per_sec,
                "train/step_time_ms": step_duration * 1000,
            }
            log_dict.update(get_expert_utilization(raw_model))
            if hasattr(raw_model, "get_loop_metrics"):
                log_dict.update(raw_model.get_loop_metrics())

            wandb.log(log_dict, step=step)

            loop_info = ""
            if "loop/routing_divergence_avg" in log_dict:
                loop_info = (
                    f" | RouteDiv: {log_dict['loop/routing_divergence_avg']:.3f}"
                    f" | Gate: {log_dict.get('loop/gate_mean', 0.5):.3f}"
                )
            print(
                f"Step {step} | Train: {avg_loss:.4f} (PPL {train_ppl:.1f}) "
                f"| Val: {val_loss:.4f} (PPL {val_ppl:.1f}) | Gap: {loss_gap:+.4f} "
                f"| LR: {lr:.2e} | {tokens_per_sec:.0f} tok/s{loop_info}"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    {
                        "arch": arch,
                        "budget": budget,
                        "model_config": model_cfg,
                        "state_dict": raw_model.state_dict(),
                        "step": step,
                        "best_val_loss": best_val_loss,
                    },
                    best_ckpt_path,
                )

            torch.save(
                {
                    "arch": arch,
                    "budget": budget,
                    "model_config": model_cfg,
                    "step": step,
                    "model": raw_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                    "best_val_loss": best_val_loss,
                },
                resume_ckpt_path,
            )

            with torch.no_grad():
                ctx = torch.tensor([[tokenizer.eos_token_id]], device=DEVICE)
                gen = raw_model.generate(ctx, max_new_tokens=50)[0].tolist()
                sample = tokenizer.decode(gen)
                print(f"  Sample: {sample}\n")
                wandb.log({"samples": wandb.Html(f"<pre>{sample}</pre>")}, step=step)
        else:
            if step % log_interval == 0:
                log_dict = {
                    "train/loss": avg_loss,
                    "train/lr": lr,
                    "train/grad_norm": grad_norm.item(),
                    "train/step": step,
                    "train/tokens_per_second": tokens_per_sec,
                }
                if hasattr(raw_model, "get_loop_metrics"):
                    log_dict.update(raw_model.get_loop_metrics())
                wandb.log(log_dict, step=step)

    wandb.finish()
    print(f"Training complete ({arch}/{budget}). Best val loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train baseline GPT or LoopedGPT")
    parser.add_argument(
        "--arch",
        type=str,
        default="baseline",
        choices=list(ARCH_PRESETS.keys()),
        help="Model architecture preset",
    )
    parser.add_argument(
        "--budget",
        type=str,
        default="iso_token",
        choices=list(BUDGET_PRESETS),
        help="Training budget preset: iso_token (same tokens) or iso_flop (same block FLOPs)",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from resume checkpoint")
    parser.add_argument("--save_path", type=str, default=None, help="Override best checkpoint path")
    parser.add_argument("--resume_path", type=str, default=None, help="Override resume checkpoint path")
    parser.add_argument("--run_name", type=str, default=None, help="Custom W&B run name")
    parser.add_argument("--max_steps", type=int, default=None, help="Override max training steps")
    parser.add_argument("--batch_size", type=int, default=None, help="Override micro-batch size (e.g. 80 on G4)")
    parser.add_argument("--grad_accum", type=int, default=None, help="Override gradient accumulation steps (e.g. 1 on G4)")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile(model) for faster GPU training")
    args = parser.parse_args()
    train(
        arch=args.arch,
        budget=args.budget,
        resume=args.resume,
        save_path=args.save_path,
        resume_path=args.resume_path,
        run_name=args.run_name,
        max_steps_override=args.max_steps,
        batch_size_override=args.batch_size,
        grad_accum_override=args.grad_accum,
        compile_model=args.compile,
    )
