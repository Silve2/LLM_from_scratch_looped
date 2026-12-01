import torch

from .attention import MultiHeadAttention, RotaryPositionalEmbedding, apply_rope, causal_mask
from .moe import MoE_Expert, MoERouter, Moe, ShareExpertMoE
from .transformer import TransformerBlock
from .gpt import GPT
from .looped_gpt import LoopedGPT, NormalizedLoopReinjection


def build_model(arch="baseline", model_config=None):
    """Instantiate either baseline GPT or LoopedGPT from an architecture name and config dict."""
    if model_config is None:
        raise ValueError("model_config must be provided.")

    if arch == "baseline":
        gpt_keys = {
            "vocab_size",
            "d_model",
            "num_heads",
            "n_kv_heads",
            "num_layers",
            "d_ff",
            "max_seq_len",
            "n_expert",
        }
        filtered = {k: v for k, v in model_config.items() if k in gpt_keys}
        return GPT(**filtered)

    if arch.startswith("looped"):
        return LoopedGPT(**model_config)

    raise ValueError(f"Unknown architecture: {arch!r}. Expected 'baseline' or 'looped*'.")


def load_checkpoint(checkpoint_path, device, arch=None, model_config=None):
    """Load either a self-describing checkpoint dict or a legacy raw state_dict checkpoint.

    Returns:
        (model, metadata) where metadata contains `arch`, `model_config`, and optional `budget`.
    """
    raw = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if isinstance(raw, dict) and "state_dict" in raw and "arch" in raw:
        ckpt_arch = raw["arch"] if arch is None else arch
        ckpt_cfg = raw["model_config"] if model_config is None else model_config
        state_dict = raw["state_dict"]
        metadata = {
            "arch": ckpt_arch,
            "model_config": ckpt_cfg,
            "budget": raw.get("budget", "unknown"),
        }
    else:
        # Legacy checkpoint: plain state_dict from baseline GPT (or explicitly overridden via --arch)
        from config import get_experiment_config

        ckpt_arch = "baseline" if arch is None else arch
        if model_config is None:
            ckpt_cfg, _ = get_experiment_config(arch=ckpt_arch)
        else:
            ckpt_cfg = model_config
        state_dict = raw["model"] if (isinstance(raw, dict) and "model" in raw) else raw
        metadata = {
            "arch": ckpt_arch,
            "model_config": ckpt_cfg,
            "budget": "legacy",
        }

    model = build_model(ckpt_arch, ckpt_cfg).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, metadata
