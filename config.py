import torch

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
)

# Default baseline model configuration (preserved for backward compatibility)
MODEL_CONFIG = {
    "vocab_size": 50257,
    "d_model": 384,
    "num_heads": 6,
    "n_kv_heads": 3,
    "num_layers": 6,
    "n_expert": 8,
    "max_seq_len": 256,
}

TRAIN_CONFIG = {
    "lr": 3e-4,
    "batch_size": 40,
    "grad_accum": 2,
    "max_steps": 130_000,
    "warmup_steps": 2_500,
    "weight_decay": 0.1,
    "grad_clip": 1.0,
    "eval_interval": 1_000,
    "log_interval": 50,
    "betas": (0.9, 0.95),
}

DATA_CONFIG = {
    "dataset": "HuggingFaceFW/fineweb-edu",
    "dataset_subset": "sample-10BT",
    "block_size": 256,
    "buffer_size": 500000,
    "val_split": 0.05,
}

# Architecture presets for apples-to-apples baseline vs. looped comparison.
# All presets keep the exact same 6 stored Transformer blocks (~93M total / ~74M unique params).
ARCH_PRESETS = {
    "baseline": {
        **MODEL_CONFIG,
    },
    # Middle-Stack Looped MoE (L=2): 2 prelude + 2 core x2 + 2 coda = 8 effective layers (+33% block FLOPs)
    "looped": {
        **MODEL_CONFIG,
        "n_prelude": 2,
        "n_coda": 2,
        "num_loops": 2,
        "kv_sharing": True,
        "local_window": 32,
        "reinjection_gate": "rank8",
        "reinjection_rank": 8,
        "loop_aux_weight": 0.0,
    },
    # Deeper Middle-Stack Looped MoE (L=3): 2 prelude + 2 core x3 + 2 coda = 10 effective layers (+67% block FLOPs)
    "looped_l3": {
        **MODEL_CONFIG,
        "n_prelude": 2,
        "n_coda": 2,
        "num_loops": 3,
        "kv_sharing": True,
        "local_window": 32,
        "reinjection_gate": "rank8",
        "reinjection_rank": 8,
        "loop_aux_weight": 0.1,
    },
    # Ablation: Middle-Stack Looped MoE (L=2) with independent per-loop KV caches (kv_sharing=False)
    "looped_no_kv_share": {
        **MODEL_CONFIG,
        "n_prelude": 2,
        "n_coda": 2,
        "num_loops": 2,
        "kv_sharing": False,
        "local_window": 32,
        "reinjection_gate": "rank8",
        "reinjection_rank": 8,
        "loop_aux_weight": 0.0,
    },
}

BUDGET_PRESETS = ("iso_token", "iso_flop")


def get_effective_layers(arch, model_config):
    if arch == "baseline":
        return model_config["num_layers"]
    n_prelude = model_config.get("n_prelude", model_config["num_layers"] // 3)
    n_coda = model_config.get("n_coda", model_config["num_layers"] // 3)
    n_core = model_config["num_layers"] - n_prelude - n_coda
    num_loops = model_config.get("num_loops", 2)
    return n_prelude + num_loops * n_core + n_coda


def get_experiment_config(arch="baseline", budget="iso_token"):
    """Return (model_config, train_config) for a given architecture and compute budget preset.

    - `iso_token`: identical `max_steps` (and token count) to the baseline.
    - `iso_flop`: scales `max_steps` (and `warmup_steps`) by `baseline_layers / effective_layers`
      to match non-embedding transformer block FLOPs with the 6-layer baseline.
    """
    if arch not in ARCH_PRESETS:
        raise ValueError(f"Unknown arch {arch!r}. Available: {list(ARCH_PRESETS.keys())}")
    if budget not in BUDGET_PRESETS:
        raise ValueError(f"Unknown budget {budget!r}. Available: {list(BUDGET_PRESETS)}")

    model_cfg = dict(ARCH_PRESETS[arch])
    train_cfg = dict(TRAIN_CONFIG)

    if budget == "iso_flop":
        baseline_layers = MODEL_CONFIG["num_layers"]
        eff_layers = get_effective_layers(arch, model_cfg)
        scale = baseline_layers / eff_layers
        train_cfg["max_steps"] = int(round(TRAIN_CONFIG["max_steps"] * scale))
        train_cfg["warmup_steps"] = max(500, int(round(TRAIN_CONFIG["warmup_steps"] * scale)))

    return model_cfg, train_cfg
