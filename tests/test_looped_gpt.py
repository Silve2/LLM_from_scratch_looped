import os
import tempfile
import torch

from config import get_experiment_config, ARCH_PRESETS
from model import GPT, LoopedGPT, build_model, load_checkpoint
from model.attention import causal_mask


SMALL_CFG = {
    "vocab_size": 128,
    "d_model": 64,
    "num_heads": 4,
    "n_kv_heads": 2,
    "num_layers": 6,
    "d_ff": 128,
    "max_seq_len": 64,
    "n_expert": 4,
}


def test_baseline_backward_compatibility():
    torch.manual_seed(0)
    model = GPT(**SMALL_CFG)
    model.eval()
    idx = torch.randint(0, SMALL_CFG["vocab_size"], (2, 16))
    tgt = torch.randint(0, SMALL_CFG["vocab_size"], (2, 16))

    logits, loss = model(idx, tgt)
    assert logits.shape == (2, 16, SMALL_CFG["vocab_size"])
    assert torch.isfinite(loss)
    assert model.effective_layers == 6

    out = model.generate(idx[:1, :4], max_new_tokens=6)
    assert out.shape == (1, 10)


def test_looped_forward_backward_and_gradients():
    torch.manual_seed(1)
    model = LoopedGPT(
        **SMALL_CFG,
        n_prelude=2,
        n_coda=2,
        num_loops=2,
        kv_sharing=True,
        local_window=8,
        reinjection_gate="rank8",
        reinjection_rank=8,
        loop_aux_weight=0.1,
    )
    assert model.effective_layers == 8

    idx = torch.randint(0, SMALL_CFG["vocab_size"], (2, 20))
    tgt = torch.randint(0, SMALL_CFG["vocab_size"], (2, 20))

    logits, loss = model(idx, tgt)
    assert logits.shape == (2, 20, SMALL_CFG["vocab_size"])
    assert torch.isfinite(loss)

    loss.backward()

    # Verify gradients reach embeddings, reinjection gate, prelude, core, and coda
    assert model.token_embedding.weight.grad is not None
    assert model.reinjection.gate_up.weight.grad is not None
    assert model.reinjection.norm_e.weight.grad is not None
    assert model.reinjection.norm_h.weight.grad is not None
    for i, block in enumerate(model.blocks):
        assert block.mha.query_linear.weight.grad is not None, f"Block {i} missing Q grad"
        assert block.mha.out_proj.weight.grad is not None, f"Block {i} missing O grad"

    # Verify loop metrics are populated
    metrics = model.get_loop_metrics()
    assert "loop/routing_divergence_avg" in metrics
    assert 0.0 <= metrics["loop/routing_divergence_avg"] <= 1.0
    assert "loop/gate_mean" in metrics
    assert 0.0 <= metrics["loop/gate_mean"] <= 1.0


def test_kv_cache_exact_equivalence():
    """Verify full parallel forward matches prefill + token-by-token cached decode for all KV modes."""
    for kv_sharing, local_window in [(True, 8), (True, 0), (False, 8)]:
        for num_loops in [1, 2, 3]:
            torch.manual_seed(42)
            model = LoopedGPT(
                **SMALL_CFG,
                n_prelude=2,
                n_coda=2,
                num_loops=num_loops,
                kv_sharing=kv_sharing,
                local_window=local_window,
            )
            model.eval()

            seq = torch.randint(0, SMALL_CFG["vocab_size"], (1, 24))
            with torch.no_grad():
                full_logits, _ = model(seq)

                # Prefill on first 10 tokens, then decode remaining 14 tokens one by one
                model.clear_kv_cache()
                prompt = seq[:, :10]
                mask = causal_mask(prompt.shape[1], prompt.device)
                h_final, h_early, _ = model._forward_core(prompt, mask=mask, use_cache=True)
                pf_logits = model._readout_logits(
                    h_final, h_early, mask=mask, use_cache=True,
                    loop_cd_alpha=0.0, loop_cd_mode="hidden", loops=num_loops,
                )
                assert torch.allclose(pf_logits, full_logits[:, :10, :], atol=1e-4), (
                    f"Prefill mismatch for kv_sharing={kv_sharing}, W={local_window}, L={num_loops}, "
                    f"max_diff={(pf_logits - full_logits[:, :10, :]).abs().max().item()}"
                )

                for pos in range(10, 24):
                    tok = seq[:, pos : pos + 1]
                    h_final, h_early, _ = model._forward_core(tok, mask=None, use_cache=True)
                    step_logits = model._readout_logits(
                        h_final, h_early, mask=None, use_cache=True,
                        loop_cd_alpha=0.0, loop_cd_mode="hidden", loops=num_loops,
                    )
                    max_diff = (step_logits[:, 0, :] - full_logits[:, pos, :]).abs().max().item()
                    assert max_diff < 1e-4, (
                        f"Decode mismatch at pos={pos} for kv_sharing={kv_sharing}, W={local_window}, "
                        f"L={num_loops}: max_diff={max_diff}"
                    )

                model.clear_kv_cache()


def test_kv_cache_memory_savings():
    """LPT shared KV should use strictly less KV memory than independent per-loop caches when seq_len > W."""
    torch.manual_seed(7)
    seq = torch.randint(0, SMALL_CFG["vocab_size"], (1, 48))

    m_shared = LoopedGPT(**SMALL_CFG, num_loops=3, kv_sharing=True, local_window=8).eval()
    m_indep = LoopedGPT(**SMALL_CFG, num_loops=3, kv_sharing=False, local_window=8).eval()

    with torch.no_grad():
        mask = causal_mask(seq.shape[1], seq.device)
        m_shared._forward_core(seq, mask=mask, use_cache=True)
        m_indep._forward_core(seq, mask=mask, use_cache=True)

        bytes_shared = m_shared.kv_cache_bytes()
        bytes_indep = m_indep.kv_cache_bytes()
        assert bytes_shared < bytes_indep, f"Expected shared ({bytes_shared}) < indep ({bytes_indep})"


def test_loop_cd_generation_modes():
    torch.manual_seed(11)
    model = LoopedGPT(**SMALL_CFG, num_loops=2, kv_sharing=True, local_window=8).eval()
    prompt = torch.randint(0, SMALL_CFG["vocab_size"], (1, 6))

    # Alpha=0 matches standard decode
    torch.manual_seed(99)
    g_std = model.generate(prompt, max_new_tokens=8, temperature=1.0, top_p=0.9, loop_cd_alpha=0.0)
    torch.manual_seed(99)
    g_cd0 = model.generate(prompt, max_new_tokens=8, temperature=1.0, top_p=0.9, loop_cd_alpha=0.0, loop_cd_mode="logits")
    assert torch.equal(g_std, g_cd0)

    # LoopCD-Hidden and LoopCD-Logits both produce valid sequences
    g_hidden = model.generate(prompt, max_new_tokens=8, temperature=0.8, top_p=0.9, loop_cd_alpha=0.3, loop_cd_mode="hidden")
    g_logits = model.generate(prompt, max_new_tokens=8, temperature=0.8, top_p=0.9, loop_cd_alpha=0.3, loop_cd_mode="logits")
    assert g_hidden.shape == (1, 14)
    assert g_logits.shape == (1, 14)

    # Dynamic inference loop override (trained at L=2, evaluated at L=3)
    g_l3 = model.generate(prompt, max_new_tokens=5, num_loops=3)
    assert g_l3.shape == (1, 11)


def test_checkpoint_save_load_new_and_legacy():
    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. Legacy baseline raw state_dict checkpoint
        base = GPT(**SMALL_CFG).eval()
        legacy_path = os.path.join(tmpdir, "legacy.pt")
        torch.save(base.state_dict(), legacy_path)
        loaded_base, meta_base = load_checkpoint(
            legacy_path, torch.device("cpu"), arch="baseline", model_config=SMALL_CFG
        )
        assert meta_base["arch"] == "baseline"
        x = torch.randint(0, SMALL_CFG["vocab_size"], (1, 10))
        with torch.no_grad():
            assert torch.allclose(base(x)[0], loaded_base(x)[0])

        # 2. Self-describing LoopedGPT checkpoint (auto-detected without passing arch/config!)
        loop_cfg = {**SMALL_CFG, "n_prelude": 2, "n_coda": 2, "num_loops": 2, "kv_sharing": True, "local_window": 8}
        looped = build_model("looped", loop_cfg).eval()
        looped_path = os.path.join(tmpdir, "looped.pt")
        torch.save(
            {"arch": "looped", "budget": "iso_flop", "model_config": loop_cfg, "state_dict": looped.state_dict()},
            looped_path,
        )
        loaded_looped, meta_looped = load_checkpoint(looped_path, torch.device("cpu"))
        assert meta_looped["arch"] == "looped"
        assert meta_looped["budget"] == "iso_flop"
        with torch.no_grad():
            assert torch.allclose(looped(x)[0], loaded_looped(x)[0])


def test_presets_and_iso_flop_math():
    base_m, base_t = get_experiment_config("baseline", "iso_token")
    loop_m, loop_tok_t = get_experiment_config("looped", "iso_token")
    _, loop_flop_t = get_experiment_config("looped", "iso_flop")
    _, l3_flop_t = get_experiment_config("looped_l3", "iso_flop")

    assert loop_tok_t["max_steps"] == base_t["max_steps"] == 130_000
    # 6 / 8 = 0.75 -> 97,500 steps
    assert loop_flop_t["max_steps"] == 97_500
    # 6 / 10 = 0.60 -> 78,000 steps
    assert l3_flop_t["max_steps"] == 78_000

    # Verify stored unique parameter parity (~74M, reinjection adds <0.02%)
    m_base = build_model("baseline", base_m)
    m_loop = build_model("looped", loop_m)
    u_base = sum(p.numel() for p in set(m_base.parameters()))
    u_loop = sum(p.numel() for p in set(m_loop.parameters()))
    overhead_pct = (u_loop - u_base) / u_base * 100.0
    assert 0.0 < overhead_pct < 0.05, f"Unexpected parameter overhead: {overhead_pct:.4f}%"
    print(f"Verified parameter parity: baseline={u_base/1e6:.3f}M, looped={u_loop/1e6:.3f}M (+{overhead_pct:.4f}%)")


def test_moe_bias_bounded_at_large_batch():
    """Sign-based bias update must stay bounded regardless of batch size (preventing router collapse)."""
    torch.manual_seed(123)
    model = LoopedGPT(**SMALL_CFG, num_loops=2, kv_sharing=True, local_window=8)
    model.train()
    x = torch.randint(0, SMALL_CFG["vocab_size"], (32, 32))
    for _ in range(25):
        model(x)
    for i, block in enumerate(model.blocks):
        bias = block.moe.moe_model.router.expert_bias
        bias_range = (bias.max() - bias.min()).item()
        # With sign update (step 0.001) x 25 steps x <= 2 loops, range must be <= 0.105
        assert bias_range <= 0.11, f"Block {i} expert_bias exploded: range={bias_range:.4f}"


if __name__ == "__main__":
    test_baseline_backward_compatibility()
    test_looped_forward_backward_and_gradients()
    test_kv_cache_exact_equivalence()
    test_kv_cache_memory_savings()
    test_loop_cd_generation_modes()
    test_checkpoint_save_load_new_and_legacy()
    test_presets_and_iso_flop_math()
    test_moe_bias_bounded_at_large_batch()
    print("ALL TESTS PASSED!")
