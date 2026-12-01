import torch
import torch.nn as nn
import torch.nn.functional as F


class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, d_k, max_seq_len=2048, base=10000.0, device=None):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, d_k, 2, device=device).float() / d_k))
        self.register_buffer('inv_freq', inv_freq)
        self._build_cache(max_seq_len, device)

    def _build_cache(self, seq_len, device):
        t = torch.arange(seq_len, device=device).float()
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer('cos_cached', emb.cos())
        self.register_buffer('sin_cached', emb.sin())

    def forward(self, seq_len, offset=0):
        return (self.cos_cached[offset:offset + seq_len],
                self.sin_cached[offset:offset + seq_len])


def apply_rope(x, cos, sin):
    d_half = x.shape[-1] // 2
    x1 = x[..., :d_half]
    x2 = x[..., d_half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos.unsqueeze(0).unsqueeze(0) + rotated * sin.unsqueeze(0).unsqueeze(0)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads, max_seq_len=2048, device=None):
        super().__init__()
        self.d_model = d_model
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads

        self.q_norm = nn.RMSNorm(self.d_k)
        self.k_norm = nn.RMSNorm(self.d_k)

        self.query_linear = nn.Linear(d_model, d_model, device=device)
        self.key_linear = nn.Linear(d_model, n_kv_heads * self.d_k, device=device)
        self.value_linear = nn.Linear(d_model, n_kv_heads * self.d_k, device=device)
        self.out_proj = nn.Linear(d_model, d_model, device=device)

        self.rope = RotaryPositionalEmbedding(self.d_k, max_seq_len, device=device)

        self.k_cache = None
        self.v_cache = None
        # Per-loop caches used by LoopedGPT:
        # - When kv_sharing=True: loop 0 uses (k_cache, v_cache) as global shared memory;
        #   loops >= 1 store rolling local windows in local_k_caches[loop_idx].
        # - When kv_sharing=False: each loop stores its own full cache in loop_k_caches[loop_idx].
        self.local_k_caches = {}
        self.local_v_caches = {}
        self.loop_k_caches = {}
        self.loop_v_caches = {}

    def clear_cache(self):
        self.k_cache = None
        self.v_cache = None
        self.local_k_caches.clear()
        self.local_v_caches.clear()
        self.loop_k_caches.clear()
        self.loop_v_caches.clear()

    def kv_cache_bytes(self):
        total = 0
        if self.k_cache is not None:
            total += self.k_cache.numel() * self.k_cache.element_size()
            total += self.v_cache.numel() * self.v_cache.element_size()
        for k, v in zip(self.local_k_caches.values(), self.local_v_caches.values()):
            total += k.numel() * k.element_size() + v.numel() * v.element_size()
        for k, v in zip(self.loop_k_caches.values(), self.loop_v_caches.values()):
            total += k.numel() * k.element_size() + v.numel() * v.element_size()
        return total

    @staticmethod
    def _build_shared_local_mask(seq_len, local_window, device):
        """Boolean mask of shape (seq_len, 2 * seq_len) for [shared_causal | local_sliding_window]."""
        causal = torch.tril(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool))
        if local_window >= seq_len:
            local = causal
        else:
            local = torch.triu(causal, diagonal=-(local_window - 1))
        return torch.cat([causal, local], dim=-1)

    def forward(
        self,
        x,
        mask=None,
        use_cache=False,
        loop_idx=0,
        shared_kv=None,
        kv_sharing=False,
        local_window=32,
        return_kv=False,
    ):
        B, seq_len, _ = x.shape

        q = self.query_linear(x).view(B, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        q = self.q_norm(q)

        # Shared-KV path for loops >= 1 (LPT: read loop-0 shared KV + short local sliding-window KV)
        if kv_sharing and loop_idx > 0:
            if use_cache:
                assert self.k_cache is not None and self.v_cache is not None, (
                    "Loop 0 must populate the shared KV cache before loops >= 1 run."
                )
                k_shared, v_shared = self.k_cache, self.v_cache
                # Loop 0 already appended `seq_len` positions to the shared cache.
                offset = k_shared.shape[2] - seq_len
            else:
                assert shared_kv is not None, "shared_kv from loop 0 is required when kv_sharing=True."
                k_shared, v_shared = shared_kv
                offset = 0

            cos, sin = self.rope(seq_len, offset)
            q = apply_rope(q, cos, sin)

            if local_window > 0:
                k_loc = self.key_linear(x).view(B, seq_len, self.n_kv_heads, self.d_k).transpose(1, 2)
                v_loc = self.value_linear(x).view(B, seq_len, self.n_kv_heads, self.d_k).transpose(1, 2)
                k_loc = self.k_norm(k_loc)
                k_loc = apply_rope(k_loc, cos, sin)

                if use_cache:
                    prev_k = self.local_k_caches.get(loop_idx)
                    prev_v = self.local_v_caches.get(loop_idx)
                    if prev_k is not None:
                        k_loc_full = torch.cat([prev_k, k_loc], dim=2)
                        v_loc_full = torch.cat([prev_v, v_loc], dim=2)
                    else:
                        k_loc_full, v_loc_full = k_loc, v_loc

                    # Keep only the rolling local window for subsequent decode steps.
                    self.local_k_caches[loop_idx] = k_loc_full[:, :, -local_window:, :].detach()
                    self.local_v_caches[loop_idx] = v_loc_full[:, :, -local_window:, :].detach()

                    if seq_len == 1:
                        # Single-token decode: shared cache covers 0..t, trimmed local cache covers max(0, t-W+1)..t.
                        k_eff = torch.cat([k_shared, self.local_k_caches[loop_idx]], dim=2)
                        v_eff = torch.cat([v_shared, self.local_v_caches[loop_idx]], dim=2)
                        attn_mask = None
                    else:
                        # Prefill (seq_len > 1): attend jointly to shared causal + local sliding window.
                        k_eff = torch.cat([k_shared, k_loc_full], dim=2)
                        v_eff = torch.cat([v_shared, v_loc_full], dim=2)
                        attn_mask = self._build_shared_local_mask(seq_len, local_window, x.device)
                else:
                    k_eff = torch.cat([k_shared, k_loc], dim=2)
                    v_eff = torch.cat([v_shared, v_loc], dim=2)
                    attn_mask = self._build_shared_local_mask(seq_len, local_window, x.device)
            else:
                # Pure shared KV (local_window == 0): reuse loop-0 KV with zero extra cache.
                k_eff, v_eff = k_shared, v_shared
                attn_mask = None if (use_cache and seq_len == 1) else (
                    mask if mask is not None else causal_mask(seq_len, x.device)
                )

            r_k = torch.repeat_interleave(k_eff, self.n_rep, dim=1)
            r_v = torch.repeat_interleave(v_eff, self.n_rep, dim=1)
            attn_out = F.scaled_dot_product_attention(
                q, r_k, r_v,
                attn_mask=attn_mask,
                is_causal=False,
            )
            out = self.out_proj(attn_out.transpose(1, 2).contiguous().view(B, seq_len, self.d_model))
            return (out, None) if return_kv else out

        # Standard path (baseline GPT, prelude/coda blocks, loop 0, or non-shared per-loop KV)
        k = self.key_linear(x).view(B, seq_len, self.n_kv_heads, self.d_k).transpose(1, 2)
        v = self.value_linear(x).view(B, seq_len, self.n_kv_heads, self.d_k).transpose(1, 2)
        k = self.k_norm(k)

        use_per_loop_cache = (not kv_sharing) and (loop_idx > 0)
        if use_cache:
            if use_per_loop_cache:
                prev_k = self.loop_k_caches.get(loop_idx)
                prev_v = self.loop_v_caches.get(loop_idx)
            else:
                prev_k = self.k_cache
                prev_v = self.v_cache
            offset = prev_k.shape[2] if prev_k is not None else 0
        else:
            prev_k = prev_v = None
            offset = 0

        cos, sin = self.rope(seq_len, offset)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if use_cache:
            if prev_k is not None:
                k = torch.cat([prev_k, k], dim=2)
                v = torch.cat([prev_v, v], dim=2)
            if use_per_loop_cache:
                self.loop_k_caches[loop_idx] = k.detach()
                self.loop_v_caches[loop_idx] = v.detach()
            else:
                self.k_cache = k.detach()
                self.v_cache = v.detach()

        r_k = torch.repeat_interleave(k, self.n_rep, dim=1)
        r_v = torch.repeat_interleave(v, self.n_rep, dim=1)

        attn_out = F.scaled_dot_product_attention(
            q, r_k, r_v,
            attn_mask=mask,
            is_causal=(mask is None and not use_cache),
        )

        out = self.out_proj(attn_out.transpose(1, 2).contiguous().view(B, seq_len, self.d_model))
        if return_kv:
            return out, (k, v)
        return out


def causal_mask(seq_len, device):
    return torch.tril(torch.ones(seq_len, seq_len, device=device)).bool()
