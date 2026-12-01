import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import causal_mask
from .transformer import TransformerBlock


class NormalizedLoopReinjection(nn.Module):
    """Normalized embedding re-injection between loops (Meta arXiv:2610.40325, Sec. 3.4).

    Separately RMS-normalizes the raw token embedding `e` and the recurrent hidden
    state `h` from the preceding loop, then mixes them with a lightweight gate:
        b = g * RMSNorm(e) + (1 - g) * RMSNorm(h)
    """

    def __init__(self, d_model, gate_type="rank8", rank=8):
        super().__init__()
        self.d_model = d_model
        self.gate_type = gate_type
        self.norm_e = nn.RMSNorm(d_model)
        self.norm_h = nn.RMSNorm(d_model)

        if gate_type == "rank8":
            self.gate_down = nn.Linear(2 * d_model, rank, bias=False)
            self.gate_up = nn.Linear(rank, d_model, bias=True)
            nn.init.normal_(self.gate_down.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.gate_up.weight)
            nn.init.zeros_(self.gate_up.bias)
        elif gate_type == "fixed":
            self.gate_down = None
            self.gate_up = None
        else:
            raise ValueError(f"Unsupported gate_type: {gate_type!r}. Use 'rank8' or 'fixed'.")

        self.last_gate_mean = None

    def forward(self, e, h):
        e_norm = self.norm_e(e)
        h_norm = self.norm_h(h)

        if self.gate_type == "fixed":
            self.last_gate_mean = None
            return 0.5 * e_norm + 0.5 * h_norm

        gate_in = torch.cat([e_norm, h_norm], dim=-1)
        g = torch.sigmoid(self.gate_up(self.gate_down(gate_in)))
        # Keep as detached 0-D tensor to avoid torch.compile graph breaks / GPU syncs in forward()
        self.last_gate_mean = g.detach().mean()
        return g * e_norm + (1.0 - g) * h_norm


def _compute_routing_divergence(sel_prev, sel_curr):
    """Fraction of top-k expert selections that changed between two loops (0-D tensor in [0, 1])."""
    matches = (sel_curr.unsqueeze(-1) == sel_prev.unsqueeze(-2)).any(dim=-1)
    return 1.0 - matches.float().mean()


class LoopedGPT(nn.Module):
    """Middle-Stack Looped MoE Transformer.

    Combines:
    - Middle-stack looping (Meta arXiv:2610.40325): prelude blocks run once,
      core middle blocks loop `num_loops` times, coda blocks run once.
    - Normalized embedding re-injection with rank-8 linear gate (Meta arXiv:2610.40325).
    - LPT-style shared KV memory (loop 0 writes global KV; loops >= 1 read loop-0 KV
      plus a short causal sliding-window local KV).
    - Optional multi-loop auxiliary CE supervision and training-free LoopCD decoding
      (LoopCD-Hidden or LoopCD-Logits).
    """

    def __init__(
        self,
        vocab_size,
        d_model=384,
        num_heads=6,
        n_kv_heads=3,
        num_layers=6,
        d_ff=None,
        max_seq_len=256,
        n_expert=8,
        n_prelude=None,
        n_coda=None,
        num_loops=2,
        kv_sharing=True,
        local_window=32,
        reinjection_gate="rank8",
        reinjection_rank=8,
        loop_aux_weight=0.0,
    ):
        super().__init__()

        if d_ff is None:
            d_ff = int(4 * d_model * 2 / 3)
            d_ff = ((d_ff + 255) // 256) * 256

        if n_prelude is None:
            n_prelude = num_layers // 3
        if n_coda is None:
            n_coda = num_layers // 3
        n_loop_layers = num_layers - n_prelude - n_coda
        if n_loop_layers <= 0:
            raise ValueError(
                f"num_layers ({num_layers}) must be greater than n_prelude ({n_prelude}) + n_coda ({n_coda})."
            )
        if num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {num_loops}.")

        self.max_seq_len = max_seq_len
        self.num_layers = num_layers
        self.n_prelude = n_prelude
        self.n_loop_layers = n_loop_layers
        self.n_coda = n_coda
        self.num_loops = num_loops
        self.kv_sharing = kv_sharing
        self.local_window = local_window
        self.reinjection_gate = reinjection_gate
        self.reinjection_rank = reinjection_rank
        self.loop_aux_weight = loop_aux_weight

        self.token_embedding = nn.Embedding(vocab_size, d_model)

        # Keep a single flat ModuleList `self.blocks` so parameter/MoE inspection tools
        # work seamlessly across both baseline GPT and LoopedGPT.
        rope_max_len = max(max_seq_len, 512)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, n_kv_heads, d_ff, n_expert, max_seq_len=rope_max_len)
            for _ in range(num_layers)
        ])

        self.reinjection = NormalizedLoopReinjection(
            d_model,
            gate_type=reinjection_gate,
            rank=reinjection_rank,
        )

        self.ln_f = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

        self._last_loop_metrics = {}

        self.apply(self._init_weights)
        self._init_residual_scaling()
        # Re-zero the reinjection gate projection after generic linear init so
        # initial gate starts cleanly at 0.5.
        if self.reinjection.gate_up is not None:
            nn.init.zeros_(self.reinjection.gate_up.weight)
            nn.init.zeros_(self.reinjection.gate_up.bias)

    @property
    def effective_layers(self):
        return self.n_prelude + self.num_loops * self.n_loop_layers + self.n_coda

    @property
    def prelude_blocks(self):
        return self.blocks[: self.n_prelude]

    @property
    def core_blocks(self):
        return self.blocks[self.n_prelude : self.n_prelude + self.n_loop_layers]

    @property
    def coda_blocks(self):
        return self.blocks[self.n_prelude + self.n_loop_layers :]

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            if module.weight.shape[0] > module.weight.shape[1]:
                nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5))
            else:
                nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _init_residual_scaling(self):
        scale = (2 * self.effective_layers) ** -0.5
        for block in self.blocks:
            nn.init.normal_(block.mha.out_proj.weight, mean=0.0, std=0.02 * scale)
            for expert in block.moe.moe_model.experts:
                nn.init.normal_(expert.w3.weight, mean=0.0, std=0.02 * scale)
            for expert in block.moe.shared_experts:
                nn.init.normal_(expert.w3.weight, mean=0.0, std=0.02 * scale)

    def _run_coda(self, x, mask=None, use_cache=False, loop_idx=0):
        aux_losses = []
        for block in self.coda_blocks:
            x = block(x, mask=mask, use_cache=use_cache, loop_idx=loop_idx, kv_sharing=False)
            aux_losses.append(block.moe.aux_loss)
        return x, aux_losses

    def _forward_core(self, idx, mask=None, use_cache=False, num_loops=None):
        loops = self.num_loops if num_loops is None else num_loops
        e = self.token_embedding(idx)
        x = e

        aux_losses = []

        # 1. Prelude (executed once)
        for block in self.prelude_blocks:
            x = block(x, mask=mask, use_cache=use_cache)
            aux_losses.append(block.moe.aux_loss)

        # 2. Middle-Stack Core (looped `loops` times)
        shared_kvs = [None] * self.n_loop_layers
        prev_loop_experts = [None] * self.n_loop_layers
        divergence_per_block = [[] for _ in range(self.n_loop_layers)]
        gate_means = []
        h_early = None

        for loop_idx in range(loops):
            if loop_idx > 0:
                x = self.reinjection(e, x)
                if self.reinjection.last_gate_mean is not None:
                    gate_means.append(self.reinjection.last_gate_mean)

            for core_i, block in enumerate(self.core_blocks):
                need_return_kv = self.kv_sharing and (loop_idx == 0) and (not use_cache)
                shared_kv = shared_kvs[core_i] if (self.kv_sharing and loop_idx > 0 and not use_cache) else None

                result = block(
                    x,
                    mask=mask,
                    use_cache=use_cache,
                    loop_idx=loop_idx,
                    shared_kv=shared_kv,
                    kv_sharing=self.kv_sharing,
                    local_window=self.local_window,
                    return_kv=need_return_kv,
                )
                if need_return_kv:
                    x, kv = result
                    shared_kvs[core_i] = kv
                else:
                    x = result

                aux_losses.append(block.moe.aux_loss)

                curr_sel = block.moe.last_selected_experts
                if prev_loop_experts[core_i] is not None and curr_sel is not None:
                    div = _compute_routing_divergence(prev_loop_experts[core_i], curr_sel)
                    divergence_per_block[core_i].append(div)
                prev_loop_experts[core_i] = curr_sel

            if loop_idx == 0:
                h_early = x

        # Record detached 0-D tensors for W&B / evaluation (converted to floats lazily in get_loop_metrics)
        metrics = {}
        all_divs = []
        for core_i, divs in enumerate(divergence_per_block):
            if divs:
                mean_div = sum(divs) / len(divs)
                block_idx = self.n_prelude + core_i
                metrics[f"loop/block_{block_idx}_routing_divergence"] = mean_div
                all_divs.append(mean_div)
        if all_divs:
            metrics["loop/routing_divergence_avg"] = sum(all_divs) / len(all_divs)
        if gate_means:
            metrics["loop/gate_mean"] = sum(gate_means) / len(gate_means)
        elif loops > 1:
            metrics["loop/gate_mean"] = 0.5
        self._last_loop_metrics = metrics

        return x, h_early, aux_losses

    def forward(self, idx, targets=None, num_loops=None):
        _, seq_len = idx.shape
        mask = causal_mask(seq_len, idx.device)

        h_final, h_early, aux_losses = self._forward_core(
            idx, mask=mask, use_cache=False, num_loops=num_loops
        )

        # 3. Coda (executed once on the final loop state)
        x, coda_aux = self._run_coda(h_final, mask=mask, use_cache=False)
        aux_losses.extend(coda_aux)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            ce_loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )
            z_loss = 1e-4 * (torch.logsumexp(logits, dim=-1) ** 2).mean()
            loss = ce_loss + z_loss

            # Normalize total MoE aux_loss to baseline's `num_layers` scale so the 0.01 weight
            # has the same relative strength regardless of `num_loops`.
            mean_aux_loss = sum(aux_losses) * (self.num_layers / len(aux_losses))
            loss = loss + 0.01 * mean_aux_loss

            # Optional auxiliary CE supervision on loop-0 exit (helps retention & LoopCD)
            loops = self.num_loops if num_loops is None else num_loops
            if self.loop_aux_weight > 0.0 and loops > 1 and h_early is not None:
                early_coda, _ = self._run_coda(h_early, mask=mask, use_cache=False)
                early_logits = self.lm_head(self.ln_f(early_coda))
                early_ce = F.cross_entropy(
                    early_logits.view(-1, early_logits.size(-1)),
                    targets.view(-1),
                )
                loss = loss + self.loop_aux_weight * early_ce

        return logits, loss

    @torch.no_grad()
    def loop_cd_logits(self, idx, loop_cd_alpha=0.0, loop_cd_mode="hidden", num_loops=None):
        """Full-sequence logits with LoopCD applied (no KV cache), for scoring/eval.

        With loop_cd_alpha == 0 (or a single loop) this matches `forward(idx)[0]`.
        """
        loops = self.num_loops if num_loops is None else num_loops
        mask = causal_mask(idx.shape[1], idx.device)
        h_final, h_early, _ = self._forward_core(idx, mask=mask, use_cache=False, num_loops=loops)
        return self._readout_logits(
            h_final, h_early, mask=mask, use_cache=False,
            loop_cd_alpha=loop_cd_alpha, loop_cd_mode=loop_cd_mode, loops=loops,
        )

    def get_loop_metrics(self):
        return {
            k: (v.item() if isinstance(v, torch.Tensor) else float(v))
            for k, v in self._last_loop_metrics.items()
        }

    def clear_kv_cache(self):
        for block in self.blocks:
            block.mha.clear_cache()

    def kv_cache_bytes(self):
        return sum(block.mha.kv_cache_bytes() for block in self.blocks)

    def _readout_logits(self, h_final, h_early, mask, use_cache, loop_cd_alpha, loop_cd_mode, loops):
        if loop_cd_alpha > 0.0 and loops > 1 and h_early is not None:
            if loop_cd_mode == "hidden":
                # LoopCD-Hidden: extrapolate iterative refinement delta before coda (0 extra FLOPs)
                h_cd = h_final + loop_cd_alpha * (h_final - h_early)
                x, _ = self._run_coda(h_cd, mask=mask, use_cache=use_cache, loop_idx=0)
                return self.lm_head(self.ln_f(x))
            elif loop_cd_mode == "logits":
                # LoopCD-Logits: contrast final-loop logits against loop-0 logits
                x_final, _ = self._run_coda(h_final, mask=mask, use_cache=use_cache, loop_idx=0)
                x_early, _ = self._run_coda(h_early, mask=mask, use_cache=use_cache, loop_idx=1)
                logits_final = self.lm_head(self.ln_f(x_final))
                logits_early = self.lm_head(self.ln_f(x_early))
                return logits_final + loop_cd_alpha * (logits_final - logits_early)
            else:
                raise ValueError(f"Unsupported loop_cd_mode: {loop_cd_mode!r}. Use 'hidden' or 'logits'.")

        x, _ = self._run_coda(h_final, mask=mask, use_cache=use_cache, loop_idx=0)
        return self.lm_head(self.ln_f(x))

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens,
        temperature=1.0,
        top_p=0.9,
        eos_token_id=None,
        loop_cd_alpha=0.0,
        loop_cd_mode="hidden",
        num_loops=None,
    ):
        self.clear_kv_cache()
        loops = self.num_loops if num_loops is None else num_loops

        # Prefill
        mask = causal_mask(idx.shape[1], idx.device)
        h_final, h_early, _ = self._forward_core(idx, mask=mask, use_cache=True, num_loops=loops)
        logits = self._readout_logits(
            h_final, h_early, mask=mask, use_cache=True,
            loop_cd_alpha=loop_cd_alpha, loop_cd_mode=loop_cd_mode, loops=loops,
        )
        idx_next = self._sample(logits[:, -1, :], temperature, top_p)
        idx = torch.cat([idx, idx_next], dim=1)

        # Autoregressive decode
        for _ in range(max_new_tokens - 1):
            h_final, h_early, _ = self._forward_core(idx_next, mask=None, use_cache=True, num_loops=loops)
            logits = self._readout_logits(
                h_final, h_early, mask=None, use_cache=True,
                loop_cd_alpha=loop_cd_alpha, loop_cd_mode=loop_cd_mode, loops=loops,
            )
            idx_next = self._sample(logits[:, -1, :], temperature, top_p)
            idx = torch.cat([idx, idx_next], dim=1)

            if eos_token_id is not None and (idx_next == eos_token_id).any():
                break

        self.clear_kv_cache()
        return idx

    def _sample(self, logits, temperature, top_p):
        logits = logits / temperature
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        sorted_mask = cumulative_probs - F.softmax(sorted_logits, dim=-1) >= top_p
        sorted_logits[sorted_mask] = torch.finfo(sorted_logits.dtype).min

        probs = F.softmax(sorted_logits, dim=-1)
        sampled_index = torch.multinomial(probs, num_samples=1)
        return torch.gather(sorted_indices, -1, sampled_index)
