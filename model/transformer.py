import torch.nn as nn

from .attention import MultiHeadAttention
from .moe import ShareExpertMoE


class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, n_kv_heads, d_ff, n_expert, max_seq_len=512):
        super().__init__()

        self.mha = MultiHeadAttention(d_model, num_heads, n_kv_heads, max_seq_len=max_seq_len)
        self.moe = ShareExpertMoE(2, d_model, d_ff, n_expert, 2)

        self.norm1 = nn.RMSNorm(d_model)
        self.norm2 = nn.RMSNorm(d_model)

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
        attn_result = self.mha(
            self.norm1(x),
            mask=mask,
            use_cache=use_cache,
            loop_idx=loop_idx,
            shared_kv=shared_kv,
            kv_sharing=kv_sharing,
            local_window=local_window,
            return_kv=return_kv,
        )
        if return_kv:
            attn_out, kv = attn_result
        else:
            attn_out = attn_result
            kv = None
        x = x + attn_out

        ffn_output, _ = self.moe(self.norm2(x))
        x = x + ffn_output

        if return_kv:
            return x, kv
        return x
