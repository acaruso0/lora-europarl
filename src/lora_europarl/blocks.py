import torch
import torch.nn as nn

from .attention import Attention
from .mlp import MLP

class EncoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.self_attention = Attention(embed_dim, num_heads)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, [4*embed_dim, 4*embed_dim], embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, src, src_mask):
        src = self.norm1(src + self.self_attention(src, src, src_mask))
        src = self.norm2(src + self.mlp(src))

        return src

class DecoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.self_attention = Attention(embed_dim, num_heads)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.cross_attention = Attention(embed_dim, num_heads)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, [4*embed_dim, 4*embed_dim], embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)

    def forward(self, tgt, tgt_mask, src, src_mask):
        causal_mask = torch.tril(torch.ones(tgt.shape[1], tgt.shape[1], dtype=torch.bool, device=tgt.device))
        tgt = self.norm1(tgt + self.self_attention(tgt, tgt, tgt_mask, causal_mask=causal_mask))
        tgt = self.norm2(tgt + self.cross_attention(src, tgt, src_mask))
        tgt = self.norm3(tgt + self.mlp(tgt))

        return tgt
