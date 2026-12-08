import torch  

import torch.nn as nn

from .data import enc
from .blocks import EncoderBlock, DecoderBlock

def positional_encoding(pos: torch.Tensor,
                        embed_dim: int = 512):
    i = torch.arange(embed_dim // 2, device=pos.device)[None, :]
    freqs = pos[:, None] / pow(10000, 2 * i / embed_dim)
    return torch.cat([torch.sin(freqs), torch.cos(freqs)], dim=1)

class Transformer(nn.Module):
    def __init__(self,
                 num_blocks: int = 6,
                 embed_dim: int = 512,
                 num_heads: int = 8):
        super().__init__()

        self.embed_dim = embed_dim

        self.embedding_in = nn.Embedding(enc.n_vocab, embed_dim)
        self.embedding_out = nn.Embedding(enc.n_vocab, embed_dim)

        self.encoder_blocks, self.decoder_blocks = nn.ModuleList([]), nn.ModuleList([])
        for n in range(num_blocks):
            self.encoder_blocks.append(EncoderBlock(embed_dim, num_heads))
            self.decoder_blocks.append(DecoderBlock(embed_dim, num_heads))

        self.linear = nn.Linear(embed_dim, enc.n_vocab)
        # self.activation = nn.Softmax(dim=-1)

    def forward(self, src, src_mask, tgt, tgt_mask):
        src_h = self.embedding_in(src) + positional_encoding(
            torch.arange(src.shape[1], device=src.device),
            embed_dim=self.embed_dim
        )[None, :, :]
        tgt_h = self.embedding_out(tgt) + positional_encoding(
            torch.arange(tgt.shape[1], device=tgt.device),
            embed_dim=self.embed_dim
        )[None, :, :]

        # Encoder
        for encoder_block in self.encoder_blocks:
            src_h = encoder_block(src_h, src_mask)

        # Decoder
        for decoder_block in self.decoder_blocks:
            tgt_h = decoder_block(tgt_h, tgt_mask, src_h, src_mask)

        # out = self.activation(self.linear(tgt_h))
        out = self.linear(tgt_h)

        return out
