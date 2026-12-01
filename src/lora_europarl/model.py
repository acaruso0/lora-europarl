import torch  

import torch.nn as nn

from .data import enc

def positional_encoding(pos):
    i = torch.arange(256)[None, :]
    freqs = pos[:, None] / pow(10000, 2 * i / 512)
    return torch.cat([torch.sin(freqs), torch.cos(freqs)], dim=1)

class Transformer(nn.Module):
    def __init__(self):
        super().__init__()

        self.embedding = nn.Embedding(enc.n_vocab, 512)

    def forward(self, src, src_mask, tgt, tgt_mask):
        h = self.embedding(src) + positional_encoding(torch.arange(src.shape[0]))[:, None, :]

        return h
