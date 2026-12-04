import torch  

import torch.nn as nn

from .data import enc
from .blocks import EncoderBlock, DecoderBlock

def positional_encoding(pos):
    i = torch.arange(256)[None, :]
    freqs = pos[:, None] / pow(10000, 2 * i / 512)
    return torch.cat([torch.sin(freqs), torch.cos(freqs)], dim=1)

class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        num_blocks = 6  # goes in init

        self.embedding_in = nn.Embedding(enc.n_vocab, 512)
        self.embedding_out = nn.Embedding(enc.n_vocab, 512)

        self.encoder_blocks, self.decoder_blocks = nn.ModuleList([]), nn.ModuleList([])
        for n in range(num_blocks):
            self.encoder_blocks.append(EncoderBlock(512, 8))
            self.decoder_blocks.append(DecoderBlock(512, 8))

        self.linear = nn.Linear(512, enc.n_vocab)
        # self.activation = nn.Softmax(dim=-1)

    def forward(self, src, src_mask, tgt, tgt_mask):
        src_h = self.embedding_in(src) + positional_encoding(torch.arange(src.shape[0]))[:, None, :]  # add device
        tgt_h = self.embedding_out(tgt) + positional_encoding(torch.arange(tgt.shape[0]))[:, None, :]  # add device

        # Encoder
        for encoder_block in self.encoder_blocks:
            src_h = encoder_block(src_h, src_mask)

        # Decoder
        for decoder_block in self.decoder_blocks:
            tgt_h = decoder_block(tgt_h, tgt_mask, src_h, src_mask)

        # out = self.activation(self.linear(tgt_h))
        out = self.linear(tgt_h)

        return out
