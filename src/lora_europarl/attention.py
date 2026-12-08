import math
import torch
import torch.nn as nn


class Attention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()

        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.lin_q = nn.Linear(embed_dim, embed_dim)
        self.lin_k = nn.Linear(embed_dim, embed_dim)
        self.lin_v = nn.Linear(embed_dim, embed_dim)

        self.lin_o = nn.Linear(embed_dim, embed_dim)

    def forward(self, senders, receivers, batch_mask, causal_mask=torch.tensor(False)):
        # senders -> [B, N, D]
        # receivers -> [B, M, D]
        # b_m -> [B, N]
        # c_m -> [M, N]
        batch_dim, _, embed_dim = receivers.shape

        Q = self.lin_q(receivers).reshape(batch_dim, receivers.shape[1], self.num_heads, self.head_dim).transpose(1, 2)
        K = self.lin_k(senders).reshape(batch_dim, senders.shape[1], self.num_heads, self.head_dim).transpose(1, 2)
        V = self.lin_v(senders).reshape(batch_dim, senders.shape[1], self.num_heads, self.head_dim).transpose(1, 2)

        # Q -> [B, H, M, HD]
        # K -> [B, H, N, HD]
        scores = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(self.head_dim)
        if causal_mask.any():
            # b_m -> [B, 1, 1, N]
            # c_m -> [1, 1, M, N]
            mask = causal_mask[None, None, :, :] & batch_mask[:, None, None, :]
        else:
            mask = batch_mask[:, None, None, :]
        scores.masked_fill_(~mask, float('-inf'))
        weights = nn.functional.softmax(scores, dim=-1)

        # weights -> [B, H, M, N]
        # V -> [B, H, N, HD]
        receivers = torch.matmul(weights, V).transpose(1, 2).reshape(batch_dim, receivers.shape[1], embed_dim)

        return self.lin_o(receivers)
