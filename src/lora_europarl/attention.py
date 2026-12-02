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

    def forward(self, x, mask):
        # x -> [B, N, D]
        # m -> [B, N]
        batch_dim, num_samples, embed_dim = x.shape[0]

        Q = self.lin_q(x).reshape(batch_dim, num_samples, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.lin_k(x).reshape(batch_dim, num_samples, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.lin_v(x).reshape(batch_dim, num_samples, self.num_heads, self.head_dim).transpose(1, 2)

        # Q -> [B, H, N, HD]
        # K -> [B, H, N, HD]
        scores = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(embed_dim)
        scores.masked_fill_(~mask[:, None, None, :], float('-inf'))
        weights = nn.Softmax(scores, dim=-1)

        # weights -> [B, H, N, N]
        # V -> [B, H, N, HD]
        x = torch.matmul(weights, V).transpose(1, 2).reshape(batch_dim, num_samples, embed_dim)

        return self.lin_o(x)
