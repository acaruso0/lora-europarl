import torch
import torch.nn as nn

from typing import Callable, List


class MLP(nn.Module):
    def __init__(self,
                 input_dim: int,
                 hidden_dims: List,
                 output_dim: int,
                 activation: Callable[[], nn.Module] = nn.LeakyReLU,
                 last_bias: bool = True):
        super().__init__()

        layers = []
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(activation())
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, output_dim, bias=last_bias))

        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)
