import torch
import torch.nn as nn

from .data import train_fi, train_fr, train_it
from .data import test_fi, test_fr, test_it
from .model import Transformer


if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Training on {device}')

    model = Transformer(num_blocks=6,
                        embed_dim=512,
                        num_heads=8).to(device)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, fused=True)

    def train_one_epoch(training_loader):

        n_tokens_epoch = 0
        avg_loss = 0.0
        for i, data in enumerate(training_loader):
            (source, source_mask,
             target, target_mask) = data

            (source, source_mask,
             target, target_mask) = (source.to(device), source_mask.to(device),
                                     target.to(device), target_mask.to(device))

            optimizer.zero_grad()

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                output = model(source,
                               source_mask,
                               target[:, :-1],
                               target_mask[:, :-1]).transpose(-1, -2)

                labels = target.masked_fill(~target_mask, -100)[:, 1:]

                loss = loss_fn(output, labels)

            loss.backward()

            optimizer.step()

            n_tokens_batch = target_mask[:, 1:].sum().item()
            avg_loss += loss.item() * n_tokens_batch
            n_tokens_epoch += n_tokens_batch

        return avg_loss / n_tokens_epoch

    epoch_number = 0
    EPOCHS = 2
    for epoch in range(EPOCHS):
        print(f'EPOCH {epoch_number + 1}:')

        model.train(True)
        avg_loss = train_one_epoch(train_fr)

        epoch_number += 1
