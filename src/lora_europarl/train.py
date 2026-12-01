import torch

from .data import train_fi, train_fr, train_it
from .data import test_fi, test_fr, test_it
from .model import Transformer


if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Training on {device}')

    model = Transformer()
    # loss_fn = torch.nn.
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)

    def train_one_epoch(training_loader):

        avg_loss = 0.0
        for i, data in enumerate(training_loader):
            (source, source_mask,
             target, target_mask) = data

            optimizer.zero_grad()
            output = model(source,
                           source_mask,
                           target,
                           target_mask)

            # loss = loss_fn(output, target)
            # loss.backward()

            optimizer.step()

            # avg_loss += loss.item() * outputs.shape[0]

        return avg_loss / len(training_loader.dataset)

    # epoch_number = 0
    # EPOCHS = 2
    # for epoch in range(EPOCHS):
    #     print(f'EPOCH {epoch_number + 1}:')

    model.train(True)
    (source, source_mask,
     target, target_mask) = next(iter(train_fr))
    output = model(source,
                   source_mask,
                   target,
                   target_mask)
    #     avg_loss = train_one_epoch(train_fr)
