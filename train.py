"""Train the CNN on MNIST and save the best version to model.pt.

Run:  python train.py
"""
import json
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from model import MODEL_PATH, DigitCNN

EPOCHS = 12          # full passes over the training data
BATCH_SIZE = 128     # images per weight update
MAX_LR = 3e-3        # peak learning rate (how big each update step is)
VAL_SIZE = 5000      # images held out to choose the best epoch


def get_loaders():
    # Augmentation: random small distortions so the model sees "messy" handwriting
    # (tilted, off-center, bigger/smaller, slanted). Only applied to training data.
    train_tf = transforms.Compose([
        transforms.RandomAffine(degrees=12, translate=(0.12, 0.12), scale=(0.85, 1.15), shear=8),
        transforms.ToTensor(),  # PIL image (0..255) -> tensor (1, 28, 28) in 0..1
    ])
    plain_tf = transforms.ToTensor()

    # Same 60k images loaded twice: once with augmentation, once without.
    train_all = datasets.MNIST("data", train=True, download=True, transform=train_tf)
    val_all = datasets.MNIST("data", train=True, download=True, transform=plain_tf)

    # Fixed random split: 55k for training, 5k for validation.
    order = torch.randperm(len(train_all), generator=torch.Generator().manual_seed(0))
    train_set = Subset(train_all, order[VAL_SIZE:])
    val_set = Subset(val_all, order[:VAL_SIZE])

    train_loader = DataLoader(train_set, BATCH_SIZE, shuffle=True,
                              num_workers=2, persistent_workers=True)
    val_loader = DataLoader(val_set, 1000)
    return train_loader, val_loader


@torch.no_grad()  # no gradients needed when only measuring
def accuracy(model, loader):
    model.eval()
    correct = sum((model(x).argmax(1) == y).sum().item() for x, y in loader)
    return correct / len(loader.dataset)


def main():
    torch.manual_seed(0)
    train_loader, val_loader = get_loaders()

    model = DigitCNN()
    loss_fn = nn.CrossEntropyLoss()  # penalizes low probability on the correct digit
    optimizer = torch.optim.AdamW(model.parameters(), lr=MAX_LR, weight_decay=1e-4)
    # One-cycle schedule: warm the learning rate up, then smoothly cool it down.
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=MAX_LR, epochs=EPOCHS, steps_per_epoch=len(train_loader))

    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    history, best_acc = [], 0.0

    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        model.train()  # enable dropout + BatchNorm batch statistics
        total_loss = total_correct = 0

        for x, y in train_loader:
            logits = model(x)            # 1. forward: predict
            loss = loss_fn(logits, y)    # 2. measure how wrong
            optimizer.zero_grad()
            loss.backward()              # 3. backprop: compute gradients
            optimizer.step()             # 4. nudge weights downhill
            scheduler.step()

            total_loss += loss.item() * len(y)
            total_correct += (logits.argmax(1) == y).sum().item()

        n = len(train_loader.dataset)
        val_acc = accuracy(model, val_loader)
        history.append({"epoch": epoch, "train_loss": total_loss / n,
                        "train_acc": total_correct / n, "val_acc": val_acc})

        saved = ""
        if val_acc > best_acc:  # keep only the best epoch
            best_acc = val_acc
            torch.save(model.state_dict(), MODEL_PATH)
            saved = "  <- saved"
        print(f"epoch {epoch:2d} | loss {total_loss / n:.4f} | train {total_correct / n:.2%} "
              f"| val {val_acc:.2%} | {time.time() - start:.0f}s{saved}")

    with open("history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"Best validation accuracy: {best_acc:.2%}  (model saved to {MODEL_PATH})")


if __name__ == "__main__":  # required on Windows because DataLoader workers re-import this file
    main()
