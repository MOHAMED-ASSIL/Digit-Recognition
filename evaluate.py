"""Measure the trained model honestly. Writes charts to results/.

Run:  python evaluate.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw charts to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision import datasets, transforms

from model import load_model
from predict import predict

OUT = Path("results")


def test_set_predictions(model):
    """Run all 10,000 test images (never seen in training) through the model."""
    test = datasets.MNIST("data", train=False, download=True, transform=transforms.ToTensor())
    images = torch.stack([img for img, _ in test])  # (10000, 1, 28, 28)
    labels = test.targets.numpy()
    with torch.no_grad():
        probs = model(images).softmax(1).numpy()
    return images[:, 0].numpy(), labels, probs


def plot_confusion(labels, preds):
    cm = np.zeros((10, 10), dtype=int)
    np.add.at(cm, (labels, preds), 1)  # cm[true, predicted] += 1
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(np.log1p(cm), cmap="Blues")  # log scale so small mistakes are still visible
    for t in range(10):
        for p in range(10):
            if cm[t, p]:
                ax.text(p, t, cm[t, p], ha="center", va="center",
                        color="white" if t == p else "black", fontsize=8)
    ax.set(xticks=range(10), yticks=range(10), xlabel="Predicted", ylabel="True",
           title="Confusion matrix (test set)")
    fig.savefig(OUT / "confusion_matrix.png", dpi=120, bbox_inches="tight")
    return cm


def plot_errors(images, labels, preds, probs, n=40):
    wrong = np.flatnonzero(preds != labels)[:n]
    fig, axes = plt.subplots(5, 8, figsize=(12, 10), layout="constrained")  # constrained = no overlapping titles
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, wrong):
        ax.imshow(images[i], cmap="gray")
        ax.set_title(f"true {labels[i]} → {preds[i]}\n({probs[i, preds[i]]:.0%})", fontsize=9)
    fig.suptitle("Misclassified test images")
    fig.savefig(OUT / "errors.png", dpi=120, bbox_inches="tight")


def plot_history():
    if not Path("history.json").exists():
        return
    h = json.loads(Path("history.json").read_text())
    epochs = [e["epoch"] for e in h]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(epochs, [e["train_loss"] for e in h], marker="o")
    a1.set(title="Training loss", xlabel="Epoch")
    a2.plot(epochs, [e["train_acc"] for e in h], marker="o", label="train (augmented)")
    a2.plot(epochs, [e["val_acc"] for e in h], marker="o", label="validation")
    a2.set(title="Accuracy", xlabel="Epoch")
    a2.legend()
    fig.savefig(OUT / "training_curves.png", dpi=120, bbox_inches="tight")


def confidence_table(labels, preds, probs):
    """If we only answer when confident, how often do we answer, and how right are we?"""
    conf = probs.max(1)
    print("\nthreshold | answers given | accuracy on those")
    for t in [0.0, 0.5, 0.8, 0.9, 0.95, 0.99]:
        keep = conf >= t
        print(f"   {t:4.2f}   |    {keep.mean():6.2%}    |   {(preds[keep] == labels[keep]).mean():.2%}")


def evaluate_my_digits():
    """Accuracy on your own handwriting saved from the app (files named like 7_003.png)."""
    files = sorted(Path("my_digits").glob("*.png"))
    if not files:
        print("\nNo samples in my_digits/ yet: save some from the app to test on your handwriting.")
        return
    correct = tested = 0
    for f in files:
        _, probs = predict(np.array(Image.open(f)))
        if probs is None:  # blank image: nothing to read, don't count it
            print(f"  skipped (blank): {f.name}")
            continue
        tested += 1
        true, guess = int(f.name[0]), int(probs.argmax())
        correct += guess == true
        if guess != true:
            print(f"  wrong: {f.name} -> predicted {guess} ({probs[guess]:.0%})")
    if tested:
        print(f"\nYour handwriting: {correct}/{tested} correct = {correct / tested:.2%}")


def main():
    OUT.mkdir(exist_ok=True)
    model = load_model()
    images, labels, probs = test_set_predictions(model)
    preds = probs.argmax(1)

    print(f"Test accuracy: {(preds == labels).mean():.2%}  "
          f"({(preds != labels).sum()} mistakes out of {len(labels)})")
    cm = plot_confusion(labels, preds)
    off = cm.copy()
    np.fill_diagonal(off, 0)
    t, p = np.unravel_index(off.argmax(), off.shape)
    print(f"Most common confusion: true {t} predicted as {p} ({off[t, p]} times)")

    plot_errors(images, labels, preds, probs)
    plot_history()
    confidence_table(labels, preds, probs)
    evaluate_my_digits()
    print(f"\nCharts saved in {OUT}/")


if __name__ == "__main__":
    main()
