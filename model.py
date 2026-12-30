"""The neural network: a small Convolutional Neural Network (CNN) for 28x28 digits."""
import torch
import torch.nn as nn

# Mean and standard deviation of all MNIST pixels (values in 0..1).
# Normalizing inputs to ~zero mean / unit spread makes training faster and more stable.
MNIST_MEAN, MNIST_STD = 0.1307, 0.3081

MODEL_PATH = "model.pt"


def conv_block(c_in, c_out):
    """Two 3x3 convolutions (pattern detectors), then halve the image size."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),  # keeps activations well-scaled -> faster, stabler training
        nn.ReLU(),
        nn.Conv2d(c_out, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),  # 2x2 -> 1: keep the strongest signal, halve width and height
    )


class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 32),   # 1x28x28  -> 32x14x14  (edges, strokes)
            conv_block(32, 64),  # 32x14x14 -> 64x7x7    (curves, loops, corners)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),             # 64x7x7 -> 3136 numbers
            nn.Dropout(0.3),          # randomly drop 30% during training -> less overfitting
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 10),       # one score ("logit") per digit 0..9
        )

    def forward(self, x):
        # x: batch of images, shape (N, 1, 28, 28), white digit on black, values 0..1.
        # Normalizing here (inside the model) means callers can never forget it.
        x = (x - MNIST_MEAN) / MNIST_STD
        return self.classifier(self.features(x))


def load_model(path=MODEL_PATH):
    model = DigitCNN()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()  # switch off dropout and use BatchNorm's saved statistics
    return model
