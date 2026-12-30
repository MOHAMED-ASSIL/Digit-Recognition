"""One shared prediction function, used by the app and the evaluation script."""
import torch

from model import load_model
from preprocess import to_mnist

CONFIDENCE_THRESHOLD = 0.80  # below this, we answer "not sure" instead of guessing

_model = None


def predict(img):
    """Image -> (28x28 model input, 10 probabilities), or (None, None) if empty."""
    global _model
    if _model is None:  # load once, on first use
        _model = load_model()

    x = to_mnist(img)
    if x is None:
        return None, None
    with torch.no_grad():
        logits = _model(torch.from_numpy(x)[None, None])  # add batch + channel dims
    probs = logits.softmax(dim=1)[0]  # scores -> probabilities that sum to 1
    return x, probs.numpy()
