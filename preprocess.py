"""Turn any digit image (drawing, scan, photo crop) into an MNIST-style 28x28 image.

The model only ever saw MNIST, where every digit is:
  - white ink on a black background,
  - scaled so its longest side is 20 pixels (aspect ratio kept),
  - placed in a 28x28 box with its center of mass in the middle.
If our input doesn't match that, accuracy collapses, so we reproduce it exactly.
"""
import numpy as np
from PIL import Image


def to_ink(img):
    """Any image -> 2D float array where ink = 1 and background = 0."""
    a = np.asarray(img, dtype=np.float32) / 255
    if a.ndim == 3:
        if a.shape[2] == 4:  # has transparency (e.g. the drawing canvas): put it on white
            rgb, alpha = a[..., :3], a[..., 3:]
            a = rgb * alpha + (1 - alpha)
        a = a[..., :3].mean(axis=2)  # colour -> grayscale
    if np.median(a) > 0.5:  # mostly light = dark ink on light paper -> invert
        a = 1 - a
    return a


def to_mnist(img):
    """Return a 28x28 float array in 0..1, or None if the image is empty."""
    ink = to_ink(img)
    ink[ink < 0.2] = 0  # drop faint noise (paper texture, anti-aliasing specks)

    rows, cols = np.nonzero(ink)
    if len(rows) == 0:
        return None
    ink = ink[rows.min():rows.max() + 1, cols.min():cols.max() + 1]  # crop to the digit

    # Scale so the longest side is 20 px, keeping the aspect ratio ("1" stays thin).
    h, w = ink.shape
    scale = 20 / max(h, w)
    new_h, new_w = max(1, round(h * scale)), max(1, round(w * scale))
    small = Image.fromarray((ink * 255).astype(np.uint8)).resize((new_w, new_h), Image.LANCZOS)
    small = np.asarray(small, dtype=np.float32)
    small /= small.max()  # full-strength ink even if strokes thinned out when shrinking

    # Place it so the digit's center of mass lands at the center (14, 14).
    ys, xs = np.indices(small.shape)
    cy = (ys * small).sum() / small.sum()
    cx = (xs * small).sum() / small.sum()
    top = int(np.clip(round(14 - cy), 0, 28 - new_h))
    left = int(np.clip(round(14 - cx), 0, 28 - new_w))

    out = np.zeros((28, 28), dtype=np.float32)
    out[top:top + new_h, left:left + new_w] = small
    return out
