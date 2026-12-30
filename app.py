"""Draw a digit, see the prediction live.

Run:  python app.py   then open http://127.0.0.1:7860
"""
import time
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

from predict import CONFIDENCE_THRESHOLD, predict
from preprocess import to_mnist

SAMPLES_DIR = Path("my_digits")  # your own handwriting, used as a real-world test set
EMPTY = ("### Draw a digit", None, None)  # what to show when the canvas is blank

# After a successful save, press the canvas's own trash button, then pick the brush again.
# Sending None from Python only clears the first time: Gradio sees "None again" as "no change".
CLEAR_CANVAS_JS = """(msg) => {
    if (!msg.startsWith("Saved")) return;
    const press = (name) => document.querySelector(`#pad button[aria-label="${name}"]`)?.click();
    press("Clear canvas");
    setTimeout(() => press("Brush"), 300);  // clearing deselects the brush
}"""


def read_canvas(self, payload):
    """Read the drawing, retrying briefly if its image file is still being written."""
    for _ in range(20):  # wait up to ~1 second
        try:
            return gr.ImageEditor.preprocess(self, payload)
        except (OSError, SyntaxError):  # what Pillow raises for a half-written image
            time.sleep(0.05)
    return gr.ImageEditor.preprocess(self, payload)  # last try: a real problem shows its error


gr.Sketchpad.preprocess = read_canvas  # the browser can re-upload a file while we read it


def on_draw(drawing):
    """Drawing -> (answer text, probability of each digit, enlarged 28x28 model input)."""
    img = drawing["composite"] if drawing else None
    if img is None:
        return EMPTY
    x, probs = predict(img)
    if x is None:  # canvas exists but has no ink
        return EMPTY

    best = int(probs.argmax())
    conf = float(probs[best])
    if conf >= CONFIDENCE_THRESHOLD:
        verdict = f"# {best}\n{conf:.1%} sure"
    else:
        verdict = f"# Not sure\nbest guess: {best} ({conf:.0%})"

    scores = {str(d): float(p) for d, p in enumerate(probs)}
    model_view = (x * 255).astype(np.uint8).repeat(10, 0).repeat(10, 1)  # 28x28 -> 280x280, sharp pixels
    return verdict, scores, model_view


def save_sample(drawing, digit):
    """Save the drawing as my_digits/<digit>_<number>.png and return a message."""
    img = drawing["composite"] if drawing else None
    if img is None or to_mnist(img) is None:
        return "Draw a digit first."
    if digit is None:
        return "Pick the true digit first."

    SAMPLES_DIR.mkdir(exist_ok=True)
    n = 0
    while (SAMPLES_DIR / f"{digit}_{n:03d}.png").exists():  # next free number: never overwrite
        n += 1
    path = SAMPLES_DIR / f"{digit}_{n:03d}.png"
    Image.fromarray(img).save(path)  # save the raw drawing, so preprocessing can be re-tested later

    total = len(list(SAMPLES_DIR.glob("*.png")))
    return f"Saved {path.name}  ({total} samples in total)"


with gr.Blocks(title="Digit Recognition") as demo:
    gr.Markdown("# Handwritten Digit Recognition\nDraw one digit (0–9). The prediction updates as you draw.")
    with gr.Row():
        pad = gr.Sketchpad(
            label="Draw here", elem_id="pad", canvas_size=(280, 280), fixed_canvas=True, layers=False,
            transforms=(), brush=gr.Brush(default_size=18, colors=["#000000"], color_mode="fixed"),
        )
        with gr.Column():
            verdict = gr.Markdown("### Draw a digit")
            scores = gr.Label(label="Probabilities", num_top_classes=10)
        model_view = gr.Image(label="What the model sees (28×28)", height=280, width=280)

    with gr.Accordion("Build your own test set", open=False):
        gr.Markdown("Tell it the true digit and save. `evaluate.py` measures accuracy on these.")
        with gr.Row():
            true_digit = gr.Dropdown([str(d) for d in range(10)], value=None, label="True digit")
            save_btn = gr.Button("Save sample")
        save_msg = gr.Markdown()

    # The canvas changes many times per second while drawing. Without these two options,
    # overlapping updates can read a half-written image file and crash (a "race condition"):
    #   always_last       -> while one prediction runs, keep only the newest drawing waiting
    #   concurrency_limit -> never run two predictions at the same time
    pad.change(on_draw, pad, [verdict, scores, model_view], show_progress="hidden",
               trigger_mode="always_last", concurrency_limit=1)
    save_btn.click(save_sample, [pad, true_digit], save_msg).then(
        None, save_msg, None, js=CLEAR_CANVAS_JS)


if __name__ == "__main__":
    demo.launch()
