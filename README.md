# Handwritten Digit Recognition

Draw a digit (0–9) in the browser and a small neural network tells you what it is, live. If it isn't confident enough, it says **"Not sure"** instead of guessing.

![Demo: digits being drawn and recognized](demo.gif)

## Results

| Test | Correct |
|---|---|
| MNIST test set (10,000 images never used in training) | **99.65%** |
| Digits I drew in the app (50 drawings, one person) | **50 / 50** |

When the model is at least 80% confident, it answers 99.4% of the test images and gets 99.86% of those right.

![Confusion matrix on the test set](results/confusion_matrix.png)

Many of the 35 mistakes are digits that are hard to read even for a person: see [the full list](results/errors.png).

## How it works

1. **Preprocess:** the drawing is cropped, resized and centered so it looks like an MNIST image (28×28, white on black). The model only knows that format.
2. **Predict:** a small convolutional neural network (CNN) gives a probability for each digit.
3. **Answer or abstain:** below 80% confidence, the app says "Not sure".

The model has 2 convolution blocks and 468,010 parameters. It was trained on 55,000 MNIST images for 12 epochs, about 16 minutes on a laptop CPU. The training images are randomly tilted, shifted and resized so the model can handle messy handwriting.

## Run it

You need Python 3.14 (the version this was tested with). On Windows, in PowerShell:

```powershell
git clone https://github.com/MOHAMED-ASSIL/Digit-Recognition.git
cd Digit-Recognition
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe app.py
```

Then open http://127.0.0.1:7860, click the brush icon and draw. The trained model is included, so you don't need to train it first.

To measure the accuracy or train again (MNIST downloads automatically):

```powershell
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe train.py      # replaces model.pt
```

## Files

| File | Role |
|---|---|
| `model.py` | The neural network |
| `train.py` | Trains it and saves the best version to `model.pt` |
| `preprocess.py` | Turns any drawing into an MNIST-style image |
| `predict.py` | Drawing in, probabilities out |
| `evaluate.py` | Measures accuracy and saves the charts in `results/` |
| `app.py` | The drawing app |
| `my_digits/` | The 50 digits I drew for testing (the first character of the name is the true digit) |

## Limits

- It reads **one digit at a time**. Two digits side by side are treated as a single shape.
- It always assumes the drawing is a digit, so a letter can get a wrong answer.
- 50 drawings from one person is a small test. Other people's handwriting may score lower.

**Possible next step:** reading several digits from one image.

## Why I built this

I've always been interested in AI. I kept seeing videos about digit recognition that showed how a neural network can learn to read handwriting just by looking at examples, and I wanted to understand how that really works. It seemed like a good way into the AI world: small enough to finish, but with all the fundamental steps of a real AI project. This is my first one.

I didn't want to stop at a good score on a standard dataset, so I had one more goal: it had to work on digits I draw myself.

## How I approached it, step by step

1. **Start with the data.** MNIST has 70,000 labeled images of handwritten digits. I kept 55,000 for training, 5,000 for validation and 10,000 for the final test.
2. **Build the model.** I chose a small CNN because it's designed for images and can be trained on a laptop.
3. **Train it.** After each pass over the data, I checked it on the validation images and kept the best version.
4. **Make real drawings work.** The model only knows MNIST-style images, so every drawing is converted to that format first.
5. **Build the app.** It shows the prediction live, along with the exact image the model sees.
6. **Test it honestly.** I measured it on the 10,000 test images, then on 50 digits I drew. My 1s with a flag but no base were the hardest for it: one was read correctly, but with only 62% confidence.

## What I learned

- **How a network learns:** it makes a prediction, measures how wrong it is (the *loss*), works out how each weight contributed to the error (*backpropagation*), and adjusts the weights a little (*gradient descent*). Then it repeats this thousands of times.
- **Why CNNs suit images:** small filters slide over the image and detect strokes and curves wherever they appear.
- **Why the data is split in three:** training data teaches the model, validation data helps choose the best version, and test data gives a fair final score.
- **How to limit overfitting:** *data augmentation* (random distortions) and *dropout* push the model to learn general patterns instead of memorizing images.
- **Why preprocessing matters:** a model is only reliable on inputs that look like its training data.
- **What confidence means:** *softmax* turns the model's scores into probabilities. They're useful for saying "Not sure", but a model can still be confident and wrong.

## Note

This project was made for educational purposes.
