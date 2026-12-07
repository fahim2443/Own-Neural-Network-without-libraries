# Neural Network From Scratch

A small handwritten, two-layer neural network for classifying 28 × 28 grayscale
images of digits (0–9). The forward pass, backpropagation, and gradient-descent
updates are implemented directly with NumPy rather than a deep-learning
framework. Pandas is used to load the CSV data, and Matplotlib displays example
images.

## Project files

- [`nn.ipynb`](./nn.ipynb) — data preparation, model implementation, training,
  and evaluation.
- [`figure.jpg`](./figure.jpg) — handwritten notes used while deriving the
  equations below.

### Handwritten notes

![Handwritten neural-network notes](./figure.jpg)

## Network and equations

Each image is flattened into a 784-element input vector and normalized to
`[0, 1]`. The network has one hidden layer with 10 ReLU units and an output
layer with 10 softmax units, one for each digit class.

In the equations below, each **column** is one image, and `m` is the number of
images in the batch. `W` means weights, `b` means biases, `Z` is the
pre-activation value, and `A` is the activation/output.

**Forward pass**

```text
A[0] = X
Z[1] = W[1] · A[0] + b[1]
A[1] = ReLU(Z[1])
Z[2] = W[2] · A[1] + b[2]
A[2] = softmax(Z[2])
```

**Activations**

```text
ReLU(z)       = max(0, z)
softmax(z)[k] = exp(z[k]) / sum(exp(z[j]) for every class j)
```

Labels are converted to one-hot vectors `Y`. Backpropagation calculates the
gradients for the output layer first, then propagates them to the hidden layer.

**Backpropagation**

```text
dZ[2] = A[2] - Y
dW[2] = (1 / m) · dZ[2] · transpose(A[1])
db[2] = (1 / m) · sum dZ[2] across all images

dZ[1] = transpose(W[2]) · dZ[2] * ReLU'(Z[1])
dW[1] = (1 / m) · dZ[1] · transpose(X)
db[1] = (1 / m) · sum dZ[1] across all images
```

Here, `*` means element-by-element multiplication, and `ReLU'(z)` is 1 when
`z > 0` and 0 otherwise.

**Gradient-descent update** (for each layer `l`)

```text
W[l] = W[l] - learning_rate · dW[l]
b[l] = b[l] - learning_rate · db[l]
```

The predicted class is the index with the largest output probability. Accuracy
is the fraction of predictions that match the labels.

## Data

The notebook expects a digit-classification training CSV at
`ds/train.csv`. Its first column contains the digit label, and the remaining
784 columns contain pixel values. The notebook shuffles the rows, uses the
first 1,000 as a development set, and uses the rest for training. Pixel values
are divided by 255.

The data was obtained from the input files associated with the Kaggle notebook
[25 Million Images - 0.99757 MNIST](https://www.kaggle.com/code/cdeotte/25-million-images-0-99757-mnist/input).
The dataset itself is not included in this repository. Download the
appropriate training CSV and place it at `ds/train.csv` before running the
notebook.

## Run the notebook

From the project directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas matplotlib jupyter
jupyter notebook nn.ipynb
```

In VS Code, open `nn.ipynb`, select the environment where those packages are
installed, and run the cells in order.

## Recorded result

The notebook's captured run reports **87.1% dev-set accuracy** after training
for 500 iterations with a learning rate of 0.1. Parameter initialization and
row shuffling are random, so results can vary between runs.
