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
  forward and backward propagation equations.

## Network and equations

Each image is flattened into a 784-element input vector and normalized to
`[0, 1]`. The network has one hidden layer with 10 ReLU units and an output
layer with 10 softmax units, one for each digit class.

Let \(X \in \mathbb{R}^{784 \times m}\) contain \(m\) images, with one image per
column. The forward pass is:

\[
A^{[0]} = X
\]
\[
Z^{[1]} = W^{[1]}A^{[0]} + b^{[1]}, \qquad
A^{[1]} = \operatorname{ReLU}(Z^{[1]})
\]
\[
Z^{[2]} = W^{[2]}A^{[1]} + b^{[2]}, \qquad
A^{[2]} = \operatorname{softmax}(Z^{[2]})
\]

The activation functions are:

\[
\operatorname{ReLU}(z) = \max(0, z)
\]
\[
\operatorname{softmax}(z)_k =
\frac{e^{z_k}}{\sum_j e^{z_j}}
\]

Labels are converted to one-hot vectors \(Y\). For a batch of \(m\) examples,
the backpropagation equations are:

\[
dZ^{[2]} = A^{[2]} - Y
\]
\[
dW^{[2]} = \frac{1}{m}dZ^{[2]}(A^{[1]})^T, \qquad
db^{[2]} = \frac{1}{m}\sum_{\text{examples}} dZ^{[2]}
\]
\[
dZ^{[1]} = (W^{[2]})^T dZ^{[2]}
\odot \operatorname{ReLU}'(Z^{[1]})
\]
\[
dW^{[1]} = \frac{1}{m}dZ^{[1]}X^T, \qquad
db^{[1]} = \frac{1}{m}\sum_{\text{examples}} dZ^{[1]}
\]

The parameters are updated using learning rate \(\alpha\):

\[
W^{[l]} \leftarrow W^{[l]} - \alpha dW^{[l]}, \qquad
b^{[l]} \leftarrow b^{[l]} - \alpha db^{[l]}
\]

The predicted class is the index with the largest output probability. Accuracy
is the fraction of predictions that match the labels.

## Data

The notebook expects a digit-classification training CSV at
`ds/train.csv`. Its first column contains the digit label, and the remaining
784 columns contain pixel values. The notebook shuffles the rows, uses the
first 1,000 as a development set, and uses the rest for training. Pixel values
are divided by 255.

The dataset is not included in this repository. Add the expected CSV at
`ds/train.csv` before running the notebook.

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
