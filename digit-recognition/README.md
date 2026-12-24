# Digit Recognition, from Scratch

Multinomial logistic regression that classifies handwritten digits (0 to 9), fit by
penalised maximum likelihood with a hand-written **BFGS** optimizer. Only NumPy and
pandas are used: no scikit-learn, no SciPy, no autodiff.

A convolutional neural network for the same task is in progress.

## Results

| | |
|---|---|
| Images | 42,000 (MNIST), 28 × 28 pixels |
| Train / test split | 70 / 30 (seed 123456) |
| Parameters | 7,065 (9 classes × 785) |
| Accuracy | **89 %** |

## Method

**Preprocessing.** Pixels are scaled to $[0, 1]$ with the minimum and maximum of the
whole data matrix. Labels become one-hot rows $Y_i$.

**Model.** With $d$ classes and the last class as reference, for $j = 1, \dots, d-1$:

$$
P(Y_{ij} = 1 \mid x_i) = \frac{e^{v_j + w_j^\top x_i}}{Q_i}, \qquad
Q_i = 1 + \sum_{k=1}^{d-1} e^{v_k + w_k^\top x_i}.
$$

**Gradient of the log-likelihood.**

$$
\frac{\partial \ell}{\partial v_j} = \sum_{i=1}^{m} \left( Y_{ij} - \frac{e^{v_j + w_j^\top x_i}}{Q_i} \right), \qquad
\frac{\partial \ell}{\partial w_j} = \sum_{i=1}^{m} \left( Y_{ij} - \frac{e^{v_j + w_j^\top x_i}}{Q_i} \right) x_i.
$$

**Objective.** The parameters minimize the ridge-penalised negative log-likelihood

$$
-\ell(\theta) + \frac{\rho}{2} \lVert \theta \rVert^2, \qquad \rho = 0.01\, m.
$$

**BFGS.** Each iteration moves along $p_k = -H_k \nabla f(\theta_k)$, where $H_k$ approximates
the inverse Hessian. With $s_k = \theta_{k+1} - \theta_k$ and
$y_k = \nabla f(\theta_{k+1}) - \nabla f(\theta_k)$:

$$
H_{k+1} = \left(I - \frac{s_k y_k^\top}{y_k^\top s_k}\right) H_k \left(I - \frac{y_k s_k^\top}{y_k^\top s_k}\right) + \frac{s_k s_k^\top}{y_k^\top s_k}.
$$

**Line search.** The step size is a root of $\alpha \mapsto \nabla f(\theta_k + \alpha p_k)^\top p_k$,
found by bisection after doubling the upper bound until the sign changes.

**Start and stopping rule.** The algorithm starts at $\theta_0 = 0$ with $H_0 = \frac{d}{m} I$
and stops when $\lVert \nabla f(\theta_k) \rVert \le 0.1 \sqrt{m (d-1)(p+1)}$, where $p$ is the
number of pixels.

## Usage

```bash
pip install -r ../requirements.txt
python run.py     # fit the model and report train and test accuracy
python test.py    # run the tests on small synthetic data
```

`run.py` reads `handwriting.csv` from this folder: semicolon-separated, with a header, the
digit in the first column and one column per pixel after it.

> **Note:** the `handwriting.csv` in this repository is only a small part of the data, and its
> last row is incomplete. Replace it with the full file to reproduce the result above.

Fitting is slow, because the gradient is a plain Python loop over images and classes and
every BFGS update multiplies 7,065 × 7,065 matrices.

## Files

| File | Contents |
|---|---|
| `main.py` | Data loading, gradient, bisection, BFGS, prediction, train/test split, accuracy |
| `run.py` | Trains and evaluates the model |
| `test.py` | Tests, including a finite-difference check of the gradient |
| `handwriting.csv` | Partial data file (see the note above) |
