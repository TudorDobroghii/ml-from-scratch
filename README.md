# ML from Scratch

Machine-learning methods implemented from first principles in NumPy: estimators,
optimizers and models written by hand, with no ML frameworks.

| Project | Method | Result |
|---|---|---|
| [`mushroom-classification/`](mushroom-classification/) | Logistic regression by maximum likelihood, optimized with a hand-written Adam | 86.5 % test accuracy on 61k mushrooms |
| [`mushroom-classification/`](mushroom-classification/) | Multilayer perceptron with hand-written backpropagation, trained by SGD | 100.0 % test accuracy on the same data |
| [`digit-recognition/`](digit-recognition/) | Multinomial logit fitted with a hand-written BFGS | 89% accuracy on 42000 images (MNIST)|
| [`digit-recognition/`](digit-recognition/) | Convolutional Neural Network | *Work in Progress*|

## Setup

```bash
git clone https://github.com/TudorDobroghii/ml-from-scratch.git
cd ml-from-scratch
pip install -r requirements.txt
```

Each project folder has its own README with the method, results, and how to run it.

---
Tudor Dobroghii · Econometrics, Erasmus School of Economics
