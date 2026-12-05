# Hierarchical Mixture-of-Experts Models from Scratch

![Python](https://img.shields.io/badge/Python-3.x-blue)
![NumPy](https://img.shields.io/badge/NumPy-Machine%20Learning-orange)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange)
![Accuracy](https://img.shields.io/badge/Best%20Accuracy-75%25-green)

## Overview

This project explores the implementation of hierarchical
mixture-of-experts models from scratch using Python and NumPy
for binary classification.

Developed as part of my graduate studies in Artificial
Intelligence at the New Jersey Institute of Technology (NJIT),
the project demonstrates the practical application of linear
algebra, probability, multivariable calculus, and numerical
optimization in machine learning.

Rather than relying on prebuilt machine learning models or
automatic differentiation frameworks, the models implement
forward propagation, gradient calculations, backpropagation,
and gradient descent manually.

## Project Objectives

- Implement logistic regression from scratch.
- Develop a three-node dynamic ensemble model.
- Develop a seven-node hierarchical ensemble model.
- Apply the chain rule to calculate gradients.
- Optimize model parameters using gradient descent.
- Evaluate and compare classification performance.
- Explore the relationship between model complexity and accuracy.

## Model Architectures

### Task 1: Logistic Regression

A baseline binary classification model consisting of
10 feature weights and one bias parameter.

    Input Features
          |
    Logistic Regression
          |
       Prediction

**Trainable parameters:** 11

**Accuracy:** 72.50%

### Task 2: Three-Node Dynamic Ensemble

A dynamic ensemble consisting of one routing node and
two classification nodes. The routing node determines
the contribution of each classifier to the final prediction.

              h_M
             /   \
           h_L   h_R

**Trainable parameters:** 30

**Accuracy:** 74.22%

### Task 3: Seven-Node Hierarchical Ensemble

A hierarchical mixture-of-experts architecture consisting
of three routing nodes and four classification nodes.

                   h1
                 /    \
               h2      h3
              /  \    /  \
            h4   h5  h6   h7

Each routing node dynamically determines the contribution
of its child nodes to the final ensemble prediction.

**Trainable parameters:** 70

**Accuracy:** 75.00%

## Mathematical Foundations

### Sigmoid Activation Function

The sigmoid function converts a linear combination of
input features and weights into a probability.

$$
\sigma(z) = \frac{1}{1+e^{-z}}
$$

### Binary Cross-Entropy

Binary cross-entropy measures the difference between
predicted probabilities and actual classification labels.

$$
L = -\frac{1}{m}\sum_{i=1}^{m}
[y_i\log(p_i)+(1-y_i)\log(1-p_i)]
$$

### Hierarchical Ensemble Prediction

The seven-node model calculates the predictions of
the left and right subtrees independently.

Left subtree:

$$
a = h_2h_4+(1-h_2)h_5
$$

Right subtree:

$$
b = h_3h_6+(1-h_3)h_7
$$

Final ensemble prediction:

$$
p = h_1a+(1-h_1)b
$$

### Gradient Descent

The model parameters are updated using manually
calculated gradients and a fixed learning rate.

$$
w_{t+1}=w_t-\alpha\nabla L(w_t)
$$

The chain rule is applied throughout the hierarchical
architecture to calculate the gradients of all seven
weight vectors.

## Dataset

The project uses a wine quality dataset for binary
classification based on 10 physicochemical features:

- Fixed acidity
- Volatile acidity
- Citric acid
- Residual sugar
- Chlorides
- Free sulfur dioxide
- Density
- pH
- Sulphates
- Alcohol

The dataset is divided into an 80% training set and
a 20% testing set using a fixed random seed.

## Performance Evaluation

| Model | Parameters | Iterations | Accuracy |
|---|---:|---:|---:|
| Logistic Regression | 11 | 10,000 | 72.50% |
| Three-Node Ensemble | 30 | 10,000 | 74.22% |
| Seven-Node Ensemble | 70 | 100,000 | 75.00% |

### Hyperparameter Optimization

The seven-node model initially underperformed compared
to the three-node model.

To improve performance, the number of training iterations
was increased from 10,000 to 100,000, and the standard
deviation of the initial weight distribution was increased
from 0.01 to 0.1.

The final seven-node model achieved the highest observed
classification accuracy of 75%.

This represents:

- A 2.50 percentage-point improvement over logistic regression.
- A 0.78 percentage-point improvement over the three-node ensemble.
- Approximately a 9.09% relative reduction in classification
  errors compared to the baseline model.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

Scikit-learn is used for dataset splitting and performance
evaluation rather than model implementation.

## Installation

Install the required Python dependencies:

    pip install numpy pandas matplotlib seaborn scikit-learn notebook

Launch Jupyter Notebook:

    jupyter notebook

Open the project notebook and configure the dataset path
before executing the cells.

## Limitations

- Increased model complexity requires additional
  computational resources.
- The seven-node architecture uses a fixed tree structure.
- Hyperparameter selection using repeated test-set evaluation
  may introduce selection bias.
- Future experiments should incorporate a separate validation
  dataset and evaluate performance across multiple random seeds.

## Future Work

Future extensions of this project may include:

- Implementing arbitrary-depth hierarchical ensembles.
- Developing recursive forward and backward propagation.
- Implementing adaptive learning rates.
- Exploring regularization techniques.
- Evaluating adversarial robustness.
- Investigating training data poisoning.
- Analyzing the security of dynamic routing mechanisms.
- Comparing manual gradients against automatic differentiation.
