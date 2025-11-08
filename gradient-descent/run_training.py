#!/usr/bin/env python3
"""
Gradient Descent Training Script
Extracts and runs the gradient descent implementation from the notebook
"""

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for saving plots
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Helper functions for plotting and drawing lines
def plot_points(X, y):
    admitted = X[np.argwhere(y==1)]
    rejected = X[np.argwhere(y==0)]
    plt.scatter([s[0][0] for s in rejected], [s[0][1] for s in rejected], s = 25, color = 'blue', edgecolor = 'k')
    plt.scatter([s[0][0] for s in admitted], [s[0][1] for s in admitted], s = 25, color = 'red', edgecolor = 'k')

def display(m, b, color='g--'):
    plt.xlim(-0.05,1.05)
    plt.ylim(-0.05,1.05)
    x = np.arange(-10, 10, 0.1)
    plt.plot(x, m*x+b, color)

# Read and plot the data
print("Loading data...")
data = pd.read_csv('data.csv', header=None)
X = np.array(data[[0,1]])
y = np.array(data[2])

print(f"Dataset shape: {X.shape}")
print(f"Number of samples: {len(y)}")
print(f"Class distribution: {np.sum(y==1)} positive, {np.sum(y==0)} negative\n")

# Plot initial data
plt.figure(figsize=(8, 6))
plot_points(X, y)
plt.title("Training Data")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.savefig('data_plot.png', dpi=100, bbox_inches='tight')
print("✓ Saved initial data plot as 'data_plot.png'\n")
plt.close()

# ===== GRADIENT DESCENT IMPLEMENTATION =====

# Activation (sigmoid) function
def sigmoid(x):
    # Sigmoid formula: 1 / (1 + e^(-x))
    # Squashes any input into range [0, 1]
    return 1 / (1 + np.exp(-x))

# Output (prediction) formula
def output_formula(features, weights, bias):
    # Calculate the linear combination: w1*x1 + w2*x2 + b
    # Then pass it through sigmoid to get probability
    return sigmoid(np.dot(features, weights) + bias)

# Error (log-loss) formula
def error_formula(y, output):
    # Log-loss (cross-entropy) for binary classification
    # Error = -y*log(ŷ) - (1-y)*log(1-ŷ)
    return -y * np.log(output) - (1 - y) * np.log(1 - output)

# Gradient descent step
def update_weights(x, y, weights, bias, learnrate):
    # 1. Make a prediction with current weights
    output = output_formula(x, weights, bias)

    # 2. Calculate the error term: (actual - predicted)
    d_error = y - output

    # 3. Update weights: w_i = w_i + learning_rate * error * x_i
    weights += learnrate * d_error * x

    # 4. Update bias: b = b + learning_rate * error
    bias += learnrate * d_error

    return weights, bias

# ===== TRAINING FUNCTION =====

np.random.seed(44)

epochs = 100
learnrate = 0.01

def train(features, targets, epochs, learnrate, graph_lines=False):

    errors = []
    n_records, n_features = features.shape
    last_loss = None
    weights = np.random.normal(scale=1 / n_features**.5, size=n_features)
    bias = 0

    print("=" * 50)
    print("STARTING GRADIENT DESCENT TRAINING")
    print("=" * 50)
    print(f"Initial weights: {weights}")
    print(f"Initial bias: {bias}")
    print(f"Learning rate: {learnrate}")
    print(f"Epochs: {epochs}\n")

    for e in range(epochs):
        del_w = np.zeros(weights.shape)
        for x, y in zip(features, targets):
            output = output_formula(x, weights, bias)
            error = error_formula(y, output)
            weights, bias = update_weights(x, y, weights, bias, learnrate)

        # Printing out the log-loss error on the training set
        out = output_formula(features, weights, bias)
        loss = np.mean(error_formula(targets, out))
        errors.append(loss)
        if e % (epochs / 10) == 0:
            print("\n========== Epoch", e,"==========")
            if last_loss and last_loss < loss:
                print("Train loss: ", loss, "  WARNING - Loss Increasing")
            else:
                print("Train loss: ", loss)
            last_loss = loss
            predictions = out > 0.5
            accuracy = np.mean(predictions == targets)
            print("Accuracy: ", accuracy)
        if graph_lines and e % (epochs / 100) == 0:
            display(-weights[0]/weights[1], -bias/weights[1])

    print("\n" + "=" * 50)
    print("TRAINING COMPLETE!")
    print("=" * 50)
    print(f"Final weights: {weights}")
    print(f"Final bias: {bias}")
    print(f"Final loss: {errors[-1]:.4f}")
    print(f"Final accuracy: {np.mean((output_formula(features, weights, bias) > 0.5) == targets):.2%}\n")

    # Plotting the solution boundary
    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.title("Decision Boundary (Final)")
    display(-weights[0]/weights[1], -bias/weights[1], 'black')
    plot_points(features, targets)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")

    # Plotting the error
    plt.subplot(1, 2, 2)
    plt.title("Error Over Time")
    plt.xlabel('Epoch')
    plt.ylabel('Log Loss')
    plt.plot(errors, linewidth=2)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('training_results.png', dpi=100, bbox_inches='tight')
    print("✓ Saved training results plot as 'training_results.png'\n")
    plt.close()

# ===== RUN TRAINING =====
print("Starting training...\n")
train(X, y, epochs, learnrate, True)
print("\nDone! Check the generated plots:")
print("  - data_plot.png: Initial data visualization")
print("  - training_results.png: Final decision boundary and error curve")
