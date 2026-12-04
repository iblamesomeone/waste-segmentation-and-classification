# ANN

import numpy as np

# Input Set
x = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

# Output Set
y = np.array([
    [0],
    [1],
    [1],
    [1]
])

# Number of neurons
input_neurons = 2
hidden_neurons = 2
output_neurons = 1

# Sigmoid Activation
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Derivative Of Sigmoid
def sigmoid_derivative(x):
    return x * (1 - x)

# Initialize Weights Randomly
np.random.seed(42)

weights_input_hidden = np.random.uniform(
    size=(input_neurons, hidden_neurons)
)

weights_hidden_output = np.random.uniform(
    size=(hidden_neurons, output_neurons)
)

bias_hidden = np.random.uniform(size=(1, hidden_neurons))
bias_output = np.random.uniform(size=(1, output_neurons))

learning_rate = 0.5
epochs = 10000

# Training Using Backpropagation
for epoch in range(epochs):

    # Forward Propagation
    hidden_input = np.dot(x, weights_input_hidden) + bias_hidden
    hidden_output = sigmoid(hidden_input)

    output_input = np.dot(hidden_output, weights_hidden_output) + bias_output
    predicted_output = sigmoid(output_input)

    error = y - predicted_output

    # Backpropagation
    d_predicted_output = error * sigmoid_derivative(predicted_output)

    hidden_error = d_predicted_output.dot(weights_hidden_output.T)
    d_hidden_layer = hidden_error * sigmoid_derivative(hidden_output)

    # Update Weights And Biases
    weights_hidden_output += hidden_output.T.dot(d_predicted_output) * learning_rate
    weights_input_hidden += x.T.dot(d_hidden_layer) * learning_rate

    bias_output += np.sum(d_predicted_output, axis=0, keepdims=True) * learning_rate
    bias_hidden += np.sum(d_hidden_layer, axis=0, keepdims=True) * learning_rate

# Testing
print("Actual Output : ", y)

print("\nPredicted Output : ", np.round(predicted_output, 3))