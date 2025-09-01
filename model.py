import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Set random seed for reproducibility
np.random.seed(42)


class NeuralNetwork():
    def __init__(self, bias, neuron_list):
        self.weights = []
        self.bias = []
        self.neurons = neuron_list
        self.num_layers = len(neuron_list)

        for i in range(self.num_layers-1):
            weight_matrix = np.random.randn(neuron_list[i+1], neuron_list[i]) * 0.1 
            # create weight matrix of the next layer and current layer and multiple by 0.1 to scale down large nums
            bias_vector = np.zeros((neuron_list[i+1], 1))
            # creates a bias_vector of 0's with shape next_layer and 1

            # we use these specific shapes in order for matrix multiplication between weights and biases to have 
            # proper dimensions that allow multiplication

            self.weights.append(weight_matrix)
            self.bias.append(bias_vector)
    
    def sigmoid(self, z):
        # Prevent overflow for large values
        z = np.clip(z, -500, 500)
        return 1/ (1 + np.exp(-z))
    
    def relu(self, z):
        return z * (z > 0)

    def call(self, x):

        activations = [x] # store our first activation into an activation list
        z_vals = [] # create a list of z_vals. used for backpropagation to calculate gradients, update weights and biases, and learn from mistakes
        
        current_activation = x

        for i in range(len(self.weights)): # loop over the range of the length of the weights list
            z = np.dot(self.weights[i], current_activation) + self.bias[i] # compute the pre-activation value (linear output)
            z_vals.append(z) # add the z value to the list

            if i == len(self.weights) - 1: # if on the last layer
                current_activation = self.sigmoid(z) # use a sigmoid function to reduce between 0-1
            else:
                current_activation = self.relu(z) # use a ReLu function for non-linearity
            activations.append(current_activation)

        return activations, z_vals
    
    def compute_loss(self, y_pred, y_true):
        shape = y_true.shape[1] # number of samples in y_true 

        y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15) # used to "clip" the values down very low, just like scaling between 0-1

        loss = -(1/shape) * np.sum(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)) # binary cross-entropy formula

        return loss
    
    def relu_derivative(self, z):
        """
        Derivative of ReLU function
        - If z > 0: derivative = 1 (slope is 1)
        - If z <= 0: derivative = 0 (slope is 0)
        """
        return (z > 0).astype(float)
    
    def backwards_pass(self, x, y_true, activations, z_vals):
        # we need a loss function
        # we need a gradient calculation for backward pass
        # we need hyperparamter/parameter update

        shape = x.shape[1]

        # store the gradients
        weight_gradients = []
        bias_gradients = []

        # start with output layer error
        # derivative (rate of change on gradient) is prediction - true val
        # this is basic calculus. just finding the derivative of the gradient on that line.
        delta = activations[-1] - y_true

        for i in reversed(range(len(self.weights))):
            # calculate gradients for current layer, in reverse (backpropagate)
            dW = (1/shape) * np.dot(delta, activations[i].T)
            db = (1/shape) * np.sum(delta, axis=1, keepdims=True)

            # store gradients
            weight_gradients.insert(0, dW)
            bias_gradients.insert(0, db)

            if i > 0:
                delta = np.dot(self.weights[i].T, delta) * self.relu_derivative(z_vals[i-1])
        return weight_gradients, bias_gradients

    def update_parameters(self, weight_gradients, bias_gradients, learning_rate):
        for i in range(len(self.weights)):
            # new weight = old weight - learning rate * weight gradient
            self.weights[i] = self.weights[i] - learning_rate * weight_gradients[i]

            # new bias = old bias - learning rate * bias gradient
            self.bias[i] = self.bias[i] - learning_rate * bias_gradients[i]

    def train(self, x, y, epochs=100, learning_rate=0.01, print_cost=True):
        costs = []

        for epoch in range(epochs):
            # 1. Make predictions using forward pass
            activations, z_vals = self.call(x)

            # 2. Compute loss
            cost = self.compute_loss(activations[-1], y)
            costs.append(cost)

            # 3. Compute gradients w/ Backward pass
            weight_grads, bias_grads = self.backwards_pass(x, y, activations, z_vals)

            # 4. Update params
            self.update_parameters(weight_grads, bias_grads, learning_rate)

            # 5. Print progress every 100 epochs
            if print_cost==True and epoch % 10 == 0:
                print(f"Epoch {epoch}, Cost: {cost:.6f}")

        return costs
    
    def predict(self, x):
        # Binary Classification - remember
        activations, _ = self.call(x)
        predictions = activations[-1]
        return (f"Classification: {(predictions > 0.5).astype(int)}")
    
    def predict_proba(self, x):
        # Get actual probability 
        activations, _ = self.call(x)
        return activations[-1]


# At the bottom of your file, add:
if __name__ == "__main__":
    print("=== TESTING NEURAL NETWORK ===")
    
    # Create sample data
    X, y = make_classification(n_samples=1000, n_features=4, n_redundant=0, 
                              n_informative=4, random_state=42)
    
    # Reshape for your network (features as rows, samples as columns)
    X = X.T  # Shape: (4, 1000)
    y = y.reshape(1, -1)  # Shape: (1, 1000)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X.T, y.T, test_size=0.2)
    X_train, X_test = X_train.T, X_test.T
    y_train, y_test = y_train.T, y_test.T
    
    # Standardize features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train.T).T
    X_test = scaler.transform(X_test.T).T
    
    # Create and train network
    network = NeuralNetwork([4, 8, 4, 1])  # Note: fix constructor call
    print(f"Network created with architecture: [4, 8, 4, 1]")
    
    # Train
    costs = network.train(X_train, y_train, epochs=500, learning_rate=0.1)
    
    # Test predictions
    train_predictions = network.predict(X_train)
    test_predictions = network.predict(X_test)
    
    # Calculate accuracy
    train_accuracy = np.mean(train_predictions == y_train) * 100
    test_accuracy = np.mean(test_predictions == y_test) * 100
    
    print(f"\nTraining Accuracy: {train_accuracy:.2f}%")
    print(f"Test Accuracy: {test_accuracy:.2f}%")