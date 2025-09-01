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

        
