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

    def call(self, x):

        activations = [x]
        z_vals = []
        
        current_activation = x

        for i in range(len(self.weights)): # loop over the range of the length of the weights list
            z = np.dot(self.weights[i] + current_activation) + self.bias[i]
            z_vals.append(z)

            current_activation = self.sigmoid(z)
            activations.append(current_activation)
        
        return activations, z_vals
        
