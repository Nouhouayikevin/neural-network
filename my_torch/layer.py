##
## EPITECH PROJECT, 2025
## G-CNA-500-COT-5-1-neuralnetwork-22
## File description:
## layer.py
##

from .activations import Activation
import numpy as np

class Layer:
    def __init__(self, input_size: int, output_size: int, activation: str = "relu", dropout_rate: float = 0.0):
        """
        Initialize weights, biases, and activation.
        Uses He Initialization for ReLU, Xavier for Sigmoid.
        """
        self.input_size = input_size
        self.output_size = output_size
        self.activation = activation.lower()
        self.dropout_rate = dropout_rate
        
        # Init weights
        if self.activation == "relu":
            # He Initialization (std = sqrt(2/n))
            std = np.sqrt(2.0 / input_size)
        else:
            # Xavier/Glorot Initialization (std = sqrt(1/n))
            std = np.sqrt(1.0 / input_size)
            
        self.weights = np.random.randn(input_size, output_size) * std
        self.biases = np.zeros((1, output_size))
        
        # Cache for Backprop
        self.input_data = None
        self.z_combined = None
        self.output_data = None
        self.dropout_mask = None
        
    def forward(self, input_data: np.ndarray, training: bool = True) -> np.ndarray:
        """
        Compute forward pass: Z = X.W + B -> A = Activation(Z)
        """
        self.input_data = input_data
        
        # X: (Batch, Input), W: (Input, Output) -> Z: (Batch, Output)
        self.z_combined = np.dot(input_data, self.weights) + self.biases
        
        # Activation
        if self.activation == "relu":
            self.output_data = Activation.relu(self.z_combined)
        elif self.activation == "sigmoid":
            self.output_data = Activation.sigmoid(self.z_combined)
        elif self.activation == "softmax":
            self.output_data = Activation.softmax(self.z_combined)
        else:
            self.output_data = self.z_combined # Linear
            
        # Dropout
        if training and self.dropout_rate > 0.0:
            # Mask should be same shape as output
            # Inverted Dropout: Scale by 1/(1-p) during training
            self.dropout_mask = (np.random.rand(*self.output_data.shape) > self.dropout_rate) / (1.0 - self.dropout_rate)
            self.output_data *= self.dropout_mask
        
        return self.output_data
    
    def backward(self, output_error: np.ndarray, learning_rate: float) -> np.ndarray:
        """
        Compute backward pass: Calculate gradients and update weights.
        Return input_error for the previous layer.
        output_error is dE/dA (Gradient from next layer relative to Activation)
        """
        if self.dropout_rate > 0.0 and self.dropout_mask is not None:
             output_error *= self.dropout_mask
             
        # dE/dZ = dE/dA * dA/dZ
        if self.activation == "relu":
            d_activation = Activation.relu_prime(self.z_combined)
            d_z = output_error * d_activation
        elif self.activation == "sigmoid":
            d_activation = Activation.sigmoid_prime(self.z_combined)
            d_z = output_error * d_activation
        elif self.activation == "softmax":
            d_z = output_error 
        else:
            d_z = output_error

        # W keeps map input -> output
        # dE/dW = Input.T . dE/dZ
        # Input: (Batch, In), dZ: (Batch, Out) -> dW: (In, Out)
        batch_size = output_error.shape[0]
        
        grad_weights = np.dot(self.input_data.T, d_z) / batch_size
        grad_biases = np.sum(d_z, axis=0, keepdims=True) / batch_size
        
        # dE/dInput = dE/dZ . W.T
        input_error = np.dot(d_z, self.weights.T)
        
        self.weights -= learning_rate * grad_weights
        self.biases -= learning_rate * grad_biases
        
        return input_error
