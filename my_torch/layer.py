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
        Initialize a dense layer with weights, biases, and activation function.
        
        Uses He Initialization for ReLU activations and Xavier/Glorot Initialization 
        for Sigmoid activations to maintain variance across layers.
        
        Args:
            input_size (int): Number of input features.
            output_size (int): Number of output neurons.
            activation (str, optional): Activation function name ('relu', 'sigmoid', 'softmax'). Defaults to 'relu'.
            dropout_rate (float, optional): Dropout probability (0.0 to 1.0). Defaults to 0.0.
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
        Compute the forward pass of the layer.
        
        Performs linear transformation (Z = X·W + B) followed by activation.
        Applies dropout during training if dropout_rate > 0.
        
        Args:
            input_data (np.ndarray): Input matrix of shape (batch_size, input_size).
            training (bool, optional): Whether in training mode (enables dropout). Defaults to True.
            
        Returns:
            np.ndarray: Output matrix of shape (batch_size, output_size) after activation and dropout.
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
        Compute backward pass and update weights using gradient descent.
        
        Calculates gradients with respect to weights and biases, then updates them
        using the learning rate. Propagates the error to the previous layer.
        
        Args:
            output_error (np.ndarray): Gradient of loss with respect to layer output, shape (batch_size, output_size).
            learning_rate (float): Learning rate for weight updates.
            
        Returns:
            np.ndarray: Gradient of loss with respect to layer input, shape (batch_size, input_size).
        """
        if self.dropout_rate > 0.0 and self.dropout_mask is not None:
             output_error *= self.dropout_mask
             
        # dE/dZ calculation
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

        batch_size = output_error.shape[0]
        grad_weights = np.dot(self.input_data.T, d_z) / batch_size
        grad_biases = np.sum(d_z, axis=0, keepdims=True) / batch_size
        
        input_error = np.dot(d_z, self.weights.T)
        
        self.weights -= learning_rate * grad_weights
        self.biases -= learning_rate * grad_biases
        
        return input_error
