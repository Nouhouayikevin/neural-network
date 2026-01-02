##
## EPITECH PROJECT, 2025
## G-CNA-500-COT-5-1-neuralnetwork-22
## File description:
## activations.py
##

import numpy as np

class Activation:
    """Namespace for activation functions and their derivatives."""
    
    @staticmethod
    def sigmoid(x: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-x))
    
    @staticmethod
    def sigmoid_prime(x: np.ndarray) -> np.ndarray:
        # In MLP backprop: delta = error * sigmoid_prime(z). 
        # But efficiently: delta = error * (a * (1-a)) where a = sigmoid(z).
        s = 1 / (1 + np.exp(-x))
        return s * (1 - s)
    
    @staticmethod
    def relu(x: np.ndarray) -> np.ndarray:
        return np.maximum(0, x)
    
    @staticmethod
    def relu_prime(x: np.ndarray) -> np.ndarray:
        return (x > 0).astype(float)
        
    @staticmethod
    def softmax(x: np.ndarray) -> np.ndarray:
        # Numerically stable softmax
        exps = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exps / np.sum(exps, axis=-1, keepdims=True)
