Introduction
============

This project consists of creating a Deep Learning library 'from scratch' (using only NumPy)
and applying it to the detection of chess states (Check, Checkmate, Nothing).

We aim to demonstrate a deep understanding of the mathematical foundations of neural networks
by implementing layers, activation functions, backpropagation, and optimization algorithms manually,
without relying on high-level frameworks like PyTorch or TensorFlow.

Project Goal
------------
The main objective of this project is to demystify neural networks by re-implementing core components:
*   Forward and Backward propagation.
*   Activation functions (ReLU, Sigmoid, Softmax).
*   Optimizers (Stochastic Gradient Descent).

The library is applied to a specific use case: **Chess Analysis**. The model predicts the state of a chess board (Check, Checkmate, or Nothing) based on a FEN string input.