Technical & Mathematical Choices
================================

This section justifies our design implementation decisions.

Input Encoding: 768 Features
----------------------------
We chose a **One-Hot Encoding** approach representing the board as **768 inputs** (64 squares × 12 piece types).
This spatialization avoids ordinal biases (e.g., treating a Pawn < King as if they were numerical values) which occurs with simpler scalar representations.
Each input neuron corresponds to the presence of a specific piece on a specific square.

Activation Functions
--------------------
*   **ReLU (Rectified Linear Unit):** Used for hidden layers to prevent the Vanishing Gradient problem and accelerate convergence.
    .. math:: f(x) = \max(0, x)

*   **Softmax:** Used for the output layer to provide a probability distribution over the 5 classes.
    .. math:: \sigma(z)_i = \frac{e^{z_i}}{\sum_{j=1}^K e^{z_j}}

Optimization
------------
We implemented **Mini-Batch SGD (Stochastic Gradient Descent)**.
*   **Loss Function:** Categorical Cross-Entropy.
*   **Initialization:** He Initialization is used for weights to match the ReLU activation variance.