Project Architecture
====================

The project is structured into three main components:

1. **Library (`my_torch/`)**
   Contains the core mathematical logic and building blocks of the neural network:
   - ``Layer``: Represents a dense layer with weights, biases, and activation.
   - ``Network``: Manages a stack of layers and handles forward/backward passes.
   - ``Trainer``: Implements the training loop and validation logic.

2. **Application (`my_torch_analyzer`)**
   Handles the user interface (CLI) and orchestrates the program execution.
   It parses arguments implies specific modes (Train vs Predict).

3. **Data Processing (`utils/`)**
   - ``fen.py``: Responsible for transforming FEN (Forsyth-Edwards Notation) strings into numerical tensors using One-Hot Encoding.
   - ``data_loader.py``: Efficiently streams dataset files for the training loop.

Directory Structure
-------------------

.. code-block:: text

    root/
    ├── my_torch/           # The Deep Learning Library
    │   ├── network.py      # Manages layers and propagation
    │   ├── layer.py        # Dense layer implementation
    │   └── activations.py  # Math functions (ReLU, Softmax...)
    ├── utils/              # Data processing tools
    │   ├── fen.py          # FEN parsing logic
    │   └── data_loader.py  # Dataset management
    ├── my_torch_analyzer.py # Main executable (CLI)
    └── training/           # Training loops

Logic Flow
----------
1.  **Parsing:** The FEN string is converted into a 768-size vector (One-Hot Encoding).
2.  **Inference:** The vector passes through the ``Network`` composed of multiple ``Layer`` instances.
3.  **Output:** A Softmax layer outputs probabilities for the 5 possible states.