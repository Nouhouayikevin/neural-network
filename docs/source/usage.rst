User Guide
==========

Usage
-----

**Training a model:**

.. code-block:: bash

    ./my_torch_analyzer --train dataset.txt --save model.bin

This command trains the network on ``dataset.txt`` and saves the resulting weights to ``model.bin``.

**Running Predictions:**

.. code-block:: bash

    ./my_torch_analyzer --predict model.bin dataset_to_predict.txt

The program will output the predicted class for each FEN line in the input file.

**Dataset Format:**
The input dataset should be a text file where each line contains a FEN string followed by its label (e.g., ``rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 Nothing``).

Installation
------------
Ensure you have Python 3 and NumPy installed:
::

    pip install numpy

Training the Model
------------------
To train the network on a dataset:

.. code-block:: bash

    ./my_torch_analyzer --train dataset.txt --save my_model.nn

Predicting
----------
To analyze FEN strings from a file:

.. code-block:: bash

    ./my_torch_analyzer --predict my_model.nn

File Formats
------------
*   **Dataset:** Text file with one FEN string per line, followed by the label (e.g., ``... Check White``).
*   **Model (.nn):** JSON or Binary file storing architecture configuration, weights, and biases.