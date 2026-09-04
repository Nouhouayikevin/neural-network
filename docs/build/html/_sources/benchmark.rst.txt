Benchmarks & Results
====================

We have achieved **94.14%** accuracy on the global dataset, surpassing our initial target of 90%.

Training Progress
-----------------

The model showed continuous improvement during training:

**Initial Milestone: 91.33% Accuracy**

.. image:: _static/benchmark_91.png
   :width: 600px
   :align: center
   :alt: Benchmark Results - 91.33% Accuracy

**Final Result: 94.14% Accuracy**

.. image:: _static/benchmark_94.png
   :width: 600px
   :align: center
   :alt: Benchmark Results - 94.14% Accuracy

Learning Curve Analysis
-----------------------

The graphs demonstrate rapid loss convergence during the first 20 epochs, indicating effective learning thanks to:

- **Cross-Entropy Loss**: Optimal for multi-class classification
- **SGD Optimizer**: Efficient weight updates with proper learning rate
- **He Initialization**: Prevents vanishing gradients in ReLU layers

Performance
-----------
The model is capable of processing thousands of positions per second during inference, making it suitable for real-time chess analysis.