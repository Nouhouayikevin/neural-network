Conclusion
==========

We have successfully implemented a fully functional Deep Learning library from scratch using only NumPy. 
This project allowed us to master the internal mechanisms of neural networks, including:

- **Matrix Calculus**: Efficient implementation of forward and backward passes.
- **Optimization**: Implementation of SGD with Momentum to solve the vanishing gradient problem in high-dimensional spaces (768 inputs).
- **Architecture Design**: Creating a topology capable of distinguishing complex chess states.

Difficulties Encountered
------------------------
- **Gradient Stability**: We initially faced issues with vanishing gradients. Implementing **He Initialization** and **Relu** activations solved this.
- **Input Dimension**: Switching from a scalar 64-input representation to a 768-input One-Hot encoding was the key breakthrough that allowed the model to "see" the board geometry correctly.
- **Optimizer**: Vanilla SGD was too slow for the sparse input space. Adding **Momentum** was critical to reaching the 90%+ accuracy target.

Future Improvements
-------------------
- **CNNs**: Implementing Convolutional Neural Networks to better capture spatial locality on the board.
- **Draw Detection**: Expanding the output classes to handle stalemate and draw conditions.
- **GPU Support**: Porting the matrix operations to CuPy for CUDA acceleration.
