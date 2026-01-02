##
## EPITECH PROJECT, 2025
## G-CNA-500-COT-5-1-neuralnetwork-22
## File description:
## trainer.py
##


##
## EPITECH PROJECT, 2025
## G-CNA-500-COT-5-1-neuralnetwork-22
## File description:
## trainer.py
##

import numpy as np
from my_torch.network import Network

class Trainer:
    def __init__(self, network: Network, learning_rate: float = 0.01, batch_size: int = 32):
        self.network = network
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.history = []  # Pour stocker les courbes d'erreur si besoin plus tard

    def _get_mini_batches(self, X: np.ndarray, y: np.ndarray):
        """
        Méthode privée pour générer les mini-batchs (Ta logique Sgd).
        """
        n_samples = X.shape[0]
        indices = np.arange(n_samples)
        np.random.shuffle(indices)  # Le shuffle crucial !
        
        for start_idx in range(0, n_samples, self.batch_size):
            end_idx = min(start_idx + self.batch_size, n_samples)
            batch_indices = indices[start_idx:end_idx]
            yield X[batch_indices], y[batch_indices]

    def tsrain(self, x_train: np.ndarray, y_train: np.ndarray, epochs: int, x_val=None, y_val=None) -> None:
        """
        Main training loop with Mini-Batch SGD.
        """
        print(f"Starting training: {epochs} epochs, Batch size {self.batch_size}, LR {self.learning_rate}")

        for epoch in range(epochs):
            epoch_loss = 0
            correct_predictions = 0
            total_samples = 0
            
            # Utilisation de ta méthode interne de mini-batchs
            for x_batch, y_batch in self._get_mini_batches(x_train, y_train):
                
                # 1. Forward (Training mode = True pour le Dropout)
                predictions = self.network.forward(x_batch, training=True)
                
                # 2. Loss Calculation (Cross-Entropy)
                # Gradient pour CrossEntropy+Softmax : (Pred - Target)
                loss_grad = (predictions - y_batch) / self.batch_size
                
                # Cross-Entropy loss: -sum(y * log(pred))
                # Add small epsilon to avoid log(0)
                epsilon = 1e-15
                predictions_clipped = np.clip(predictions, epsilon, 1 - epsilon)
                batch_loss = -np.sum(y_batch * np.log(predictions_clipped)) / len(x_batch)
                epoch_loss += batch_loss
                
                # 3. Accuracy Calculation (Logic Chess/Classification)
                pred_classes = np.argmax(predictions, axis=1)
                true_classes = np.argmax(y_batch, axis=1)
                correct_predictions += np.sum(pred_classes == true_classes)
                
                total_samples += len(x_batch)
                
                # 4. Backward & Update
                # Le backward propage l'erreur et layer.py met à jour les poids
                self.network.backward(loss_grad, self.learning_rate)

            # Calcul des stats de l'époque
            avg_loss = epoch_loss / (len(x_train) / self.batch_size)
            accuracy = correct_predictions / total_samples * 100
            
            # Gestion de la validation (si fournie)
            val_info = ""
            if x_val is not None and y_val is not None:
                val_acc = self.evaluate(x_val, y_val)
                val_info = f"- Val Acc: {val_acc:.2f}%"

            print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.5f} - Train Acc: {accuracy:.2f}% {val_info}")
            
            # On garde l'historique
            self.history.append({'loss': avg_loss, 'accuracy': accuracy})
            
    def evaluate(self, x_val: np.ndarray, y_val: np.ndarray) -> float:
        """
        Compute accuracy on validation set (No training, no dropout).
        """
        # 1. Forward en mode 'training=False' (Désactive le Dropout)
        predictions = self.network.forward(x_val, training=False)
        
        # 2. Accuracy Calculation
        pred_classes = np.argmax(predictions, axis=1)
        true_classes = np.argmax(y_val, axis=1)
        
        correct = np.sum(pred_classes == true_classes)
        accuracy = correct / len(x_val) * 100
        
        return accuracy