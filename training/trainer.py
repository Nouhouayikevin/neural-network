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
        self.history = [] 

    def _get_mini_batches(self, X: np.ndarray, y: np.ndarray):
        """
        Génère des mini-batchs aléatoires.
        """
        n_samples = X.shape[0]
        indices = np.arange(n_samples)
        np.random.shuffle(indices)
        
        for start_idx in range(0, n_samples, self.batch_size):
            end_idx = min(start_idx + self.batch_size, n_samples)
            batch_indices = indices[start_idx:end_idx]
            
            # On yield une copie pour éviter les problèmes de référence
            yield X[batch_indices], y[batch_indices]

    def train(self, x_train: np.ndarray, y_train: np.ndarray, epochs: int, x_val=None, y_val=None) -> None:
        """
        Boucle d'entraînement principale (Mini-Batch SGD).
        """
        print(f"Starting training: {epochs} epochs, Batch size {self.batch_size}, LR {self.learning_rate}")

        for epoch in range(epochs):
            epoch_loss = 0
            correct_predictions = 0
            total_samples = 0
            
            for x_batch, y_batch in self._get_mini_batches(x_train, y_train):
                current_batch_size = len(x_batch)
                
                # 1. Forward
                predictions = self.network.forward(x_batch, training=True)
                
                # 2. Calcul du gradient (Softmax + CrossEntropy combinés)
                # Formule : (Pred - Target)
                loss_grad = (predictions - y_batch) / current_batch_size
                
                # 3. Calcul de la Loss (Pour l'affichage uniquement)
                epsilon = 1e-15
                predictions_clipped = np.clip(predictions, epsilon, 1 - epsilon)
                batch_loss = -np.sum(y_batch * np.log(predictions_clipped)) / current_batch_size
                epoch_loss += batch_loss
                
                # 4. Calcul de l'Accuracy
                pred_classes = np.argmax(predictions, axis=1)
                true_classes = np.argmax(y_batch, axis=1)
                correct_predictions += np.sum(pred_classes == true_classes)
                
                total_samples += current_batch_size
                
                # 5. Backward & Update
                self.network.backward(loss_grad, self.learning_rate)

            # Stats de l'époque
            # Nombre de batchs moyen par époque pour la moyenne de la loss
            num_batches = int(np.ceil(len(x_train) / self.batch_size))
            avg_loss = epoch_loss / num_batches
            accuracy = (correct_predictions / total_samples) * 100
            
            val_info = ""
            if x_val is not None and y_val is not None:
                val_acc = self.evaluate(x_val, y_val)
                val_info = f"- Val Acc: {val_acc:.2f}%"

            print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.5f} - Train Acc: {accuracy:.2f}% {val_info}")
            
            self.history.append({'loss': avg_loss, 'accuracy': accuracy})
            
    def evaluate(self, x_val: np.ndarray, y_val: np.ndarray) -> float:
        """
        Calcule l'accuracy sur un set de validation (Sans dropout).
        """
        predictions = self.network.forward(x_val, training=False)
        
        pred_classes = np.argmax(predictions, axis=1)
        true_classes = np.argmax(y_val, axis=1)
        
        correct = np.sum(pred_classes == true_classes)
        accuracy = (correct / len(x_val)) * 100
        
        return accuracy