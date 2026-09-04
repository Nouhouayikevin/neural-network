##
## EPITECH PROJECT, 2025
## G-CNA-500-COT-5-1-neuralnetwork-22
## File description:
## network.py
##

from .layer import Layer
import numpy as np

class Network:
    def __init__(self):
        """
        Initialize an empty neural network.
        
        Layers can be added sequentially using the add() method.
        """
        self.layers = []
        
    def add(self, layer: Layer):
        """
        Add a layer to the network.
        
        Args:
            layer (Layer): A Layer instance to append to the network.
        """
        self.layers.append(layer)
        
    def forward(self, input_data: np.ndarray, training: bool = True) -> np.ndarray:
        """
        Propagate input through all layers (forward pass).
        
        Args:
            input_data (np.ndarray): Input data of shape (batch_size, input_features).
            training (bool, optional): Whether in training mode. Defaults to True.
            
        Returns:
            np.ndarray: Network output of shape (batch_size, output_features).
        """
        output = input_data
        for layer in self.layers:
            output = layer.forward(output, training=training)
        return output
    
    def backward(self, loss_grad: np.ndarray, learning_rate: float) -> np.ndarray:
        """
        Propagate error gradients backward through the network and update weights.
        
        Args:
            loss_grad (np.ndarray): Gradient of loss with respect to network output.
            learning_rate (float): Learning rate for weight updates.
            
        Returns:
            np.ndarray: Gradient of loss with respect to network input.
        """
        error = loss_grad
        
        for layer in reversed(self.layers):
            error = layer.backward(error, learning_rate)
        return error
    
    def predict(self, input_data: np.ndarray) -> np.ndarray:
        """
        Run forward pass in inference mode (no dropout).
        
        Args:
            input_data (np.ndarray): Input data for prediction.
            
        Returns:
            np.ndarray: Network predictions.
        """
        return self.forward(input_data, training=False)
        
    def save(self, filepath: str):
        """
        Serialize network to file.
        Dispatches to JSON or Binary based on extension.
        """
        if filepath.endswith('.json'):
            self._save_json(filepath)
        else:
            self._save_bin(filepath)

    def _save_json(self, filepath: str):
        """
        Serialize network to file (JSON)
        """
        data = []
        for layer in self.layers:
            layer_data = {
                "input_size": layer.input_size,
                "output_size": layer.output_size,
                "activation": layer.activation,
                "dropout_rate": layer.dropout_rate,
                "weights": layer.weights.tolist(),
                "biases": layer.biases.tolist()
            }
            data.append(layer_data)
            
        import json
        with open(filepath, 'w') as f:
            json.dump(data, f)
        # print(f"Network saved to {filepath}")

    def _save_bin(self, filepath: str):
        """
        Serialize network to file (Binary Custom Format)
        Structure:
        [HEADER] MYNN (4 bytes) + Version (4 bytes int) + N_Layers (4 bytes int)
        [LAYERS] For each layer:
            Input_Size (4b) + Output_Size (4b) + Dropout (4b float) 
            Activation_Len (4b) + Activation_Str (utf-8)
            Weights_Bytes_Len (4b) + Weights_Raw_Bytes
            Biases_Bytes_Len (4b) + Biases_Raw_Bytes
        """
        import struct
        
        with open(filepath, 'wb') as f:
            # HEADER: Magic 'MYNN', Version 1, Num Layers
            f.write(b'MYNN')
            f.write(struct.pack('ii', 1, len(self.layers)))
            
            for layer in self.layers:
                # Metadata
                act_bytes = layer.activation.encode('utf-8')
                
                # Input Size, Output Size, Dropout, Activation Len
                f.write(struct.pack('iif i', 
                    layer.input_size, 
                    layer.output_size, 
                    layer.dropout_rate,
                    len(act_bytes)
                ))
                f.write(act_bytes)
                
                # Weights & Biases (Raw Numpy Bytes)
                w_bytes = layer.weights.astype(np.float32).tobytes()
                b_bytes = layer.biases.astype(np.float32).tobytes()
                
                f.write(struct.pack('i', len(w_bytes)))
                f.write(w_bytes)
                
                f.write(struct.pack('i', len(b_bytes)))
                f.write(b_bytes)
        # print(f"Network saved to {filepath} (Binary)")
    
    @classmethod
    def load(cls, filepath: str):
        """
        Load network from file.
        Dispatches to JSON or Binary based on extension.
        """
        if filepath.endswith('.json'):
            return cls._load_json(filepath)
        else:
            return cls._load_bin(filepath)

    @classmethod
    def _load_json(cls, filepath: str):
        """
        Load network from file (JSON)
        """
        import json
        with open(filepath, 'r') as f:
            data = json.load(f)
            
        network = cls()
        for layer_data in data:
            layer = Layer(
                input_size=layer_data["input_size"],
                output_size=layer_data["output_size"],
                activation=layer_data["activation"],
                dropout_rate=layer_data.get("dropout_rate", 0.0)
            )
            layer.weights = np.array(layer_data["weights"])
            layer.biases = np.array(layer_data["biases"])
            network.add(layer)
            
        # print(f"Network loaded from {filepath}")
        return network

    @classmethod
    def _load_bin(cls, filepath: str):
        """
        Load network from file (Binary Format)
        """
        import struct
        
        network = cls()
        with open(filepath, 'rb') as f:
            # Check Header
            magic = f.read(4)
            if magic != b'MYNN':
                raise ValueError("Invalid Binary File: Wrong Magic Number")
            
            version, n_layers = struct.unpack('ii', f.read(8))
            
            for _ in range(n_layers):
                # Metadata
                input_size, output_size, dropout_rate, act_len = struct.unpack('iif i', f.read(16))
                activation = f.read(act_len).decode('utf-8')
                
                layer = Layer(input_size, output_size, activation, dropout_rate)
                
                # Weights
                w_len = struct.unpack('i', f.read(4))[0]
                w_bytes = f.read(w_len)
                layer.weights = np.frombuffer(w_bytes, dtype=np.float32).copy().reshape(input_size, output_size)
                
                # Biases
                b_len = struct.unpack('i', f.read(4))[0]
                b_bytes = f.read(b_len)
                layer.biases = np.frombuffer(b_bytes, dtype=np.float32).copy().reshape(1, output_size)
                
                network.add(layer)
                
        # print(f"Network loaded from {filepath} (Binary)")
        return network
