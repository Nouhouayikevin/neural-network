##
## EPITECH PROJECT, 2025
## G-CNA-500-COT-5-1-neuralnetwork-22
## File description:
## data_loader.py
##

import numpy as np
import os
from .fen import encode_fen, encode_label

def load_dataset(filepath: str):
    """
    Loads FEN strings and labels from a file.
    Returns (X, Y) as numpy arrays.
    Compatible with Prediction Mode (No labels).
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"file not found: {filepath}")
        
    x_data = []
    y_data = []
    
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue                
            parts = line.split()

            fen_string = parts[0]
            label_text = None 
            
            if len(parts) > 1:
                raw_label = parts[-1]
                
                if raw_label in ["White", "Black"] and len(parts) > 2:
                    potential_type = parts[-2]
                    if potential_type in ["Check", "Checkmate"]:
                        label_text = f"{potential_type} {raw_label}"
                
                elif raw_label == "Nothing":
                    label_text = "Nothing"

            try:
                x_vec = encode_fen(fen_string)
                
                if label_text:
                    y_vec = encode_label(label_text)
                else:
                    y_vec = np.array([1, 0, 0, 0, 0], dtype=np.float32)
                
                x_data.append(x_vec)
                y_data.append(y_vec)
            except ValueError:
                continue
                
    return np.array(x_data, dtype=np.float32), np.array(y_data, dtype=np.float32)
