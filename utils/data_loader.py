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
    Charge les FEN et les labels.
    Gère les lignes comme : "rnbq... 0 1 Check White"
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
            if parts[-1] in ["White", "Black"]:
                label_text = f"{parts[-2]} {parts[-1]}"
                fen_string = parts[0]
            
            elif parts[-1] == "Nothing":
                label_text = "Nothing"
                fen_string = parts[0]
            
            else:
                print("Nooooooooooooo")
                continue

            try:
                x_vec = encode_fen(fen_string)
                y_vec = encode_label(label_text)
                
                x_data.append(x_vec)
                y_data.append(y_vec)
            except ValueError:
                continue
                
    return np.array(x_data, dtype=np.float32), np.array(y_data, dtype=np.float32)