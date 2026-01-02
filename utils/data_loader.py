##
## EPITECH PROJECT, 2025
## G-CNA-500-COT-5-1-neuralnetwork-22
## File description:
## data_loader.py
##

import numpy as np

from .fen import encode_fen, encode_label
import os

def load_dataset(filepath: str):
    """
    Loads FEN strings and labels from a file.
    Returns (X, Y) as numpy arrays.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"file not found: {filepath}")
        
    x_data = []
    y_data = []
    
    with open(filepath, 'r') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
                
            # "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 Check White"
            parts = line.split()
            raw_label = parts[-1]
            label = None
            fen_parts = parts[:]
            
            if raw_label in ["White", "Black"] and len(parts) > 1:
                potential_label = parts[-2]
                if potential_label in ["Check", "Checkmate", "Nothing"]:
                    label = potential_label
                    fen_parts = parts[:-2]
            elif raw_label in ["Check", "Checkmate", "Nothing"]:
                label = raw_label
                fen_parts = parts[:-1]

            fen_part = " ".join(fen_parts)
            board_fen = fen_part.split()[0] 
            
            try:
                x_vec = encode_fen(board_fen)
                
                if label:
                    y_vec = encode_label(label)
                else:
                    y_vec = np.array([1, 0, 0], dtype=np.float32)
                
                x_data.append(x_vec)
                y_data.append(y_vec)
            except ValueError as e:
                pass
                
    return np.array(x_data, dtype=np.float32), np.array(y_data, dtype=np.float32)
