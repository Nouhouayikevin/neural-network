##
## EPITECH PROJECT, 2025
## G-CNA-500-COT-5-1-neuralnetwork-22
## File description:
## fen.py
##

import numpy as np

PIECE_INDEX = {
    'P': 0, 'N': 1, 'B': 2, 'R': 3, 'Q': 4, 'K': 5,
    'p': 6, 'n': 7, 'b': 8, 'r': 9, 'q': 10, 'k': 11
}

LABEL_MAP = {
    "Nothing":         np.array([1, 0, 0, 0, 0], dtype=np.float32),
    "Check White":     np.array([0, 1, 0, 0, 0], dtype=np.float32),
    "Check Black":     np.array([0, 0, 1, 0, 0], dtype=np.float32),
    "Checkmate White": np.array([0, 0, 0, 1, 0], dtype=np.float32),
    "Checkmate Black": np.array([0, 0, 0, 0, 1], dtype=np.float32)
}

def encode_fen(board_fen: str) -> np.ndarray:
    """
    Transforme la string FEN en vecteur One-Hot de taille 768.
    (64 cases * 12 types de pièces)
    """
    input_vector = np.zeros(768, dtype=np.float32)
    
    rows = board_fen.split('/')
    if len(rows) != 8:
         raise ValueError(f"Invalid FEN rows: {board_fen}")

    current_square = 0 # De 0 à 63

    for row in rows:
        for char in row:
            if char.isdigit():
                current_square += int(char)
            elif char in PIECE_INDEX:
                piece_id = PIECE_INDEX[char]
                
                feature_index = (current_square * 12) + piece_id
                
                if feature_index < 768:
                    input_vector[feature_index] = 1.0
                
                current_square += 1
            else:
                pass

    return input_vector

def encode_label(label: str) -> np.ndarray:
    """
    Encode a text label as a one-hot vector
    """
    if label not in LABEL_MAP:
        return LABEL_MAP["Nothing"]
    return LABEL_MAP[label]