##
## EPITECH PROJECT, 2025
## G-CNA-500-COT-5-1-neuralnetwork-22
## File description:
## fen.py
##

import numpy as np

PIECE_MAP = {
    'P': 1,  'N': 2,  'B': 3,  'R': 4,  'Q': 5,  'K': 6,
    'p': -1, 'n': -2, 'b': -3, 'r': -4, 'q': -5, 'k': -6
}

LABEL_MAP = {
    "Nothing":   np.array([1, 0, 0], dtype=np.float32),
    "Check":     np.array([0, 1, 0], dtype=np.float32),
    "Checkmate": np.array([0, 0, 1], dtype=np.float32)
}


def encode_fen(board_fen: str) -> np.ndarray:
    """
    Encode only the plateau portion of the FEN
    numpy vector of size (64,)
    """
    encoded = []

    for row in board_fen.split('/'):
        for char in row:
            if char.isdigit():
                encoded.extend([0] * int(char))
            elif char in PIECE_MAP:
                encoded.append(PIECE_MAP[char])
            else:
                raise ValueError(f"Invalid FEN character: {char}")

    if len(encoded) != 64:
        raise ValueError("Invalid FEN: board does not contain 64 squares")

    return np.array(encoded, dtype=np.float32)


def encode_label(label: str) -> np.ndarray:
    """
    Encode a text label as a one-hot vector
    """
    if label not in LABEL_MAP:
        raise ValueError(f"Unknown label: {label}")

    return LABEL_MAP[label]


"""
def fen_to_tensor(fen: str) -> np.ndarray:
    
    Parses a FEN string into a numerical vector.
    Implement the mapping (Board -> Array).
    
    return np.zeros(64)

def label_to_vector(label: str) -> np.ndarray:
    
    Converts 'Check', 'Checkmate', 'Nothing' to one  vector.
    return np.zeros(3)
"""
