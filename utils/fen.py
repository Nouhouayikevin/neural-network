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
    Transform a FEN string into a One-Hot encoded vector of size 768.
    
    This function converts a chess board position from FEN notation into a numerical
    representation suitable for neural network input. Each of the 64 squares is encoded
    using 12 binary features (one for each piece type), resulting in 768 total features.
    
    Args:
        board_fen (str): The board portion of a FEN string (e.g., "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR").
        
    Returns:
        np.ndarray: A one-hot encoded vector of shape (768,) where each group of 12 consecutive
                    elements represents one square, with a 1.0 indicating the piece present.
                    
    Raises:
        ValueError: If the FEN string does not contain exactly 8 rows.
        
    Example:
        >>> fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
        >>> encoded = encode_fen(fen)
        >>> encoded.shape
        (768,)
    """
    input_vector = np.zeros(768, dtype=np.float32)
    
    rows = board_fen.split('/')
    if len(rows) != 8:
         raise ValueError(f"Invalid FEN rows: {board_fen}")

    current_square = 0 # From 0 to 63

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
    Encode a text label as a one-hot vector for classification.
    
    Converts chess game state labels into one-hot encoded vectors suitable for
    neural network training and prediction.
    
    Args:
        label (str): The game state label. Valid values are:
                    - "Nothing": No check or checkmate
                    - "Check White": White king is in check
                    - "Check Black": Black king is in check  
                    - "Checkmate White": White king is checkmated
                    - "Checkmate Black": Black king is checkmated
                    
    Returns:
        np.ndarray: A one-hot encoded vector of shape (5,) with dtype float32.
                    Returns the "Nothing" encoding if label is not recognized.
                    
    Example:
        >>> encode_label("Check White")
        array([0., 1., 0., 0., 0.], dtype=float32)
    """
    if label not in LABEL_MAP:
        return LABEL_MAP["Nothing"]
    return LABEL_MAP[label]