#!/usr/bin/env python3
##
## EPITECH PROJECT, 2025
## prediction
## File description:
## predict
##

import numpy as np
import sys
import os
from my_torch.network import Network

CLASSES = ["Nothing", "Check", "Checkmate"]


class PredictionMode:
    def __init__(self, network_file: str):
        if not os.path.exists(network_file):
            raise FileNotFoundError(f"Network file {network_file} not found")

        self.network = Network.load(network_file)

    def predict_batch(self, x_data: np.ndarray):
        """
        Predicts a list of positions
        """
        for x in x_data:
            output = self.network.forward(x)

            #security
            output = np.asarray(output, dtype=np.float32)

            class_idx = int(np.argmax(output))
            yield CLASSES[class_idx]

    def run(self, chess_file: str):
        from utils.data_loader import load_dataset

        x_data, _ = load_dataset(chess_file)

        for prediction in self.predict_batch(x_data):
            print(prediction)
