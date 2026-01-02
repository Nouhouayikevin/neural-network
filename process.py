#!/usr/bin/env python3
##
## EPITECH PROJECT, 2025
## G-CNA-500-COT-5-1-neuralnetwork-22
## File description:
## process.py
##

from my_torch.network import Network
from my_torch.layer import Layer
from training.trainer import Trainer
from utils.data_loader import load_dataset
import numpy as np
import os
import sys

def process(mode, load_file, chess_file, save_file=None):
    try:
        if mode == "train":
            target_save = save_file if save_file else load_file 
            
            # print(f"Loading data from {chess_file}...")
            x_train, y_train = load_dataset(chess_file)
            # print(f"Dataset loaded: {len(x_train)} samples.")
            
            if len(x_train) == 0:
                print("Error: Dataset is empty.")
                sys.exit(84)
            
            if os.path.exists(load_file):
                # print(f"Loading existing network from {load_file}...")
                try:
                    network = Network.load(load_file)
                except:
                    # print(f"Failed to load {load_file}, creating new network.")
                    network = Network()
                    network.add(Layer(64, 256, "relu"))
                    network.add(Layer(256, 128, "relu"))
                    network.add(Layer(64, 3, "softmax"))
            else:
                # print(f"Creating new network...")
                network = Network()
                # 64 Inputs (FEN) -> 256 Hidden -> 128 Hidden -> 3 Outputs (Check/Mate/Nothing)
                network.add(Layer(64, 256, "relu"))
                network.add(Layer(256, 128, "relu"))
                network.add(Layer(128, 3, "softmax"))
            
            trainer = Trainer(network, learning_rate=0.01, batch_size=32)
            trainer.train(x_train, y_train, epochs=50)
            
            network.save(target_save)
            
        elif mode == "predict":
            if not os.path.exists(load_file):
                print(f"Error: Network file {load_file} not found for prediction.", file=sys.stderr)
                sys.exit(84)
            
            network = Network.load(load_file)
            
            x_predict, _ = load_dataset(chess_file)
            
            predictions = network.predict(x_predict)
            
            classes = ["Nothing", "Check", "Checkmate"]
            for pred_probs in predictions:
                 class_idx = np.argmax(pred_probs)
                 print(classes[class_idx])
            
    except Exception as e:
        print(f"Execution Error: {e}", file=sys.stderr)
        sys.exit(84)
