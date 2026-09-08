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

CLASSES = ["Nothing", "Check White", "Check Black", "Checkmate White", "Checkmate Black"]

def process(mode, load_file, chess_file, save_file=None):
    try:
        if mode == "train":
            target_save = save_file if save_file else load_file 
            
            print(f"Loading data from {chess_file}...")
            x_train, y_train = load_dataset(chess_file)
            print(f"Dataset loaded: {len(x_train)} samples.")
            
            if len(x_train) == 0:
                print("Error: Dataset is empty.")
                sys.exit(84)
            
            if os.path.exists(load_file):
                print(f"Loading existing network...")
                try:
                    network = Network.load(load_file)
                except:
                    network = setup_network()
            else:
                print(f"Creating new network...")
                network = setup_network()
            
            trainer = Trainer(network, learning_rate=0.1, batch_size=64)
            trainer.train(x_train, y_train, epochs=20)
            
            network.save(target_save)
            print("Training done.")
            
        elif mode == "predict":
            if not os.path.exists(load_file):
                print(f"Error: Network file {load_file} not found.", file=sys.stderr)
                sys.exit(84)
            
            network = Network.load(load_file)
            x_predict, _ = load_dataset(chess_file)
            
            predictions = network.predict(x_predict)
            
            for pred_probs in predictions:
                 # Argmax nous donne l'index de la probabilité la plus haute (0, 1, 2, 3 ou 4)
                 class_idx = np.argmax(pred_probs)
                 print(CLASSES[class_idx])
            
    except Exception as e:
        print(f"Execution Error: {e}", file=sys.stderr)
        sys.exit(84)

def setup_network():
    """Crée l'architecture du réseau"""
    network = Network()
    
    network.add(Layer(768, 128, "relu"))
    network.add(Layer(128, 64, "relu"))
    network.add(Layer(64, 5, "softmax"))
    
    return network