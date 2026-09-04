#!/usr/bin/env python3
##
## EPITECH PROJECT, 2025
## benchmark_runner.py
## Description: Runs training, captures metrics, and plots benchmark graphs.
##

import subprocess
import re
import time
import matplotlib.pyplot as plt
import sys
import os


MODEL_FILE = "benchmark_model.bin"
DATASET_PATH = "dataset/all.txt"
EPOCHS = 50 


def run_benchmark():
    # print(f" Starting Benchmark on {DATASET_PATH}...")
    # print(f"   Target: {EPOCHS} epochs")
    
    cmd = ["./my_torch_analyzer.py", "--train", "--save", MODEL_FILE, MODEL_FILE, DATASET_PATH]

    start_time = time.time()
    
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )

    epochs_list = []
    loss_list = []
    acc_list = []

    #  "Epoch 1/50 - Loss: 0.65432 - Train Acc: 12.34%"
    log_pattern = re.compile(r"Epoch (\d+)/(\d+) - Loss: ([\d.]+) - Train Acc: ([\d.]+)%")

    print("\n[Parsing Logs...]")
    
    try:
        for line in iter(process.stdout.readline, ''):
            if not line:
                break
            
            line = line.strip()
            print(f"   {line}")
            
            match = log_pattern.search(line)
            if match:
                epoch_curr = int(match.group(1))
                loss_val = float(match.group(3))
                acc_val = float(match.group(4))
                
                epochs_list.append(epoch_curr)
                loss_list.append(loss_val)
                acc_list.append(acc_val)
                
    except KeyboardInterrupt:
        print("\n Benchmark interrupted by user.")
    
    process.wait()
    end_time = time.time()
    duration = end_time - start_time
    
    print(f"\n Training finished in {duration:.2f} seconds.")

    if not epochs_list:
        print(" Error: No training data captured. Check your regex or your dataset.")
        return

    generate_plots(epochs_list, loss_list, acc_list, duration)

def generate_plots(epochs, losses, accuracies, duration):
    print(f" Generating benchmark_result.png...")
    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, losses, 'r-o', markersize=4, label='Loss')
    plt.title('Loss Convergence')
    plt.xlabel('Epochs')
    plt.ylabel('Cross-Entropy Loss')
    plt.grid(True)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, accuracies, 'b-o', markersize=4, label='Accuracy')
    plt.title(f'Accuracy (Final: {accuracies[-1]:.2f}%)')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.grid(True)
    plt.legend()

    plt.suptitle(f'Benchmark Report\nDuration: {duration:.2f}s | Final Acc: {accuracies[-1]:.2f}%', fontsize=14)
    plt.tight_layout()

    filename = "benchmark_result.png"
    plt.savefig(filename)
    
    print(f" Graph saved to {os.path.abspath(filename)}")

if __name__ == "__main__":
    try:
        import matplotlib
    except ImportError:
        sys.exit(1)
        
    run_benchmark()