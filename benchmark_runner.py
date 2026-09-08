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

# --- CONFIGURATION ---
MODEL_FILE = "benchmark_model.bin"
 # On utilise un modèle à part pour pas casser le tien
DATASET_PATH = "dataset/all.txt"
 # Mets ici ton plus gros fichier de dataset
EPOCHS = 50 
# ---------------------

def run_benchmark():
    print(f" Starting Benchmark on {DATASET_PATH}...")
    print(f"   Target: {EPOCHS} epochs")
    
    # Commande d'entraînement (ajuste les arguments si besoin)
    # On force l'entraînement sur ce fichier spécifique
    cmd = ["./my_torch_analyzer.py", "--train", "--save", MODEL_FILE, MODEL_FILE, DATASET_PATH]

    start_time = time.time()
    
    # Lancement du processus
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )

    # Listes pour stocker les données du graphe
    epochs_list = []
    loss_list = []
    acc_list = []

    # Regex pour capturer les infos : "Epoch 1/50 - Loss: 0.65432 - Train Acc: 12.34%"
    # Adapte cette regex si ton format d'affichage dans process.py est différent !
    log_pattern = re.compile(r"Epoch (\d+)/(\d+) - Loss: ([\d.]+) - Train Acc: ([\d.]+)%")

    print("\n[Parsing Logs...]")
    
    try:
        for line in iter(process.stdout.readline, ''):
            if not line:
                break
            
            line = line.strip()
            # On affiche la ligne pour suivre
            print(f"   {line}")
            
            # Analyse de la ligne
            match = log_pattern.search(line)
            if match:
                epoch_curr = int(match.group(1))
                loss_val = float(match.group(3))
                acc_val = float(match.group(4))
                
                epochs_list.append(epoch_curr)
                loss_list.append(loss_val)
                acc_list.append(acc_val)
                
    except KeyboardInterrupt:
        print("\n⚠️ Benchmark interrupted by user.")
    
    process.wait()
    end_time = time.time()
    duration = end_time - start_time
    
    print(f"\n✅ Training finished in {duration:.2f} seconds.")

    if not epochs_list:
        print("❌ Error: No training data captured. Check your regex or your dataset.")
        return

    # --- GÉNÉRATION DES GRAPHIQUES ---
    generate_plots(epochs_list, loss_list, acc_list, duration)

def generate_plots(epochs, losses, accuracies, duration):
    print(f"📊 Generating benchmark_result.png...")
    
    plt.figure(figsize=(12, 6))

    # Graphe 1 : Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, losses, 'r-o', markersize=4, label='Loss')
    plt.title('Loss Convergence')
    plt.xlabel('Epochs')
    plt.ylabel('Cross-Entropy Loss')
    plt.grid(True)
    plt.legend()

    # Graphe 2 : Accuracy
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
    print(f"🎉 Graph saved to {os.path.abspath(filename)}")

if __name__ == "__main__":
    # Vérification que matplotlib est là
    try:
        import matplotlib
    except ImportError:
        print("❌ Matplotlib not installed. Run: pip install matplotlib")
        sys.exit(1)
        
    run_benchmark()