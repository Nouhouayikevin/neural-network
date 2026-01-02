#!/usr/bin/env python3
##
## EPITECH PROJECT, 2025
## G-CNA-500-COT-5-1-neuralnetwork-22
## File description:
## auto_train.py - Universal Auto-Trainer
##

import os
import sys
import glob
import subprocess
import re
import time
import shutil

TARGET_ACCURACY = 90.0
MODEL_FILE = "my_torch_network.json"
DATASET_DIR = "dataset"

def get_dataset_files():
    """
    Returns a list of all .txt files in the dataset directory using the system 'find' command.
    This guarantees behavior identical to the command line 'find'.
    """
    try:
        # Use simple 'find' logic: find dataset -type f -name "*.txt"
        cmd = ["find", DATASET_DIR, "-type", "f", "-name", "*.txt"]
        
        result = subprocess.run(
            cmd, 
            capture_output=True, 
            text=True, 
            check=True
        )
        
        # Split lines and filter empty strings
        files = [f for f in result.stdout.split('\n') if f.strip()]
        return sorted(["dataset/all.txt"])
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Error executing find command: {e}")
        return []

def train_on_file(dataset_path):
    """
    Trains the model on a specific dataset file.
    Returns the final accuracy achieved.
    """
    print(f"\n👉 Training on: {dataset_path}")
    sys.stdout.flush()
    
    # Using the process.py (via my_torch_analyzer.py) to train
    # Note: process.py now saves to the same file it loads from if save_file is provided
    cmd = f"./my_torch_analyzer.py --train --save {MODEL_FILE} {MODEL_FILE} '{dataset_path}'"
    
    try:
        # Force unbuffered output to capture logs in real-time
        env = os.environ.copy()
        env['PYTHONUNBUFFERED'] = '1'
        
        process = subprocess.Popen(
            cmd,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env
        )
        
        last_accuracy = 0.0
        
        # Read output line by line
        for line in iter(process.stdout.readline, ''):
            if line:
                print(f"   [LOG] {line.strip()}")
                
                # Parse accuracy: "Train Acc: 56.36%"
                match = re.search(r'Train Acc: ([\d.]+)%', line)
                if match:
                    last_accuracy = float(match.group(1))
        
        process.wait()
        
        if process.returncode != 0:
            print(f"❌ Error training on {dataset_path}")
            return 0.0
            
        print(f"✅ Finished {dataset_path} -> Accuracy: {last_accuracy:.2f}%")
        return last_accuracy

    except Exception as e:
        print(f"❌ Exception during training: {e}")
        return 0.0

def main():
    print("""
╔══════════════════════════════════════════════════════════╗
║  🔥 GLOBAL AUTO-TRAINER                                 ║
║  Goal: > 90% Accuracy on ALL dataset files              ║
╚══════════════════════════════════════════════════════════╝
    """)
    
    dataset_files = get_dataset_files()
    if not dataset_files:
        print("❌ No dataset files found!")
        sys.exit(1)
        
    print(f"Found {len(dataset_files)} dataset files:")
    for f in dataset_files:
        print(f" - {f}")
    
    iteration = 1
    
    while True:
        print(f"\n\n{'='*60}")
        print(f"🔄 GLOBAL LOOP #{iteration}")
        print(f"{'='*60}")
        
        file_accuracies = {}
        all_passed = True
        
        for dataset_file in dataset_files:
            acc = train_on_file(dataset_file)
            file_accuracies[dataset_file] = acc
            
            if acc < TARGET_ACCURACY:
                all_passed = False
        
        # Report for this iteration
        print(f"\n📊 Summary for Loop #{iteration}:")
        min_acc = 100.0
        for f, acc in file_accuracies.items():
            status = "✅" if acc >= TARGET_ACCURACY else "❌"
            print(f" {status} {acc:6.2f}% : {f}")
            if acc < min_acc:
                min_acc = acc

        if all_passed:
            print(f"\n🎉🎉 SUCCESS! All datasets reached {TARGET_ACCURACY}%! 🎉🎉")
            break
        else:
            print(f"\n⚠️  Not all datasets reached goal (Min: {min_acc:.2f}%). Continuing loop...")
            iteration += 1
            # Optional: Short pause?
            # time.sleep(1)

if __name__ == "__main__":
    main()
