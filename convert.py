#!/usr/bin/env python3
import sys
import numpy as np
from my_torch.network import Network

def main():
    if len(sys.argv) != 3:
        print("Usage: ./convert.py <input.json> <output.bin>")
        sys.exit(1)
        
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    
    print(f"Loading {input_file}...")
    try:
        net = Network.load(input_file)
    except Exception as e:
        print(f"Error loading: {e}")
        sys.exit(1)
        
    print(f"Saving to {output_file}...")
    net.save(output_file)
    print("Done.")
    
    # Verification
    print("Verifying reload...")
    net_bin = Network.load(output_file)
    
    # Check weights strict equality
    for l1, l2 in zip(net.layers, net_bin.layers):
        if not np.allclose(l1.weights, l2.weights):
            print("ERROR: Weights mismatch!")
            sys.exit(1)
        if not np.allclose(l1.biases, l2.biases):
            print("ERROR: Biases mismatch!")
            sys.exit(1)
            
    print("SUCCESS: Models are identical.")

if __name__ == "__main__":
    main()
