#!/usr/bin/env python3
##
## EPITECH PROJECT, 2025
## G-CNA-500-COT-5-1-neuralnetwork-22
## File description:
## my_torch_analyzer.py
##

import sys


def main():
    args = sys.argv[1:]
    from arg_parse import arg_parse
    mode, load_file, chess_file, save_file = arg_parse(args)
    
    from process import process
    process(mode, load_file, chess_file, save_file)

    return 0

if __name__ == "__main__":
    main()
