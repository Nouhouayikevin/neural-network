#!/usr/bin/env python3
##
## EPITECH PROJECT, 2025
## G-CNA-500-COT-5-1-neuralnetwork-22
## File description:
## arg_parse.py
##

import sys

USAGE = """
USAGE
    ./my_torch_analyzer [--predict | --train [--save SAVEFILE]] LOADFILE CHESSFILE
DESCRIPTION
    --train     Launch the neural network in training mode. Each chessboard in FILE must
contain inputs to send to the neural network in FEN notation and the expected output
separated by space. If specified, the newly trained neural network will be saved in
SAVEFILE. Otherwise, it will be saved in the original LOADFILE.
    --predict   Launch the neural network in prediction mode. Each chessboard in FILE must
contain inputs to send to the neural network in FEN notation, and optionally an expected
output.
    --save      Save neural network into SAVEFILE. Only works in train mode.

    LOADFILE    File containing an artificial neural network
    CHESSFILE    File containing chessboards
"""

def print_usage(exit_code=0):
    print(USAGE)
    sys.exit(exit_code)

def error_exit(msg):
    print(f"Error: {msg}", file=sys.stderr)
    print_usage(84)

def arg_parse(args):
    if "--help" in args or "-h" in args:
        print_usage(0)
    
    if len(args) == 0:
        print_usage(84)

    mode = None
    save_file = None
    load_file = None
    chess_file = None
    
    if "--train" in args and "--predict" in args:
        error_exit("Cannot use both --train and --predict")
    
    if "--train" in args:
        mode = "train"
        args.remove("--train")
        if "--save" in args:
            try:
                save_idx = args.index("--save")
                if save_idx + 1 >= len(args):
                    error_exit("--save requires an argument")
                save_file = args[save_idx + 1]
                del args[save_idx:save_idx+2]
            except ValueError:
                pass
    elif "--predict" in args:
        mode = "predict"
        args.remove("--predict")
        if "--save" in args:
            error_exit("--save only works in train mode")
    else:
        error_exit("Mode (--train or --predict) is required")


    if len(args) != 2:
        error_exit(f"Expected 2 arguments (LOADFILE CHESSFILE), got {len(args)}: {args}")
        
    load_file = args[0]
    chess_file = args[1]
    
    return mode, load_file, chess_file, save_file
