##
## EPITECH PROJECT, 2025
## G-CNA-500-COT-5-1-neuralnetwork-22
## File description:
## Makefile
##


NAME = my_torch_analyzer
SRC = my_torch_analyzer.py

all: $(NAME)

$(NAME):
	cp $(SRC) $(NAME)
	chmod +x $(NAME)

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

fclean: clean
	rm -f $(NAME)

re: fclean all

.PHONY: all clean fclean re
