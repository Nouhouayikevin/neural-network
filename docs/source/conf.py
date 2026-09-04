# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information
import os
import sys
sys.path.insert(0, os.path.abspath('../../'))
project = 'My Torch'
copyright = '2026, NOUHOUAYI Kévin, OKE Julcinia, VIGNON renaud-marie'
author = 'NOUHOUAYI Kévin, OKE Julcinia, VIGNON renaud-marie'
release = '1.0'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    'sphinx.ext.autodoc',     # Lit tes docstrings
    'sphinx.ext.viewcode',    # Ajoute un lien vers le code source
    'sphinx.ext.napoleon',    # Supporte le style Google/NumPy
    'sphinx.ext.mathjax',     # Pour écrire des formules maths (LaTeX)
]

templates_path = ['_templates']
exclude_patterns = []



# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'sphinx_rtd_theme'
html_static_path = ['_static']
