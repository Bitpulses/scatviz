"""
pysckit - A Python toolkit for single-cell RNA sequencing data analysis and visualization

This package provides tools for analyzing and visualizing single-cell RNA sequencing data
using AnnData objects, with a focus on publication-quality plots and ease of use.

Main modules:
    - pl (plotting): Visualization functions for single-cell data
    - tl (tools): Analysis tools for single-cell data
    - datasets: Example datasets for testing and demonstration
"""

from importlib.metadata import version

__version__ = version("pysckit") if __package__ else "0.1.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

# Import submodules
from . import plotting
from . import tools
from . import utils
from . import datasets
from .settings import settings

# Create aliases for submodules (following scanpy convention)
pl = plotting
tl = tools

__all__ = [
    "pl",
    "tl",
    "utils",
    "datasets",
    "settings",
]
