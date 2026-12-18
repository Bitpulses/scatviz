"""
scatviz - A Python toolkit for single-cell RNA sequencing data analysis and visualization

This package provides tools for analyzing and visualizing single-cell RNA sequencing data
using AnnData objects, with a focus on publication-quality plots and ease of use.

Main modules:
    - pl (plotting): Visualization functions for single-cell data
    - tl (tools): Analysis tools for single-cell data
    - datasets: Example datasets for testing and demonstration
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("scatviz")
except PackageNotFoundError:  # package is not installed (e.g. running from a source checkout)
    __version__ = "0.1.0"
__author__ = "bitpulses"
__email__ = "dot4diw@gmail.com"

# Import submodules
from . import plotting
from . import tools
from . import utils
from . import datasets
from .config import config

# Create aliases for submodules (following scanpy convention)
pl = plotting
tl = tools

__all__ = [
    "pl",
    "tl",
    "utils",
    "datasets",
    "config",
]
