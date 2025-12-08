"""
pysckit - A Python toolkit for single-cell RNA sequencing data analysis and visualization
"""

__version__ = "0.1.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

# Import submodules
from . import plotting
from . import tools

# Create aliases for submodules
pl = plotting
tl = tools

__all__ = [
    "pl",
    "tl"
]
