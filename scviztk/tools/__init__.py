"""
Tools module for single-cell data analysis

This module provides analytical tools for processing and analyzing
single-cell RNA-seq data stored in AnnData objects.

Main tools:
    - deg_analysis: Differential gene expression analysis
"""

from .deg_analysis import find_markers

__all__ = [
    # Differential expression
    "find_markers",
]
