"""
Example datasets module

This module provides functions for loading example datasets for testing
and demonstration purposes.
"""

from .datasets import (
    load_pbmc3k,
    load_example_data,
    simulate_data,
)

__all__ = [
    "load_pbmc3k",
    "load_example_data",
    "simulate_data",
]
