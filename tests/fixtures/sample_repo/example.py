"""
Sample Python module for testing the parser.

This file has:
- Module-level imports
- Top-level functions (with and without docstrings)
- A class with methods
- Function calls (for call-edge extraction)
- A decorated function
"""

import os
import sys
from pathlib import Path


def helper_function(x: int, y: int) -> int:
    """Add two numbers together."""
    return x + y


def process_data(items: list[str]) -> list[str]:
    """Process a list of string items.

    Filters empty strings and converts to uppercase.
    """
    result = []
    for item in items:
        cleaned = item.strip()
        if cleaned:
            value = helper_function(len(cleaned), 1)
            result.append(cleaned.upper())
    return result


def no_docstring_func():
    x = helper_function(1, 2)
    return x


class DataProcessor:
    """A class that processes data in various ways."""

    def __init__(self, name: str):
        """Initialize the processor with a name."""
        self.name = name
        self.data = []

    def add_item(self, item: str) -> None:
        """Add an item to the internal data store."""
        self.data.append(item)

    def run(self) -> list[str]:
        """Run the processing pipeline."""
        return process_data(self.data)

    def summary(self) -> str:
        result = helper_function(len(self.data), 0)
        return f"{self.name}: {result} items"
