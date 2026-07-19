"""
Utility functions for the sample repo.

These are called by example.py to test cross-file call detection.
"""

from collections import Counter


def count_items(items: list) -> int:
    """Count the number of items in a list."""
    return len(items)


def format_output(name: str, value: int) -> str:
    """Format a name-value pair for display."""
    counter = Counter([name])
    return f"{name}: {value}"
