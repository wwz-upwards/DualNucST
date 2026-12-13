"""Minimal runtime assertion helper for DualNucST native core modules."""

def need(condition, message):
    if not condition:
        raise ValueError(message)
