"""Minimal assertion helper for DualNucST native model components."""

def require(condition, message):
    if not condition:
        raise ValueError(message)
