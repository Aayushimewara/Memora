"""Memora: long-term memory for AI agents."""

__version__ = "0.1.0"
__all__ = ["Memora"]


def __getattr__(name):  # lazy: keeps `import memora.extract` light
    if name == "Memora":
        from .memory import Memora
        return Memora
    raise AttributeError(name)
