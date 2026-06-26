"""DL vs. baseline bake-off — Square 1 AI starter."""
from .baseline import baseline_model
from .neural import neural_model
from .compare import compare

__all__ = ["baseline_model", "neural_model", "compare"]
