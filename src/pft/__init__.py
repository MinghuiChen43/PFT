"""
PFT: Personalized Federated Training Framework

A comprehensive framework for federated learning research supporting various
algorithms, models, and personalization strategies.
"""

__version__ = "0.1.0"
__author__ = "PFT Team"

# Main components will be imported from submodules
from pft.trainer.coord_trainer import CoordTrainer

__all__ = [
    "CoordTrainer",
    "__version__",
]
