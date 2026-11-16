"""RouteNAM models.

``STGraphBEAMBN`` is the RouteNAM model of the paper (latent source choice, scalar
Gaussian-mixture concepts, additive distributional head). ``STGraphBEAM`` is the
deterministic-attention variant used as RouteNAM-Base and as the parent class.
"""
from .st_graphbeam import STGraphBEAM, STGraphBEAMOutput
from .st_graphbeam_bn import STGraphBEAMBN

RouteNAM = STGraphBEAMBN
RouteNAMBase = STGraphBEAM

__all__ = ["RouteNAM", "RouteNAMBase", "STGraphBEAM", "STGraphBEAMBN", "STGraphBEAMOutput"]
