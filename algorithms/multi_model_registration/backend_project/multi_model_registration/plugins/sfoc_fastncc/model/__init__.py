"""GPU SFOC + Fast-NCCSFOC matcher plugin.

Independent PyTorch implementation of the descriptor and matching procedure in:
Ye et al., ISPRS JPRS 188 (2022), 331-350.
"""

from .feature_extractor import SFOCFeatureExtractor
from .matcher import SFOCFastNCCMatcher

__all__ = ["SFOCFeatureExtractor", "SFOCFastNCCMatcher"]
