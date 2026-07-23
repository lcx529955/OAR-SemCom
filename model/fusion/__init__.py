"""
Multi-modal Fusion Modules
"""

from .concat_mlp import ConcatMLPFusion
from .transformer import TransformerFusion

__all__ = ['ConcatMLPFusion', 'TransformerFusion']
