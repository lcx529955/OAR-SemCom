"""
Prediction Heads for OAR
"""

from .object_head import ObjectHead
from .attribute_head import AttributeHead
from .relation_head import RelationHead

__all__ = ['ObjectHead', 'AttributeHead', 'RelationHead']
